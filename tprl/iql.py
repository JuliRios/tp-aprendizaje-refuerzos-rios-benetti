"""Implicit Q-Learning (Kostrikov et al., 2022) para recomendación de sesión.

Estado s_t = (grupo o "desconocido", (a_0, r_0) … (a_{t-1}, r_{t-1}), t).
Cada red (Q, V, π) tiene su propio codificador GRU que recorre el historial y
devuelve T + 1 estados: h_0 (historial vacío) … h_T (estado final, sólo para V).

    L_V = E[ |τ − 1(u < 0)| · u² ],               u = Q̄(s, a) − V(s)
    L_Q = E[ (r + γ · (1 − terminal) · V(s') − Q(s, a))² ]
    L_π = E[ min(exp(β · (Q̄(s, a) − V(s))), w_max) · (−log π(a | s)) ]

- Q̄ es una red objetivo (promedio de Polyak de Q, λ = 0,005).
- Los codificadores no se comparten: así cada pérdida sólo actualiza su red
  sin tener que decidir qué pérdida entrena un codificador común.
- La recompensa se centra: r̃ = (r − 3) / 2.
- El último paso del episodio es terminal (no se bootstrapea).
- Al extraer π y al tomar el máximo de Q se enmascaran los ítems ya mostrados.
"""

from __future__ import annotations

import argparse
import copy
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (HORIZON, UNKNOWN_GROUP, RunLogger, episodes_to_tensors, hide_groups,
                     iterate_minibatches, load_bundle, seen_before_mask, set_seed)
from .paths import OUTPUTS


def center_reward(r: torch.Tensor) -> torch.Tensor:
    return (r - 3.0) / 2.0


class HistoryEncoder(nn.Module):
    """GRU sobre (ítem, rating) previos + grupo + paso. Devuelve (B, t + 1, d)."""

    def __init__(self, n_items: int, d: int, horizon: int = HORIZON, n_groups: int = UNKNOWN_GROUP + 1):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, d)
        self.rating_proj = nn.Linear(1, d)
        self.start = nn.Parameter(torch.zeros(d))
        self.group_emb = nn.Embedding(n_groups, d)
        self.step_emb = nn.Embedding(horizon + 1, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.ln = nn.LayerNorm(d)

    def forward(self, items: torch.Tensor, ratings: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        B, t = items.shape
        pairs = self.item_emb(items) + self.rating_proj(center_reward(ratings).unsqueeze(-1))  # (B, t, d)
        x = torch.cat([self.start.expand(B, 1, -1), pairs], 1)                                # (B, t+1, d)
        x = x + self.group_emb(groups)[:, None] + self.step_emb(torch.arange(t + 1))[None]
        h, _ = self.gru(x)
        return self.ln(h)


class Head(nn.Module):
    def __init__(self, n_items: int, d: int, out_dim: int):
        super().__init__()
        self.enc = HistoryEncoder(n_items, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, out_dim))

    def forward(self, items, ratings, groups):
        return self.mlp(self.enc(items, ratings, groups))


class IQL(nn.Module):
    def __init__(self, n_items: int, d: int = 64):
        super().__init__()
        self.n_items = n_items
        self.q = Head(n_items, d, n_items)        # Q(s, ·) para todos los ítems
        self.v = Head(n_items, d, 1)              # V(s)
        self.pi = Head(n_items, d, n_items)       # logits de π(· | s)
        self.q_target = copy.deepcopy(self.q).requires_grad_(False)

    @torch.no_grad()
    def update_target(self, lam: float) -> None:
        for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
            pt.mul_(1 - lam).add_(p, alpha=lam)


def expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
    """diff = Q_obj − V. Con τ > 0,5 pesa más quedarse por debajo (diff > 0)."""
    weight = torch.where(diff < 0, 1.0 - tau, tau)
    return (weight * diff.pow(2)).mean()


def iql_losses(model: IQL, batch, groups, gamma: float, tau: float, beta: float, max_weight: float = 100.0):
    items, ratings = batch["items"], batch["ratings"]
    B, T = items.shape
    r = center_reward(ratings)
    not_done = torch.ones_like(r)
    not_done[:, -1] = 0.0                                                  # último paso: terminal

    with torch.no_grad():
        q_obj = model.q_target(items, ratings, groups)[:, :T].gather(-1, items.unsqueeze(-1)).squeeze(-1)

    v_all = model.v(items, ratings, groups).squeeze(-1)                    # (B, T + 1)
    loss_v = expectile_loss(q_obj - v_all[:, :T], tau)

    q = model.q(items, ratings, groups)[:, :T].gather(-1, items.unsqueeze(-1)).squeeze(-1)
    td_target = r + gamma * not_done * v_all[:, 1:].detach()               # sin gradiente a V
    loss_q = F.mse_loss(q, td_target)

    with torch.no_grad():
        adv = q_obj - v_all[:, :T]
        weights = torch.exp(beta * adv).clamp(max=max_weight)
    logits = model.pi(items, ratings, groups)[:, :T]
    logits = logits.masked_fill(seen_before_mask(items, logits.shape[-1]), float("-inf"))
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), items.reshape(-1), reduction="none")
    loss_pi = (weights.reshape(-1) * nll).mean()

    stats = {
        "w_mean": weights.mean().item(),
        "w_clipped": (weights >= max_weight).float().mean().item(),
        "adv_mean": adv.mean().item(), "adv_std": adv.std().item(),
        "v_mean": v_all[:, :T].mean().item(), "q_mean": q.mean().item(),
        "bc_nll": nll.mean().item(),
    }
    return {"v": loss_v, "q": loss_q, "pi": loss_pi}, stats


class IQLPolicy:
    """mode="pi": ordena por logits de π (AWR). mode="q": ordena por Q(s, ·) (máximo de Q)."""

    def __init__(self, model: IQL, mode: str = "pi"):
        assert mode in ("pi", "q")
        self.model, self.mode = model.eval(), mode

    def reset_batch(self, groups, horizon):
        self.groups = torch.as_tensor([UNKNOWN_GROUP if g is None else int(g) for g in groups], dtype=torch.long)

    @torch.no_grad()
    def scores_batch(self, items_seen: np.ndarray, ratings_seen: np.ndarray) -> np.ndarray:
        items = torch.as_tensor(items_seen, dtype=torch.long)
        ratings = torch.as_tensor(ratings_seen, dtype=torch.float32)
        net = self.model.pi if self.mode == "pi" else self.model.q
        out = net(items, ratings, self.groups)[:, -1]                      # estado actual h_t
        return out.numpy().astype(np.float64)


# ----------------------------------------------------------------------------- entrenamiento

@dataclass
class IQLConfig:
    dataset: str = "netflix"
    logs: str = "random"
    seed: int = 0
    d_model: int = 64
    gamma: float = 0.9
    tau: float = 0.7
    beta: float = 3.0
    max_weight: float = 100.0
    polyak: float = 0.005
    epochs: int = 5
    batch_size: int = 256
    lr: float = 1e-3
    grad_clip: float = 1.0
    p_hide_group: float = 0.3
    out: str = ""


def run_name(cfg: IQLConfig) -> str:
    return f"iql_{cfg.dataset}_{cfg.logs}_g{cfg.gamma}_t{cfg.tau}_b{cfg.beta}_s{cfg.seed}"


def train_iql(cfg: IQLConfig) -> Path:
    set_seed(cfg.seed)
    data = load_bundle(cfg.dataset, cfg.logs)
    out = Path(cfg.out or OUTPUTS / "runs" / run_name(cfg))
    logger = RunLogger(out, cfg)
    tr, va = episodes_to_tensors(data.train_eps), episodes_to_tensors(data.val_eps)
    model = IQL(data.n_items, cfg.d_model)
    opts = {k: torch.optim.Adam(getattr(model, k).parameters(), lr=cfg.lr) for k in ("q", "v", "pi")}
    gen = torch.Generator().manual_seed(cfg.seed)

    def val_stats() -> dict:
        model.eval()
        acc, n = {}, 0
        with torch.no_grad():
            for b in iterate_minibatches(va, 1024, shuffle=False):
                losses, st = iql_losses(model, b, b["groups"], cfg.gamma, cfg.tau, cfg.beta, cfg.max_weight)
                k = b["items"].shape[0]
                for name, v in {**{f"loss_{a}": l.item() for a, l in losses.items()}, **st}.items():
                    acc[name] = acc.get(name, 0.0) + v * k
                n += k
        model.train()
        return {f"val_{a}": v / n for a, v in acc.items()}

    step = 0
    logger.log(epoch=0, step=0, **val_stats())
    for epoch in range(1, cfg.epochs + 1):
        run, cnt = {}, 0
        for b in iterate_minibatches(tr, cfg.batch_size, shuffle=True, generator=gen):
            losses, st = iql_losses(model, b, hide_groups(b["groups"], cfg.p_hide_group, gen),
                                    cfg.gamma, cfg.tau, cfg.beta, cfg.max_weight)
            for o in opts.values():
                o.zero_grad(set_to_none=True)
            (losses["v"] + losses["q"] + losses["pi"]).backward()   # cada pérdida llega sólo a su red
            for k, o in opts.items():
                nn.utils.clip_grad_norm_(getattr(model, k).parameters(), cfg.grad_clip)
                o.step()
            model.update_target(cfg.polyak)
            step += 1
            for name, v in {**{f"loss_{a}": l.item() for a, l in losses.items()}, **st}.items():
                run[name] = run.get(name, 0.0) + v
            cnt += 1
            if step % 50 == 0:
                logger.log(epoch=epoch, step=step, **{f"train_{a}": v / cnt for a, v in run.items()})
                run, cnt = {}, 0
        vs = val_stats()
        logger.log(epoch=epoch, step=step, **vs)
        print(f"[{run_name(cfg)}] época {epoch}: " + ", ".join(f"{k}={v:.3f}" for k, v in vs.items()
                                                               if k in ("val_loss_q", "val_loss_v", "val_w_mean",
                                                                        "val_w_clipped")), flush=True)
        logger.save()
    # Checkpoint al final del entrenamiento (las pérdidas de IQL no sirven para elegir época).
    torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__, "epoch": cfg.epochs}, out / "checkpoint.pt")
    return out


def load_iql(run_dir: Path) -> IQL:
    ck = torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=False)
    from protocolo.datos import num_items
    model = IQL(num_items(ck["config"]["dataset"]), ck["config"]["d_model"])
    model.load_state_dict(ck["state_dict"])
    return model.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Entrena IQL")
    for f, v in IQLConfig().__dict__.items():
        p.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    args = p.parse_args()
    train_iql(IQLConfig(**{k.replace("-", "_"): v for k, v in vars(args).items()}))
