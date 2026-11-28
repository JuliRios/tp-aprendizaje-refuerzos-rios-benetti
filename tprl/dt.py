"""Decision Transformer para recomendación de sesión.

Secuencia por episodio (tres tokens por paso, intercalados):

    R̂_0  s_0  a_0  R̂_1  s_1  a_1  …  R̂_19  s_19  a_19

- R̂_t: retorno pendiente dentro del episodio de 20 pasos, escalado /100 y
  proyectado con una capa lineal.
- s_t: embedding del grupo (o "desconocido") + proyección lineal del rating
  del paso anterior r_{t-1} (y un indicador "hay rating previo"). No incluye
  r_t, que se revela recién después de mostrar a_t.
- a_t: embedding del ítem.
- A cada token se le suma el embedding del paso t y el del tipo de token.

Máscara causal sobre los 3T tokens. Las logits de a_t se leen de la salida
del token s_t (posiciones 1, 4, 7, …), que ya vio R̂_≤t, s_≤t y a_<t pero
no a_t. La capa de salida comparte pesos con el embedding de ítems.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (HORIZON, UNKNOWN_GROUP, RunLogger, episodes_to_tensors, hide_groups,
                     iterate_minibatches, load_bundle, prev_ratings, seen_before_mask, set_seed)
from .paths import OUTPUTS

RTG_SCALE = 100.0


def rtg_features(rtg: torch.Tensor, t_idx: torch.Tensor, horizon: int) -> torch.Tensor:
    """Dos representaciones de R̂_t: (B, T) → (B, T, 2).

    1. R̂_t / 100 (escala del retorno de la sesión).
    2. Rating medio pendiente por paso, R̂_t / (H − t), centrado como (x − 3) / 2.

    La segunda es una función invertible de (R̂_t, t): no agrega información, sólo
    cambia la escala. Sin ella, en los últimos pasos R̂_t ∈ [1, 5] llegaba como
    0,01–0,05 y el modelo no distinguía un rating pendiente de 1 de uno de 5
    (ver BITACORA.md: con sólo R̂/100 la CE quedaba en el nivel uniforme).
    """
    remaining = (horizon - t_idx).clamp(min=1).to(rtg.dtype)
    per_step = (rtg / remaining - 3.0) / 2.0
    return torch.stack([rtg / RTG_SCALE, per_step], -1)


class DecisionTransformer(nn.Module):
    def __init__(self, n_items: int, horizon: int = HORIZON, d_model: int = 128, n_layers: int = 3,
                 n_heads: int = 4, dropout: float = 0.1, n_groups: int = UNKNOWN_GROUP + 1):
        super().__init__()
        self.n_items, self.horizon = n_items, horizon
        self.rtg_proj = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.group_emb = nn.Embedding(n_groups, d_model)
        self.prev_r_proj = nn.Linear(2, d_model)
        self.item_emb = nn.Embedding(n_items, d_model)
        self.step_emb = nn.Embedding(horizon, d_model)
        self.type_emb = nn.Embedding(3, d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.out_bias = nn.Parameter(torch.zeros(n_items))
        mask = torch.triu(torch.ones(3 * horizon, 3 * horizon, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # Inicialización chica (estilo GPT). Con la de PyTorch, N(0, 1) en el embedding de ítems
        # (compartido con la salida), la CE inicial era ≈ 25 frente a log(752) ≈ 6,6 y se perdía
        # la mitad del entrenamiento en volver al nivel uniforme.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, rtg: torch.Tensor, items: torch.Tensor, state: torch.Tensor,
                groups: torch.Tensor) -> torch.Tensor:
        """rtg, items, state: (B, T); groups: (B,). Devuelve logits (B, T, n_items) de a_t.

        `state` es el rating del paso anterior (0 = sin rating previo).
        """
        B, T = items.shape
        t_idx = torch.arange(T, device=items.device)
        steps = self.step_emb(t_idx)[None]                                       # (1, T, d)
        r_tok = self.rtg_proj(rtg_features(rtg, t_idx, self.horizon))
        has_prev = (state > 0).float()
        prev_feat = torch.stack([torch.where(state > 0, (state - 3.0) / 2.0, torch.zeros_like(state)),
                                 has_prev], -1)
        s_tok = self.group_emb(groups)[:, None, :] + self.prev_r_proj(prev_feat)
        a_tok = self.item_emb(items)
        tokens = torch.stack([r_tok, s_tok, a_tok], dim=2) + steps.unsqueeze(2)  # (B, T, 3, d)
        tokens = tokens + self.type_emb.weight[None, None]                       # tipo R̂ / s / a
        x = self.drop(tokens.reshape(B, 3 * T, -1))                              # R̂_0 s_0 a_0 R̂_1 …
        h = self.blocks(x, mask=self.causal_mask[:3 * T, :3 * T], is_causal=True)
        h_state = self.ln_f(h[:, 1::3])                                          # salidas de s_t
        return h_state @ self.item_emb.weight.T + self.out_bias


def dt_loss(model: DecisionTransformer, batch: dict[str, torch.Tensor], groups: torch.Tensor) -> torch.Tensor:
    logits = model(batch["rtg"], batch["items"], prev_ratings(batch["ratings"]), groups)
    logits = logits.masked_fill(seen_before_mask(batch["items"], logits.shape[-1]), float("-inf"))
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch["items"].reshape(-1))


class DTPolicy:
    """Política autorregresiva con retorno objetivo (interfaz por lotes).

    En el paso t: R̂_k = objetivo − suma de ratings revelados antes de k
    (incluidos los del warm-up). En la posición de a_t va un relleno (ítem 0):
    la salida de s_t no lo ve por la máscara causal.
    """

    def __init__(self, model: DecisionTransformer, target_return: float):
        self.model = model.eval()
        self.target = float(target_return)

    def reset_batch(self, groups, horizon):
        g = [UNKNOWN_GROUP if x is None else int(x) for x in groups]
        self.groups = torch.as_tensor(g, dtype=torch.long)

    @torch.no_grad()
    def scores_batch(self, items_seen: np.ndarray, ratings_seen: np.ndarray) -> np.ndarray:
        B, t = items_seen.shape
        items = torch.zeros(B, t + 1, dtype=torch.long)
        ratings = torch.zeros(B, t + 1)
        if t:
            items[:, :t] = torch.as_tensor(items_seen)
            ratings[:, :t] = torch.as_tensor(ratings_seen, dtype=torch.float32)
        cum_before = torch.cumsum(ratings, 1) - ratings          # suma de r_<k
        rtg = self.target - cum_before
        logits = self.model(rtg, items, prev_ratings(ratings), self.groups)[:, t]
        return logits.numpy().astype(np.float64)


# ----------------------------------------------------------------------------- entrenamiento

@dataclass
class DTConfig:
    dataset: str = "netflix"
    logs: str = "random"
    seed: int = 0
    d_model: int = 64      # chico: se entrena en CPU (≈ 80 s por época)
    n_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.0   # en CPU el dropout duplicaba el tiempo por paso; hay ~74k episodios
    epochs: int = 6
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    p_hide_group: float = 0.3
    out: str = ""


def train_dt(cfg: DTConfig) -> Path:
    set_seed(cfg.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    data = load_bundle(cfg.dataset, cfg.logs)
    out = Path(cfg.out or OUTPUTS / "runs" / f"dt_{cfg.dataset}_{cfg.logs}_s{cfg.seed}")
    logger = RunLogger(out, cfg)
    tr, va = episodes_to_tensors(data.train_eps), episodes_to_tensors(data.val_eps)
    model = DecisionTransformer(data.n_items, HORIZON, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(tr["items"].shape[0] / cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch)
    gen = torch.Generator().manual_seed(cfg.seed)

    def val_loss() -> float:
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in iterate_minibatches(va, 1024, shuffle=False):
                # validación con el grupo visible y con el grupo oculto (mitad y mitad del peso)
                l_vis = dt_loss(model, b, b["groups"]).item()
                l_hid = dt_loss(model, b, torch.full_like(b["groups"], UNKNOWN_GROUP)).item()
                tot += 0.5 * (l_vis + l_hid) * b["items"].shape[0]
                n += b["items"].shape[0]
        model.train()
        return tot / n

    best = float("inf")
    logger.log(epoch=0, step=0, train_ce=float("nan"), val_ce=val_loss(), lr=0.0,
               uniform_ce=math.log(data.n_items))
    step = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run, cnt = 0.0, 0
        for b in iterate_minibatches(tr, cfg.batch_size, shuffle=True, generator=gen):
            loss = dt_loss(model, b, hide_groups(b["groups"], cfg.p_hide_group, gen))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            step += 1
            run += loss.item()
            cnt += 1
            if step % 50 == 0:
                logger.log(epoch=epoch, step=step, train_ce=run / cnt, val_ce=float("nan"),
                           lr=sched.get_last_lr()[0], uniform_ce=math.log(data.n_items))
                run, cnt = 0.0, 0
        v = val_loss()
        logger.log(epoch=epoch, step=step, train_ce=float("nan"), val_ce=v, lr=sched.get_last_lr()[0],
                   uniform_ce=math.log(data.n_items))
        print(f"[dt {cfg.logs} s{cfg.seed}] época {epoch}: val CE {v:.4f} (uniforme {math.log(data.n_items):.4f})",
              flush=True)
        if v < best:
            best = v
            torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__, "epoch": epoch, "val_ce": v},
                       out / "checkpoint.pt")
        logger.save()
    (out / "done").write_text(f"best val CE {best:.5f}\n", encoding="utf-8")
    return out


def load_dt(run_dir: Path) -> DecisionTransformer:
    ck = torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=False)
    c = ck["config"]
    from protocolo.datos import num_items
    model = DecisionTransformer(num_items(c["dataset"]), HORIZON, c["d_model"], c["n_layers"], c["n_heads"],
                                c["dropout"])
    model.load_state_dict(ck["state_dict"])
    return model.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Entrena un Decision Transformer")
    for f, v in DTConfig().__dict__.items():
        p.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    args = p.parse_args()
    train_dt(DTConfig(**{k.replace("-", "_"): v for k, v in vars(args).items()}))
