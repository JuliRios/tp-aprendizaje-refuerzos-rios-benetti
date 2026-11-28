"""Utilidades compartidas: datos, episodios como tensores, semillas, registro."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import paths
from protocolo.datos import N_GROUPS, Episodes, load_train, num_items, split_by_user
from protocolo.logs import logged_episodes

UNKNOWN_GROUP = N_GROUPS  # índice 8 = "grupo desconocido"
HORIZON = 20


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class DataBundle:
    dataset: str
    logs: str
    n_items: int
    train_users: list
    val_users: list
    train_eps: Episodes
    val_eps: Episodes
    baseline_users: list  # usuarios con los que se ajustan las líneas base (mismos logs)


def load_bundle(dataset: str = "netflix", logs: str = "random") -> DataBundle:
    """Partición por usuario del protocolo + episodios de 20 pasos con los logs elegidos.

    - logs="random": los logs originales (política uniforme), cortados en tramos de 20.
    - logs="mixto"/"experto": logs del sistema anterior (protocolo/logs.py).
    Train y validación usan la misma fuente de logs; la evaluación nunca cambia.
    """
    n = num_items(dataset)
    train, val = split_by_user(load_train(dataset))
    tr = logged_episodes(logs, train, train, n, HORIZON, seed=0, cache=paths.logs_cache(dataset, logs, "train"))
    va = logged_episodes(logs, val, train, n, HORIZON, seed=1, cache=paths.logs_cache(dataset, logs, "val"))
    return DataBundle(dataset, logs, n, train, val, tr.episodes, va.episodes, tr.logged_users())


def episodes_to_tensors(ep: Episodes) -> dict[str, torch.Tensor]:
    return {
        "items": torch.as_tensor(ep.items, dtype=torch.long),
        "ratings": torch.as_tensor(ep.ratings, dtype=torch.float32),
        "groups": torch.as_tensor(ep.groups, dtype=torch.long),
        "rtg": torch.as_tensor(ep.returns_to_go().copy(), dtype=torch.float32),
    }


def iterate_minibatches(data: dict[str, torch.Tensor], batch_size: int, shuffle: bool,
                        generator: torch.Generator | None = None):
    n = data["items"].shape[0]
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        yield {k: v[idx] for k, v in data.items()}


def hide_groups(groups: torch.Tensor, p_hide: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Reemplaza el grupo por "desconocido" en una fracción p_hide de los episodios.

    Así el modelo aprende qué hacer con grupo oculto (cold-start estricto).
    """
    if p_hide <= 0:
        return groups
    hide = torch.rand(groups.shape, generator=generator) < p_hide
    return torch.where(hide, torch.full_like(groups, UNKNOWN_GROUP), groups)


def seen_before_mask(items: torch.Tensor, n_items: int) -> torch.Tensor:
    """(B, T, n_items): True si el ítem ya se mostró antes del paso t en el episodio."""
    onehot = torch.nn.functional.one_hot(items, n_items).to(torch.int32)  # (B, T, n)
    cum = onehot.cumsum(1)
    shifted = torch.zeros_like(cum)
    shifted[:, 1:] = cum[:, :-1]
    return shifted > 0


def prev_ratings(ratings: torch.Tensor) -> torch.Tensor:
    """Rating del paso anterior para cada t; 0 = "sin rating previo" (los ratings son ≥ 1)."""
    out = torch.zeros_like(ratings)
    out[:, 1:] = ratings[:, :-1]
    return out


class RunLogger:
    """Guarda config, curvas (CSV sin recortes) y tiempos de un entrenamiento."""

    def __init__(self, out_dir: Path, config):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        cfg = asdict(config) if hasattr(config, "__dataclass_fields__") else dict(config)
        cfg["torch"] = torch.__version__
        cfg["numpy"] = np.__version__
        (self.out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        self.rows: list[dict] = []
        self.t0 = time.time()

    def log(self, **row) -> None:
        row["elapsed_s"] = round(time.time() - self.t0, 2)
        self.rows.append(row)

    def save(self) -> None:
        import pandas as pd
        pd.DataFrame(self.rows).to_csv(self.out / "curvas.csv", index=False)
