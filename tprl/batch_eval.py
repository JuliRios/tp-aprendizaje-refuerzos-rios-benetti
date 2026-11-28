"""Evaluación por lotes, equivalente a `protocolo.evaluar.evaluate`.

`protocolo.evaluar.run_session` corre una sesión por vez y llama a la política
una vez por paso. Con una red neuronal en CPU eso es lento (≈ 400 mil
llamadas por política). Acá se corren todas las sesiones en paralelo:

- cada sesión usa las mismas clases del protocolo (`Session`, `choose`,
  `session_bounds`, `ranking_metrics`, `normalized_score`);
- cada sesión tiene su propio generador `default_rng([seed, user_index])`,
  consumido en el mismo orden que en el protocolo (warm-up y luego un `choose`
  por paso);
- la política recibe en cada paso lo observado por *todas* las sesiones
  (todas van por el mismo paso t) y devuelve una matriz de puntajes.

Por eso las filas resultantes son idénticas a las de `evaluate` cuando la
política es determinista. `tests/test_batch_eval.py` lo verifica.
"""

from __future__ import annotations

from typing import Callable, Iterable, Protocol

import numpy as np
import pandas as pd

from . import paths  # noqa: F401
from protocolo.datos import RELEVANCE_THRESHOLD, User
from protocolo.metricas import normalized_score, ranking_metrics, session_bounds
from protocolo.simulador import Session, SessionConfig, choose


class BatchPolicy(Protocol):
    def reset_batch(self, groups: list[int | None], horizon: int) -> None: ...

    def scores_batch(self, items_seen: np.ndarray, ratings_seen: np.ndarray) -> np.ndarray:
        """items_seen, ratings_seen: (B, t). Devuelve (B, n_items)."""
        ...


class SingleSessionAdapter:
    """Expone una BatchPolicy con la interfaz `Policy` del protocolo (B = 1)."""

    def __init__(self, policy: BatchPolicy):
        self.policy = policy

    def reset(self, group: int | None, horizon: int) -> None:
        self.policy.reset_batch([group], horizon)

    def scores(self, items_seen: np.ndarray, ratings_seen: np.ndarray) -> np.ndarray:
        return self.policy.scores_batch(items_seen[None, :], ratings_seen[None, :])[0]


def evaluate_batch(
    policy: BatchPolicy,
    users: list[User],
    n_items: int,
    config: SessionConfig,
    seeds: Iterable[int] = (0, 1, 2),
) -> pd.DataFrame:
    seeds = list(seeds)
    sessions, rngs, meta = [], [], []
    for seed in seeds:
        for index, user in enumerate(users):
            rng = np.random.default_rng([seed, index])
            sessions.append(Session(user, n_items, config, rng))
            rngs.append(rng)
            meta.append((user, seed))

    policy.reset_batch([s.visible_group for s in sessions], config.horizon)
    steps = config.controlled_steps
    bounds = [session_bounds(s._available_hidden_ratings(), steps) for s in sessions]
    controlled = [[] for _ in sessions]
    first = [None] * len(sessions)

    while not sessions[0].done:
        obs = [s.observed() for s in sessions]
        items = np.stack([o[0] for o in obs])
        ratings = np.stack([o[1] for o in obs])
        scores = np.asarray(policy.scores_batch(items, ratings), dtype=np.float64)
        for k, s in enumerate(sessions):
            mask = s.available_mask()
            if first[k] is None:
                first[k] = ranking_metrics(scores[k], s._hidden_ratings(), mask, k=10)
            controlled[k].append(s.step(choose(scores[k], mask, rngs[k])))

    rows = []
    for k, s in enumerate(sessions):
        user, seed = meta[k]
        ret = float(np.sum(controlled[k]))
        random_expected, oracle = bounds[k]
        rows.append({
            "user_id": user.user_id,
            "group": user.group,
            "seed": seed,
            "return": ret,
            "full_return": float(np.sum(s.ratings)),
            "mean_rating": ret / steps,
            "hit_rate": float(np.mean(np.array(controlled[k]) >= RELEVANCE_THRESHOLD)),
            "normalized": normalized_score(ret, random_expected, oracle),
            "random_expected": random_expected,
            "oracle": oracle,
            **first[k],
        })
    # mismo orden de filas que protocolo.evaluar.evaluate (seed, luego usuario)
    return pd.DataFrame(rows)


CONDITIONS = [(0, True), (0, False), (5, True), (5, False)]


def evaluate_grid_batch(
    factories: dict[str, Callable[[], BatchPolicy]],
    users: list[User],
    n_items: int,
    horizon: int = 20,
    conditions: Iterable[tuple[int, bool]] = CONDITIONS,
    seeds: Iterable[int] = (0, 1, 2),
) -> pd.DataFrame:
    frames = []
    for name, make in factories.items():
        for warmup, visible in conditions:
            cfg = SessionConfig(horizon=horizon, warmup=warmup, group_visible=visible)
            df = evaluate_batch(make(), users, n_items, cfg, seeds)
            frames.append(df.assign(policy=name, warmup=warmup, group_visible=visible))
    return pd.concat(frames, ignore_index=True)
