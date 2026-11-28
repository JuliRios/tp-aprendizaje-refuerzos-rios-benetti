"""Ubicación del protocolo común y de los datos del curso.

Este repo no copia ni el protocolo ni los datasets: los importa del repo del
curso (DiploDatos/AprendizajePorRefuerzos). Por defecto lo busca como carpeta
hermana; si está en otro lado, definir la variable de entorno TP_DIR con la
ruta a `AprendizajePorRefuerzos/2026/tp`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs"

_default = REPO_ROOT.parent / "AprendizajePorRefuerzos" / "2026" / "tp"
TP_DIR = Path(os.environ.get("TP_DIR", _default)).resolve()

if not (TP_DIR / "protocolo" / "evaluar.py").exists():
    raise FileNotFoundError(
        f"No encuentro el protocolo del curso en {TP_DIR}. Clonar "
        "https://github.com/DiploDatos/AprendizajePorRefuerzos junto a este repo "
        "o definir TP_DIR=<ruta>/AprendizajePorRefuerzos/2026/tp"
    )
if str(TP_DIR) not in sys.path:
    sys.path.insert(0, str(TP_DIR))


def logs_cache(dataset: str, logs: str, split: str) -> Path | None:
    """Caché de los logs derivados dentro de este repo (no en el del curso)."""
    return None if logs == "random" else OUTPUTS / "logs" / f"{dataset}_{logs}_{split}.npz"
