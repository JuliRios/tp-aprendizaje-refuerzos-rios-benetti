# TP 2026 — Decision Transformer e IQL para recomendaciones

Trabajo práctico de Aprendizaje por Refuerzos (DiploDatos 2026, FaMAF – UNC). Integrantes: **Julieta Rios** y **Dario Benetti**. Se implementan y comparan **Decision Transformer (DT)** e **Implicit Q-Learning (IQL)**, dos métodos de RL offline, para recomendar películas en el dataset **Netflix** (752 ítems, 8 grupos), con el [protocolo común](https://github.com/DiploDatos/AprendizajePorRefuerzos/blob/master/2026/tp/protocolo/PROTOCOLO.md) del curso.

- **Reporte:** [REPORTE.md](REPORTE.md)
- **Bitácora de decisiones y contribuciones:** [BITACORA.md](BITACORA.md)
- **Tablas finales en test:** [outputs/eval/test/tabla_final_random.md](outputs/eval/test/tabla_final_random.md), [outputs/eval/test/tabla_final_mixto.md](outputs/eval/test/tabla_final_mixto.md)
- **Notebooks ejecutados:** [01_exploracion](notebooks/01_exploracion.ipynb) (datos y MDP) y [02_resultados](notebooks/02_resultados.ipynb) (curvas, tablas, return conditioning, calidad de logs)

## Estructura

```
tprl/
  paths.py        ubica el protocolo y los datos del curso (no se duplican)
  common.py       carga, episodios → tensores, máscara de ítems vistos, ocultamiento del grupo, logger
  dt.py           Decision Transformer: modelo, pérdida, política, entrenamiento (CLI)
  iql.py          IQL: Q, V, π, red objetivo, pérdidas, política π / máximo de Q, entrenamiento (CLI)
  batch_eval.py   evaluación por lotes, equivalente fila a fila a protocolo.evaluar.evaluate
scripts/
  01_iql_sweep.sh        barrido τ, β, γ de IQL (semilla 0)
  02_train_dt.sh         DT, 3 semillas × logs {random, mixto}
  03_train_iql_final.sh  IQL, 3 semillas de las configuraciones elegidas en val
  run.py                 baselines, selección en val, return conditioning, tabla final en test
  pipeline.sh            todo el pipeline en orden (reanudable)
tests/            no fuga del DT, pérdidas de IQL, equivalencia del evaluador por lotes
notebooks/        exploración y resultados (ejecutados)
outputs/
  runs/<run>/     config.json, curvas.csv (sin recortes), checkpoint.pt
  baselines/      líneas base del protocolo (sesiones.csv, resumen.csv, resumen_por_grupo.csv)
  eval/val/       barridos en validación (selección)
  eval/test/      evaluación final, return conditioning y tablas
  eval/selection_*.json  hiperparámetros elegidos en validación
  figuras/        figuras del reporte
```

## Reproducción

Requisitos: Python 3.12 o 3.13 (probado con 3.13.2 en Windows, sólo CPU), torch 2.x. Versiones exactas en [requirements.txt](requirements.txt).

```bash
# 1. clonar este repo y, al lado, el repo del curso (protocolo y datos)
git clone https://github.com/DiploDatos/AprendizajePorRefuerzos.git
git clone <este-repo> tp-rl-dt-iql
cd tp-rl-dt-iql
# (si el repo del curso está en otro lugar: export TP_DIR=/ruta/AprendizajePorRefuerzos/2026/tp)

# 2. entorno
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. tests (no fuga del DT, IQL, equivalencia con el protocolo)
python -m pytest tests

# 4. pipeline completo (≈ 3–4 h en una CPU de 4 núcleos)
PY=python bash scripts/pipeline.sh
```

Cada entrenamiento también se puede correr suelto, por ejemplo:

```bash
python -m tprl.dt  --logs random --seed 0
python -m tprl.iql --logs random --seed 0 --gamma 0.9 --tau 0.7 --beta 10
```

Semillas: entrenamiento 0, 1 y 2 (`set_seed` fija `random`, `numpy` y `torch`, además del generador de minibatches); evaluación con las semillas de sesión del protocolo (val: 0; test: 0, 1 y 2). La partición train/val es la de `split_by_user` (semilla 0).

Los checkpoints de los modelos finales están en `outputs/runs/*/checkpoint.pt`, entre 1 y 3 MB cada uno.
