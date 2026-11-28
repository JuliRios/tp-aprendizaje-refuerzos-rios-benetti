#!/usr/bin/env bash
# Decision Transformer: 3 semillas × logs {random, mixto}. Uso: bash scripts/02_train_dt.sh [random|mixto ...]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p outputs/logs_txt
LOGS=${*:-random mixto}
for logs in $LOGS; do
  for seed in 0 1 2; do
    [ -f "outputs/runs/dt_netflix_${logs}_s${seed}/done" ] && continue
    $PY -m tprl.dt --logs "$logs" --seed "$seed" > "outputs/logs_txt/dt_${logs}_s${seed}.txt" 2>&1
  done
done
