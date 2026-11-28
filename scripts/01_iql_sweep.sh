#!/usr/bin/env bash
# Barrido de IQL en validación (semilla 0, logs originales): τ ∈ {0,7; 0,9}, β ∈ {3; 10}, γ ∈ {0; 0,9}.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p outputs/logs_txt
for gamma in 0.0 0.9; do
  for tau in 0.7 0.9; do
    for beta in 3.0 10.0; do
      name="iql_random_g${gamma}_t${tau}_b${beta}_s0"
      [ -f "outputs/runs/iql_netflix_random_g${gamma}_t${tau}_b${beta}_s0/checkpoint.pt" ] && continue
      $PY -m tprl.iql --logs random --seed 0 --gamma $gamma --tau $tau --beta $beta \
        > "outputs/logs_txt/${name}.txt" 2>&1
    done
  done
done
