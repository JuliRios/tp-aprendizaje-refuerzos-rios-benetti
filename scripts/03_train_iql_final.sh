#!/usr/bin/env bash
# IQL final: 3 semillas de la configuración elegida en val (y de la mejor con la otra γ),
# y 3 semillas con logs mixto. Requiere outputs/eval/selection_random.json (scripts/run.py iql-val).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p outputs/logs_txt
read_cfg() { $PY -c "import json;c=json.load(open('outputs/eval/selection_random.json'))['$1'];print(c['gamma'],c['tau'],c['beta'])"; }
train() {  # logs gamma tau beta seed
  local run="outputs/runs/iql_netflix_$1_g$2_t$3_b$4_s$5"
  [ -f "$run/checkpoint.pt" ] && return 0
  $PY -m tprl.iql --logs "$1" --gamma "$2" --tau "$3" --beta "$4" --seed "$5" > "outputs/logs_txt/$(basename "$run").txt" 2>&1
}
STAGE=${1:-all}
read -r G T B <<< "$(read_cfg iql)"
if [ "$STAGE" = "all" ] || [ "$STAGE" = "random" ]; then
  read -r G0 T0 B0 <<< "$(read_cfg iql_gamma0)"
  read -r G9 T9 B9 <<< "$(read_cfg iql_gamma09)"
  for s in 0 1 2; do train random "$G0" "$T0" "$B0" $s; train random "$G9" "$T9" "$B9" $s; done
fi
if [ "$STAGE" = "all" ] || [ "$STAGE" = "mixto" ]; then
  for s in 0 1 2; do train mixto "$G" "$T" "$B" $s; done
fi
