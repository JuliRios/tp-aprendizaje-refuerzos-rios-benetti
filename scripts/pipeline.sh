#!/usr/bin/env bash
# Pipeline completo, secuencial y reanudable (saltea lo que ya está hecho).
# Registro: outputs/logs_txt/pipeline.txt
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
export PY PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p outputs/logs_txt
step() { echo "[$(date '+%F %T')] $*"; }
done_mark() { [ -f "outputs/eval/.$1" ]; }
mark() { mkdir -p outputs/eval; touch "outputs/eval/.$1"; }

step "baselines";            $PY scripts/run.py baselines > outputs/logs_txt/baselines.txt 2>&1
step "IQL barrido";          bash scripts/01_iql_sweep.sh
done_mark iqlval_random || { step "IQL val random"; $PY scripts/run.py iql-val --logs random > outputs/logs_txt/iql_val_random.txt 2>&1; mark iqlval_random; }
step "DT random";            bash scripts/02_train_dt.sh random
done_mark dtval_random  || { step "DT val random"; $PY scripts/run.py dt-val --logs random > outputs/logs_txt/dt_val_random.txt 2>&1; mark dtval_random; }
step "IQL final random";     bash scripts/03_train_iql_final.sh random
step "DT mixto";             bash scripts/02_train_dt.sh mixto
done_mark dtval_mixto   || { step "DT val mixto"; $PY scripts/run.py dt-val --logs mixto > outputs/logs_txt/dt_val_mixto.txt 2>&1; mark dtval_mixto; }
step "IQL mixto";            bash scripts/03_train_iql_final.sh mixto
done_mark iqlval_mixto  || { step "IQL val mixto"; $PY scripts/run.py iql-val --logs mixto > outputs/logs_txt/iql_val_mixto.txt 2>&1; mark iqlval_mixto; }
for logs in random mixto; do
  done_mark test_$logs || { step "test $logs"; $PY scripts/run.py final-test --logs $logs > outputs/logs_txt/final_test_$logs.txt 2>&1; mark test_$logs; }
  done_mark rc_$logs   || { step "RC test $logs"; $PY scripts/run.py dt-rc-test --logs $logs > outputs/logs_txt/dt_rc_test_$logs.txt 2>&1; mark rc_$logs; }
done
step "notebooks"
$PY notebooks/make_notebooks.py
$PY notebooks/run_notebooks.py notebooks/01_exploracion.ipynb notebooks/02_resultados.ipynb > outputs/logs_txt/notebooks.txt 2>&1
step "PIPELINE COMPLETO"
