#!/bin/bash
# Test-time robustness study (missing telemetry, sensor faults, adversarial inputs) of Section V-C.
# Needs the seed-42 runs of core_seq (PathFusionNet), core_seq_aug, itransformer, lstm, tcnn and transformer for each site.
#   GPU=0 PY=python bash scripts/robustness.sh 1 2 3 ... 14
cd "$(dirname "$0")/.."
GPU=${GPU:-0}; PY=${PY:-python}
export OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
SITES=${@:-$(seq 1 14)}
for s in $SITES; do
  [ -f outputs/robust/site${s}.csv ] && continue
  $PY src/r4_robust.py --sites $s --gpu $GPU
done
