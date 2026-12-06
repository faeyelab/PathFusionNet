#!/bin/bash
# Five-minute check of the full path (data loading, PathFusionNet and iTransformer training, evaluation) on
# site 3 with two training epochs. Writes to outputs_smoke/ and leaves outputs/ untouched.
#   GPU=0 PY=python bash scripts/smoke_test.sh
set -e
cd "$(dirname "$0")/.."
GPU=${GPU:-0}; PY=${PY:-python}
export PFN_OUT=outputs_smoke PFN_MAX_EPOCHS=2 PYTHONWARNINGS=ignore
$PY src/r4_worker.py --gpu $GPU --jobs scripts/smoke_jobs.txt
ls outputs_smoke/runs/site3_core_seq_seed42_cs.npz && echo "SMOKE TEST PASSED"
