#!/bin/bash
# Trains every model of the paper. Restart-safe: finished runs (outputs/runs/<tag>.npz) are skipped,
# so the script can simply be rerun after an interruption. Workers share the job lists through lock files.
#   GPUS="0 1"  WORKERS=4  PY=python  bash scripts/launch.sh
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}; WORKERS=${WORKERS:-4}; PY=${PY:-python}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
mkdir -p outputs/logs
for g in $GPUS; do
  for w in $(seq 1 $WORKERS); do
    setsid nohup $PY src/r4_worker.py --gpu $g --jobs scripts/jobs_r4.txt --clear-stale > outputs/logs/worker_g${g}_w${w}.log 2>&1 & sleep 2
  done
  # ex-ante information set (covariates lagged by one step) and the augmented variant
  setsid nohup $PY src/r4_worker.py --gpu $g --jobs scripts/jobs_r4x.txt > outputs/logs/workerx_g${g}.log 2>&1 & sleep 1
  setsid nohup $PY src/r4_worker.py --gpu $g --jobs scripts/jobs_r4aug.txt > outputs/logs/workeraug_g${g}.log 2>&1 & sleep 1
  # PathFusionNet (sequence-input core): ablations, ex-ante and augmented variants
  setsid nohup $PY src/r4_worker.py --gpu $g --jobs scripts/jobs_r4seq.txt > outputs/logs/workerseq_g${g}.log 2>&1 & sleep 1
done
echo "workers started; progress: ls outputs/runs/*.npz | wc -l   (2,562 runs in total)"
