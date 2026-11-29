#!/usr/bin/env bash
set -euo pipefail
seed="$1"; gpu="$2"; group="$3"; existing_pid="${4:-}"
root=/mnt/data/kaigeliang/half_cheetah_extension_20261122
base=/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117
python=/mnt/data/kaigeliang/half_cheetah_study_20261114/.venv/bin/python
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$base" TMPDIR="$root/tmp"
cd "$root"
if [ -n "$existing_pid" ]; then
 while kill -0 "$existing_pid" 2>/dev/null; do
  state=$(ps -o stat= -p "$existing_pid" 2>/dev/null || true)
  case "$state" in Z*|'') break;; esac
  sleep 20
 done
else
 weight=0; if [ "$group" = smooth_0p3 ]; then weight=.3; fi
 "$python" "$base/baseline/train_mujoco.py" --env-id HalfCheetah-v5 --algo sac --total-steps 500000 --eval-freq 50000 --eval-episodes 30 --eval-seed 100000 --seed "$seed" --reset-noise-scale .1 --robust-reset-noise-scale .2 --output-root "$root/results" --experiment "$group" --run-name "main-rerun-seed-$seed" --device cuda --action-smoothness-lambda "$weight" --video-episodes 0 --save-replay-buffer
fi
model="$root/results/$group/seed_$seed/main-rerun-seed-$seed/models/final_model.zip"
test -s "$model" || { echo "Training failed: missing $model" >&2; exit 1; }
"$python" "$root/source/evaluate_primary.py" "$root" "$root/analysis/primary" "$group" "$seed"
"$python" "$root/source/evaluate_primary.py" "$root" "$root/analysis/fresh" "$group" "$seed" --episode-start 620000 --episodes 60
printf 'complete\n' > "$root/logs/${group}_seed${seed}.complete"
