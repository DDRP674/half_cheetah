#!/usr/bin/env bash
set -euo pipefail
seed="$1"
gpu="$2"
root=/mnt/data/kaigeliang/half_cheetah_extension_20261122
base=/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117
python=/mnt/data/kaigeliang/half_cheetah_study_20261114/.venv/bin/python
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$base" TMPDIR="$root/tmp"
cd "$root"
for group in baseline smooth_0p3; do
 weight=0
 if [ "$group" = smooth_0p3 ]; then weight=.3; fi
 "$python" "$base/baseline/train_mujoco.py" --env-id HalfCheetah-v5 --algo sac --total-steps 500000 --eval-freq 50000 --eval-episodes 30 --eval-seed 100000 --seed "$seed" --reset-noise-scale .1 --robust-reset-noise-scale .2 --output-root "$root/results" --experiment "$group" --run-name "main-rerun-seed-$seed" --device cuda --action-smoothness-lambda "$weight" --video-episodes 0 --save-replay-buffer
 "$python" "$root/source/evaluate_primary.py" "$root" "$root/analysis/primary" "$group" "$seed"
 "$python" "$root/source/evaluate_primary.py" "$root" "$root/analysis/fresh" "$group" "$seed" --episode-start 620000 --episodes 60
done
printf 'complete\n' > "$root/logs/seed${seed}.complete"
