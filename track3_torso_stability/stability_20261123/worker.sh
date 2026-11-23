#!/usr/bin/env bash
set -euo pipefail
arm="$1"; seed="$2"
root=/mnt/data/kaigeliang/half_cheetah_stability_20261123
base=/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117
python=/mnt/data/kaigeliang/half_cheetah_study_20261114/.venv/bin/python
export PYTHONPATH="$base:$root/source" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$root/tmp"
if [ "$arm" != smooth_control ] && [ "$arm" != smooth_pitch ]; then
 "$python" "$root/source/variant_train.py" "$root" --arm "$arm" --seed "$seed"
fi
"$python" "$root/source/factorial.py" evaluate "$root" --arm "$arm" --seed "$seed"
printf 'complete\n' > "$root/logs/${arm}-${seed}.complete"
