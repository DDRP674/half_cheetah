#!/usr/bin/env bash
set -euo pipefail
study="$1"; seed="$2"; arm="$3"
root=/mnt/data/kaigeliang/half_cheetah_pitch_independent_20261123
base=/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117
python=/mnt/data/kaigeliang/half_cheetah_study_20261114/.venv/bin/python
export PYTHONPATH="$base:$root/source" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$root/tmp"
if [ "$arm" != parent ] && { [ "$study" = long50 ] || [ "$seed" -ge 3 ]; }; then
 steps=25000; [ "$study" = long50 ] && steps=50000
 "$python" "$root/source/train.py" "$root/reference" "$root/$study" --method "$arm" --parent-group smooth_0p3 --seed "$seed" --steps "$steps" --device cpu
fi
"$python" "$root/source/study.py" evaluate "$root" --study "$study" --seed "$seed" --arm "$arm"
printf 'complete\n' > "$root/logs/${study}-${arm}-${seed}.complete"
