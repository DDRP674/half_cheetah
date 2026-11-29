#!/usr/bin/env bash
set -euo pipefail
seed="$1"
root=/mnt/data/kaigeliang/half_cheetah_extension_20261122
base=/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117
python=/mnt/data/kaigeliang/half_cheetah_study_20261114/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$base" TMPDIR="$root/tmp"
for group in baseline smooth_0p3; do
 "$python" "$root/source/evaluate_primary.py" "$base" "$root/analysis/fresh" "$group" "$seed" --episode-start 620000 --episodes 60
done
printf 'complete\n' > "$root/logs/fresh${seed}.complete"
