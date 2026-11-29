#!/usr/bin/env bash
set -euo pipefail
seed="$1"; arm="$2"
root=/mnt/data/kaigeliang/half_cheetah_pitch_independent_20261123
base=/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117
python=/mnt/data/kaigeliang/half_cheetah_study_20261114/.venv/bin/python
export PYTHONPATH="$base:$root/source" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$root/tmp"
"$python" "$root/source/from_scratch.py" "$root/from_scratch" --seed "$seed" --arm "$arm"
"$python" "$root/source/scratch_evaluate.py" evaluate "$root" --seed "$seed" --arm "$arm"
printf 'complete\n' > "$root/logs/scratch-${arm}-${seed}.complete"
