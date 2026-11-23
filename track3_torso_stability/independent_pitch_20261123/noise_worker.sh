#!/usr/bin/env bash
set -euo pipefail
study="$1";seed="$2";arm="$3"
root=/mnt/data/kaigeliang/half_cheetah_pitch_independent_20261123
base=/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117
python=/mnt/data/kaigeliang/half_cheetah_study_20261114/.venv/bin/python
export PYTHONPATH="$base:$root/source" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$root/tmp"
"$python" "$root/source/noise_holdout.py" evaluate "$root" --study "$study" --seed "$seed" --arm "$arm"
printf 'complete\n' > "$root/logs/noise-${study}-${arm}-${seed}.complete"
