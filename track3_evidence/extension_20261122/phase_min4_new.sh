#!/usr/bin/env bash
set -euo pipefail
seed="$1"
root=/mnt/data/kaigeliang/half_cheetah_extension_20261122
base=/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117
python=/mnt/data/kaigeliang/half_cheetah_study_20261114/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$base" TMPDIR="$root/tmp"
while [ ! -f "$root/logs/baseline_seed${seed}.complete" ] || [ ! -f "$root/logs/smooth_0p3_seed${seed}.complete" ]; do sleep 30; done
"$python" "$root/source/phase_matched.py" "$root" "$root/analysis/phase_min4" "$seed" --min-cycle-steps 4
printf 'complete\n' > "$root/logs/phase_min4_new${seed}.complete"
