#!/usr/bin/env bash
set -euo pipefail
group="$1"; seed="$2"; kind="$3"
root=/mnt/data/kaigeliang/half_cheetah_stability_20261123
base=/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117
python=/mnt/data/kaigeliang/half_cheetah_study_20261114/.venv/bin/python
export PYTHONPATH="$base:$root/source" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$root/tmp"
"$python" "$root/source/observer_followup.py" evaluate "$root" --group "$group" --seed "$seed" --kind "$kind"
printf 'complete\n' > "$root/logs/followup-${group}-${kind}-${seed}.complete"
