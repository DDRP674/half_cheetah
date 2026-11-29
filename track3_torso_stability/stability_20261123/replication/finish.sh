#!/usr/bin/env bash
set -euo pipefail
root=/mnt/data/kaigeliang/half_cheetah_replication_20261123
old=/mnt/data/kaigeliang/half_cheetah_stability_20261123
base=/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117
py=/mnt/data/kaigeliang/half_cheetah_study_20261114/.venv/bin/python
export PYTHONPATH="$base:$old/source:$root/source" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
trap 'printf "FAILED line %s\n" "$LINENO" > "$root/status.txt"' ERR
while :; do
 remaining=0
 for arm in smooth_control upright smooth_pitch pitch_upright; do for seed in 8 9 10 11 12; do
  f="$root/logs/$arm-$seed"; [[ -f "$f.complete" ]] && continue
  remaining=$((remaining+1)); [[ -f "$f.pid" ]] || { echo "missing $f" >&2; exit 1; }
  state=$(ps -o stat= -p "$(cat "$f.pid")" | tr -d ' '); [[ -n "$state" && "$state" != Z* ]] || { echo "failed $f" >&2; exit 1; }
 done; done
 printf '%s workers remaining\n' "$remaining" > "$root/status.txt"
 (( remaining == 0 )) && break
 sleep 45
done
"$py" "$root/source/replicate.py" summarize > "$root/logs/summary.log" 2>&1
printf 'COMPLETE\n' > "$root/status.txt"
