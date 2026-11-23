#!/usr/bin/env bash
set -euo pipefail
root=/mnt/data/kaigeliang/half_cheetah_stability_20261123
base=/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117
py=/mnt/data/kaigeliang/half_cheetah_study_20261114/.venv/bin/python
export PYTHONPATH="$base:$root/source" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
status="$root/finish_status.txt"
trap 'printf "FAILED at line %s\n" "$LINENO" > "$status"' ERR
wait_for() {
 local prefix=$1 arm seed f pid state
 shift
 local arms=("$@")
 while :; do
  local remaining=0
  for arm in "${arms[@]}"; do
   if [[ "$prefix" == validation- ]]; then seeds=(5 6 7); else seeds=(0 1 2 3 4); fi
   for seed in "${seeds[@]}"; do
    f="$root/logs/${prefix}${arm}-${seed}"
    [[ -f "$f.complete" ]] && continue
    remaining=$((remaining+1))
    [[ -f "$f.pid" ]] || { echo "missing pid $f" >&2; return 1; }
    pid=$(cat "$f.pid");state=$(ps -o stat= -p "$pid" | tr -d ' ')
    [[ -n "$state" && "$state" != Z* ]] || { echo "training failed $f" >&2; return 1; }
   done
  done
  printf '%s remaining %s\n' "$prefix" "$remaining" > "$status"
  (( remaining == 0 )) && return 0
  sleep 45
 done
}
run_batch() {
 local f
 local -a pids=("$@")
 for f in "${pids[@]}"; do wait "$f"; done
}
wait_for '' smooth_control smooth_pitch upright noise upright_noise pitch_upright
"$py" "$root/source/factorial.py" summarize "$root" > "$root/factorial_log.txt"
"$py" "$root/source/select_candidate.py" "$root" > "$root/selection_log.txt"
printf 'Selection locked; waiting for unseen training seeds\n' > "$status"
wait_for validation- smooth_control smooth_pitch upright noise upright_noise pitch_upright
printf 'Calibrating independent-seed gates\n' > "$status"
pids=()
for arm in smooth_control smooth_pitch; do for seed in 5 6 7; do
 "$py" "$root/source/gate_validation.py" calibrate "$root" --group "$arm" --seed "$seed" > "$root/logs/calibrate-$arm-$seed.log" 2>&1 & pids+=("$!")
done; done
run_batch "${pids[@]}"
"$py" "$root/source/gate_validation.py" prepare "$root"
printf 'Evaluating independent models\n' > "$status"
pids=()
for arm in smooth_control smooth_pitch; do for seed in 5 6 7; do for kind in raw gate; do
 "$py" "$root/source/gate_validation.py" evaluate "$root" --group "$arm" --seed "$seed" --kind "$kind" > "$root/logs/confirm-gate-$arm-$seed-$kind.log" 2>&1 & pids+=("$!")
done; done; done
arms=$("$py" "$root/source/validation_eval.py" arms "$root")
for arm in $arms; do for seed in 5 6 7; do
 "$py" "$root/source/validation_eval.py" evaluate "$root" --arm "$arm" --seed "$seed" > "$root/logs/confirm-arm-$arm-$seed.log" 2>&1 & pids+=("$!")
done; done
run_batch "${pids[@]}"
"$py" "$root/source/gate_validation.py" summarize "$root" > "$root/gate_validation_log.txt"
"$py" "$root/source/validation_eval.py" summarize "$root" > "$root/validation_log.txt"
printf 'COMPLETE\n' > "$status"
