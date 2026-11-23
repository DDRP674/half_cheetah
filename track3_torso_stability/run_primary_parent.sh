#!/usr/bin/env bash
set -euo pipefail

reference=$(cd -- "${1:?Provide the main 500k rerun directory}" && pwd)
output=${2:?Provide an output directory on the data volume}
python=${3:?Provide the pinned Python executable}
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$output/logs" "$output/tmp"
output=$(cd -- "$output" && pwd)
cd -- "$output"
export PYTHONPATH="$reference${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$output/tmp" CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
study="$source_dir/primary_parent_ablation.py"
"$python" "$study" prepare "$reference" "$output"

run_arm() {
    local seed=$1 arm=$2
    if [[ "$arm" != fixed_0p3 && ! -f "$output/training/$arm/seed_$seed/completion.json" ]]; then
        "$python" "$study" train "$output" "$seed" "$arm" || return
    fi
    "$python" "$study" evaluate "$output" "$seed" "$arm"
}

pids=()
for seed in 0 1 2; do
    for arm in control pitch_rate_only inversion_only torso_cost fixed_0p3; do
        run_arm "$seed" "$arm" >>"$output/logs/$arm-seed$seed.log" 2>&1 &
        pids+=("$!")
    done
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if ((status)); then exit "$status"; fi
"$python" "$study" summarize "$output"
