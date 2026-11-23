#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 6 ]]; then
    printf 'Usage: %s REF_DIR OUTPUT_DIR PYTHON GPU_SEED0 GPU_SEED1 GPU_SEED2\n' "$0" >&2
    exit 2
fi
reference=$1
output=$2
training_python=$3
gpu_for_seed=("$4" "$5" "$6")
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
uv_bin=$(command -v uv || printf '%s' "$HOME/.local/bin/uv")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$output"
mkdir "$output/logs"
ablation_base=${TORSO_ABLATION_BASE:-}
methods=(torso_cost control)
summary_args=()
if [[ -n "$ablation_base" ]]; then
    methods=(pitch_rate_only inversion_only)
    summary_args=(--ablation)
    mkdir -p "$output/training" "$output/evaluation"
    for method in control torso_cost; do
        test -d "$ablation_base/training/$method"
        ln -s "$ablation_base/training/$method" "$output/training/$method"
        for seed in 0 1 2; do
            for condition in clean reset_02 obs_005; do
                for ext in json npz; do
                    name="$method-seed$seed-$condition.$ext"
                    cp "$ablation_base/evaluation/$name" "$output/evaluation/$name"
                done
            done
        done
    done
fi

evaluate() {
    local method=$1 seed=$2
    CUDA_VISIBLE_DEVICES="" "$uv_bin" run --no-project --python "$training_python" \
        python evaluate.py "$reference" "$output" --method "$method" --seed "$seed"
}

evaluate_references() {
    local seed=$1
    for method in fixed_0p3 parent; do
        evaluate "$method" "$seed" || return
    done
}

train_pair() {
    local seed=$1 gpu=$2
    for method in "${methods[@]}"; do
        printf 'Training %s seed %s on GPU %s\n' "$method" "$seed" "$gpu"
        CUDA_VISIBLE_DEVICES="$gpu" "$uv_bin" run --no-project --python "$training_python" \
            python train.py "$reference" "$output" --method "$method" --seed "$seed" --steps 25000 || return
    done
    for method in "${methods[@]}"; do
        evaluate "$method" "$seed" || return
    done
}

pids=()
for seed in 0 1 2; do
    if [[ -z "$ablation_base" ]]; then
        evaluate_references "$seed" > "$output/logs/references-seed$seed.log" 2>&1 &
        pids+=("$!")
    fi
    train_pair "$seed" "${gpu_for_seed[$seed]}" > "$output/logs/finetune-seed$seed.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if ((failed)); then
    printf 'A training or evaluation job failed. See %s/logs.\n' "$output" >&2
    exit 1
fi
CUDA_VISIBLE_DEVICES="" "$uv_bin" run --no-project --python "$training_python" \
    python evaluate.py "$reference" "$output" "${summary_args[@]}"
