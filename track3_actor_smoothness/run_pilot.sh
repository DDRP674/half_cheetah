#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 5 ]]; then
    printf 'Usage: [TEMPORAL_ACTOR_WEIGHT=10] %s REF_DIR PYTHON GPU_FOR_SEED0 GPU_FOR_SEED1 GPU_FOR_SEED2\n' "$0" >&2
    exit 2
fi
reference=$1
training_python=$2
study=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
temporal_actor_weight=${TEMPORAL_ACTOR_WEIGHT:-10}
shift 2
gpu_for_seed=("$@")
if [[ -e "$study/results" || -e "$study/evaluation" ]]; then
    printf 'Use a fresh study directory for each batch.\n' >&2
    exit 2
fi

cd "$study"
uv_bin=$(command -v uv || printf '%s' "$HOME/.local/bin/uv")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p logs

evaluate_reference() {
    local seed=$1
    for group in baseline smooth_0p3; do
        CUDA_VISIBLE_DEVICES="" "$uv_bin" run --no-project --python "$training_python" \
            python evaluate.py "$reference" "$study" --group "$group" --seed "$seed" || return
    done
}

train_and_evaluate() {
    local seed=$1 gpu=$2
    CUDA_VISIBLE_DEVICES="$gpu" "$uv_bin" run --no-project --python "$training_python" \
        python -m baseline.train_mujoco \
        --experiment temporal_actor --temporal-actor-lambda "$temporal_actor_weight" \
        --seed "$seed" --device cuda --total-steps 100000 \
        --eval-freq 50000 --eval-episodes 30 --eval-seed 100000 \
        --output-root "$study/results" --run-name pilot-100k \
        --no-save-replay-buffer --video-episodes 0 || return
    CUDA_VISIBLE_DEVICES="" "$uv_bin" run --no-project --python "$training_python" \
        python evaluate.py "$reference" "$study" --group temporal_actor --seed "$seed"
}

pids=()
for seed in 0 1 2; do
    evaluate_reference "$seed" > "logs/reference-seed$seed.log" 2>&1 &
    pids+=("$!")
    train_and_evaluate "$seed" "${gpu_for_seed[$seed]}" > "logs/temporal-actor-seed$seed.log" 2>&1 &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if ((failed)); then
    printf 'One or more jobs failed. See logs/.\n' >&2
    exit 1
fi
CUDA_VISIBLE_DEVICES="" "$uv_bin" run --no-project --python "$training_python" \
    python evaluate.py "$reference" "$study"
