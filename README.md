# HalfCheetah experiments

Run the commands below in this directory using Bash on Linux. To check the published results directly from the archived episodes, go to [Verify the results](#verify-the-results). That calculation only needs Python 3 and `diff`.

| Files | Purpose |
| --- | --- |
| [train_mujoco.py](train_mujoco.py), [baseline_core.py](baseline_core.py), [callbacks.py](callbacks.py) | Train SAC policies, apply reward terms, record metrics and save checkpoints. |
| [evaluate_mujoco.py](evaluate_mujoco.py) | Evaluate a saved policy using the original HalfCheetah reward and optionally record a replay. |
| [requirements.txt](requirements.txt), [configs](configs/) | Python dependencies, baseline settings and recorded CUDA configurations. |
| [weights](weights/README.md) | Match a policy to its experiment, download weights and verify checksums. |
| [Archived results](results/halfcheetah_cuda_20261126/) | Episode records, experiment conditions, seed summaries, secondary metrics and the summary calculation. |
| [generate_report.py](visualization/generate_report.py) | Generate tables and learning curves from completed training runs. |
| [Narrated demonstration](track3_videos/Track_3_HalfCheetah_Steady_Before_Smooth_Demo.mp4) | Watch the submitted HalfCheetah policy comparison. |

## Set up Python on Linux

The CUDA experiments used Python 3.11.13, Gymnasium 1.4.0, MuJoCo 4.0.0, Stable-Baselines3 2.9.2 and PyTorch 2.8.0. Select Python 3.11.13 for `python3.11` below. An equivalent Python environment created with Conda or uv can also run these commands. EGL supports headless rendering on Linux. Use `--device cpu` to run training or evaluation on a CPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
export MUJOCO_GL=egl
```

Check the versions, GPU availability and environment dimensions. HalfCheetah-v5 has 17 observations and 6 actions.

```bash
python3 - <<'PY'
import sys
import gymnasium as gym
import mujoco, stable_baselines3, torch
print(sys.version, gym.__version__, mujoco.__version__, stable_baselines3.__version__, torch.__version__)
print('CUDA available', torch.cuda.is_available())
env = gym.make('HalfCheetah-v5')
print('Observation and action shapes', env.observation_space.shape, env.action_space.shape)
env.close()
PY
```

## Check training and evaluation

This 20-step CPU run exercises training, checkpointing and evaluation. It writes to a separate directory from the course runs.

```bash
python3 train_mujoco.py --total-steps 20 --eval-freq 10 --eval-episodes 1 \
  --metric-freq 2 --max-episode-steps 5 --video-episodes 0 --learning-starts 1 \
  --batch-size 2 --buffer-size 100 --no-save-replay-buffer --device cpu --output-root tmp/baseline-smoke
```

## Train the course policies

Train one baseline seed with the course budget. The final two options reduce disk use by omitting the replay buffer and training videos.

```bash
python3 train_mujoco.py --seed 0 --total-steps 500000 --device cuda \
  --experiment baseline --run-name reproduction-seed-0 --output-root results \
  --no-save-replay-buffer --video-episodes 0
```

To train all three baseline seeds in a fresh results directory, use this loop. Each seed writes its own model and evaluation records.

```bash
for seed in 0 1 2; do
  python3 train_mujoco.py --seed "$seed" --total-steps 500000 --device cuda \
    --experiment baseline --run-name "reproduction-seed-$seed" --output-root results \
    --no-save-replay-buffer --video-episodes 0 || break
done
```

The following reward comparisons use seed 0. Repeat with seeds 1 and 2 for the three-seed comparison.

```bash
for weight in 0.03 0.1 0.3; do
  python3 train_mujoco.py --seed 0 --device cuda --experiment "smooth-$weight" \
    --action-smoothness-lambda "$weight" --no-save-replay-buffer --video-episodes 0 || break
done
python3 train_mujoco.py --seed 0 --device cuda --experiment upright-only \
  --torso-upright-lambda 0.5 --no-save-replay-buffer --video-episodes 0
python3 train_mujoco.py --seed 0 --device cuda --experiment smooth-upright \
  --action-smoothness-lambda 0.3 --torso-upright-lambda 0.5 --no-save-replay-buffer --video-episodes 0
python3 train_mujoco.py --seed 0 --device cuda --experiment coordination \
  --coordination-lambda 0.1 --no-save-replay-buffer --video-episodes 0
```

| Shared training setting | Value |
| --- | --- |
| Algorithm and policy | SAC, `MlpPolicy`, hidden layers `[256, 256]` |
| Steps per seed | 500,000 |
| Learning rate | 0.0003 |
| Batch size / replay capacity | 256 / 1,000,000 |
| Learning starts | 100 steps |
| Discount / target update coefficient | 0.99 / 0.005 |
| Training frequency / gradient steps | 1 / 1 |
| Entropy coefficient | Automatic |
| Training reset-noise scale | 0.10 |
| Periodic evaluation | Every 50,000 steps, 30 deterministic episodes with IDs 100000–100029 |

## Evaluate a released policy

Install the GitHub CLI (`gh`). Download and check all 87 policies from the release, or select one cohort with `--cohort cuda_seeds_5_12`. The same cohort option applies to `--verify-only` when only one bundle has been downloaded.

```bash
python3 weights/download_weights.py
python3 weights/download_weights.py --verify-only
```

Use a fresh output directory for each evaluation. Both examples evaluate reset-noise scales 0.10 (clean) and 0.20. The course protocol uses 30 episodes per training seed starting at ID 500000. The eight-seed ablation uses 60 starting at ID 656000.

```bash
weights=weights/halfcheetah_cuda_20261126
python3 evaluate_mujoco.py --model-path "$weights/course_seeds_0_2/baseline/seed_0/final_model.zip" \
  --output-dir results/eval/course-baseline-0 --eval-seed 500000 --eval-episodes 30 \
  --checkpoint-step 500000 --reset-noise-scale 0.1 --robust-reset-noise-scale 0.2 --video-episodes 0 --device cpu
python3 evaluate_mujoco.py --model-path "$weights/cuda_seeds_5_12/upright/seed_11/final_model.zip" \
  --output-dir results/eval/upright-11 --eval-seed 656000 --eval-episodes 60 \
  --checkpoint-step 500000 --reset-noise-scale 0.1 --robust-reset-noise-scale 0.2 --video-episodes 0 --device cpu
```

Record a selected evaluation episode at both reset scales, or watch the [submitted demonstration](track3_videos/Track_3_HalfCheetah_Steady_Before_Smooth_Demo.mp4).

```bash
python3 evaluate_mujoco.py --model-path weights/halfcheetah_cuda_20261126/cuda_seeds_5_12/upright/seed_11/final_model.zip \
  --output-dir results/replay/upright-11-656039 --eval-seed 656039 --eval-episodes 1 --video-episodes 1 --device cpu
```

The training entry point implements the baseline, action smoothing, upright shaping and leg coordination. The evaluator implements clean and increased reset-noise conditions. For pitch-rate damping and observation-noise comparisons, use the [archived episodes](results/halfcheetah_cuda_20261126/episodes.jsonl.gz) to reproduce the reported metrics. Released policies, including those trained with pitch-rate damping, are listed in the [weight registry](weights/manifest.json).

## Verify the results

Recompute the seed summaries from all 16,680 evaluation episodes. An empty diff means the computed JSON matches the submitted summary.

```bash
set -o pipefail
python3 results/halfcheetah_cuda_20261126/summarize.py | diff - results/halfcheetah_cuda_20261126/summary.json
```

To plot learning curves and build cross-seed tables from the three baseline runs above, pass each completed run directory. Repeated run names receive a numeric suffix. In that case, use the directory printed by the trainer for the run you want to plot.

```bash
python3 visualization/generate_report.py \
  --run-dir results/baseline/seed_0/reproduction-seed-0 \
  --run-dir results/baseline/seed_1/reproduction-seed-1 \
  --run-dir results/baseline/seed_2/reproduction-seed-2 \
  --output-dir results/baseline_report
```

To inspect training logs interactively, run `tensorboard --logdir results`.
