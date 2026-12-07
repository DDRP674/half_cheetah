# Steady Before Smooth

**Torso-Aware Reward Shaping for HalfCheetah Locomotion**  

This project provides SAC training and policy evaluation for `HalfCheetah-v5`, with optional action-smoothness, torso-upright, and leg-coordination reward shaping. It includes multi-seed experiment runners, checkpoint downloads, video recording, and tools for generating training summaries. Policies are evaluated using the original environment reward.

## Repository layout

```text
train_mujoco.py                   SAC training, checkpoints, evaluation, and videos
baseline_core.py                  Environment construction, reward shaping, rollout metrics
callbacks.py                      Periodic evaluation and training metric logging
evaluate_mujoco.py                Frozen-checkpoint evaluation and video recording
evaluate_observation_noise.py     Historical noise helper (see reproduction limitations)
run_baseline.cmd / .ps1           Windows multi-seed pipeline
run_smoothness_grid.cmd / .ps1    Action-smoothing coefficient sweep
run_upright_ablation.cmd / .ps1   Upright and smoothing ablation
run_coordination_ablation.*      Additional coordination experiments
visualization/generate_report.py Cross-seed tables and training plots
track3_cuda/                     Historical cluster dispatcher and summary plotting code
configs/                         Reference settings and recorded CUDA configurations
results/halfcheetah_cuda_20261126/ Raw records, provenance, summaries, and timing/AUC data
weights/                         Release downloader, checkpoint registry, and SHA-256 hashes
tests/                           Implementation and pipeline tests
track3_videos/                    Final narrated demonstration and earlier archived replay
```

Run all commands from the directory containing this README and `train_mujoco.py`; do not prepend an additional `baseline/` directory. PowerShell examples use backticks for line continuation. In Bash, replace them with backslashes or put the command on one line.

## 1. Install and check the environment

The recorded environment uses Python **3.11.13**, Gymnasium **1.4.0**, MuJoCo **4.0.0**, Stable-Baselines3 **2.9.2**, and PyTorch **2.8.0**. Training supports CUDA and CPU execution; the evaluation examples below run policies on CPU.

### Windows / Conda

Open a Conda-enabled PowerShell terminal in the project root:

```powershell
conda create -n embodiedai python=3.11.13 -y
conda activate embodiedai
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

Skip environment creation if `embodiedai` already exists. `requirements.txt` pins Windows CUDA 12.6 PyTorch builds; the extra index resolves their `+cu126` versions.

Check installed versions, CUDA access, and environment dimensions:

```powershell
python -c "import gymnasium, mujoco, stable_baselines3, torch; print('Gymnasium', gymnasium.__version__, 'MuJoCo', mujoco.__version__, 'SB3', stable_baselines3.__version__, 'Torch', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
python -c "import gymnasium as gym; e=gym.make('HalfCheetah-v5'); o,_=e.reset(seed=0); print('Observation:', o.shape, 'Action:', e.action_space); e.close()"
```

Expected dimensions are **17 observations** and **6 actions** bounded by `[-1, 1]`. Use `--device cpu` or `-Device cpu` for local CPU runs.

### Linux / CUDA archive environment

`requirements-cuda.txt` records the broader Linux CUDA environment, including platform-specific NVIDIA packages. Install it in a separate Python 3.11 environment:

```bash
conda create -n embodiedai python=3.11.13 -y
conda activate embodiedai
python -m pip install -r requirements-cuda.txt
export MUJOCO_GL=egl
```

The `MUJOCO_GL` setting supports headless rendering. Use `--video-episodes 0` to skip automatic videos. The `.cmd` / `.ps1` batch runners target Windows; use the Python entry points on Linux.

## 2. Check the pipeline

Preview the Windows commands without training:

```powershell
.\run_baseline.cmd -DryRun
```

Run a short pipeline check:

```powershell
.\run_baseline.cmd -SmokeTest -Seeds 0 -Device cpu
```

The equivalent direct Python check works on either operating system:

```bash
python train_mujoco.py --total-steps 20 --eval-freq 10 --eval-episodes 1 --metric-freq 2 --max-episode-steps 5 --video-episodes 0 --learning-starts 1 --batch-size 2 --buffer-size 100 --no-save-replay-buffer --device cpu --output-root tmp/baseline-smoke
```

This checks training, checkpoints, and evaluation using 20 steps. Its outputs are development checks and must not be included in research results.

## 3. Train the baseline and course experiments

### Full Windows baseline pipeline

```powershell
.\run_baseline.cmd -Device cuda -BatchId baseline-reproduction
```

The runner uses `conda run -n embodiedai` and sequentially trains seeds `0,1,2` for **500,000 steps each**. Every 50,000 steps it saves a checkpoint and evaluates 30 deterministic episodes. It then evaluates the final policy at reset-noise scales 0.10 and 0.20, records videos, saves the final model and replay buffer, and generates a cross-seed report. A failed seed stops the pipeline.

Optional environment, seed, and output settings:

```powershell
.\run_baseline.cmd -CondaEnvironment embodiedai -Seeds 0,1,2 `
  -Device cuda -OutputRoot results -BatchId baseline-custom
```

Default outputs:

```text
results/baseline/seed_<seed>/<batch-id>-seed-<seed>/
results/baseline/batches/<batch-id>/batch_manifest.json
results/baseline/batches/<batch-id>/report/
```

### Direct Python training

Run one baseline seed explicitly, then repeat with seeds 1 and 2 and corresponding run names:

```powershell
python train_mujoco.py --env-id HalfCheetah-v5 --algo sac `
  --total-steps 500000 --seed 0 --device cuda `
  --eval-freq 50000 --eval-episodes 30 --eval-seed 100000 `
  --reset-noise-scale 0.1 --robust-reset-noise-scale 0.2 `
  --experiment baseline --run-name reproduction-seed-0 --output-root results
```

Existing run names receive a unique suffix. Final replay-buffer saving is enabled by default. The recorded CUDA configurations disabled replay-buffer saving and automatic videos; add `--no-save-replay-buffer --video-episodes 0` to match those storage settings.

### Action smoothing and upright shaping

```powershell
# Nine runs: smoothing weights 0.03, 0.1, 0.3, each on seeds 0,1,2.
.\run_smoothness_grid.cmd -Device cuda -BatchId smoothness-reproduction

# Six runs: upright weight 0.5, smoothing weights 0 and 0.3, seeds 0,1,2.
.\run_upright_ablation.cmd -Device cuda -BatchId upright-reproduction
```

Both runners accept `-DryRun` and `-SmokeTest`. A single S+U run can also be launched directly:

```powershell
python train_mujoco.py --seed 0 --device cuda --total-steps 500000 `
  --action-smoothness-lambda 0.3 --torso-upright-lambda 0.5 `
  --experiment smooth_upright --run-name reproduction-seed-0
```

Run additional coordination experiments with `run_coordination_ablation.cmd`. Use `--coordination-lambda` when launching a single training run directly.

### Shared training settings

| Parameter | Value |
| :--- | :--- |
| Algorithm / policy | SAC / `MlpPolicy`, hidden layers `[256, 256]` |
| Environment steps per seed | 500,000 |
| Learning rate | 0.0003 |
| Batch size / replay capacity | 256 / 1,000,000 |
| Learning starts | 100 steps |
| Discount / target update coefficient | 0.99 / 0.005 |
| Training frequency / gradient steps | 1 / 1 |
| Entropy coefficient | Automatic |
| Training reset noise / observation noise | 0.10 / none |
| Observation normalization | Disabled |
| Checkpoint interval | 50,000 steps |
| Periodic evaluation | 30 deterministic episodes, IDs 100000-100029 |

## 4. Download and evaluate the archived policies

The [weight registry](weights/README.md) maps **87 CUDA-trained 500k-step policies** to their experiments and seeds. The [release](https://github.com/DDRP674/half_cheetah/releases/tag/v1.0-cuda-weights) has three bundles: course seeds 0-2 (27 policies), main ablation seeds 5-12 (56 policies), and extension seeds 3-4 (4 policies).

Install the GitHub CLI (`gh`) and make sure it is on `PATH`, then run:

```powershell
# Download and verify all bundles.
python weights/download_weights.py

# Alternatively, download only the main eight-seed ablation.
python weights/download_weights.py --cohort cuda_seeds_5_12

# Verify all previously downloaded checkpoints.
python weights/download_weights.py --verify-only
```

If only one cohort is downloaded, also pass `--cohort cuda_seeds_5_12` to `--verify-only`. The downloader, registry, and existing checkpoint-loading code are retained unchanged.

### Clean and reset-noise evaluation

After downloading the course bundle, evaluate a baseline policy using the fixed course episode IDs:

```powershell
python evaluate_mujoco.py `
  --model-path weights/halfcheetah_cuda_20261126/course_seeds_0_2/baseline/seed_0/final_model.zip `
  --output-dir results/reevaluation/course-baseline-seed-0 `
  --eval-episodes 30 --eval-seed 500000 --checkpoint-step 500000 `
  --reset-noise-scale 0.1 --robust-reset-noise-scale 0.2 `
  --device cpu --video-episodes 1
```

This evaluates both reset scales, writes per-episode/per-step CSVs and summaries, and records one video per condition. For the main ablation, select a policy under `cuda_seeds_5_12/<arm>/seed_<seed>/final_model.zip`, use **60 episodes** and **`--eval-seed 656000`**, and repeat for seeds 5-12. Use a separate empty output directory for each checkpoint. Match episode IDs and budgets across all variants in a cohort.

Automatic final evaluation during training uses the periodic episode list starting at 100000. Re-run final evaluation with IDs **500000-500029** (course) or **656000-656059** (ablation) to match the archived final-evaluation protocol.

### Record a selected rollout

This example records a selected episode from a policy trained with smoothing and upright shaping:

```powershell
python evaluate_mujoco.py `
  --model-path weights/halfcheetah_cuda_20261126/cuda_seeds_5_12/upright/seed_11/final_model.zip `
  --output-dir results/replay/upright-seed-11-episode-656039 `
  --eval-seed 656039 --eval-episodes 1 --video-episodes 1 --device cpu
```

Use arm `pitch_upright` with a separate output directory to inspect a downloaded policy trained with smoothing, pitch-rate damping, and upright shaping. The default `track` camera follows the torso; a 1,000-step episode at 20 FPS produces about 50 seconds of video.

Watch the final narrated demonstration, [Steady Before Smooth (59 seconds)](track3_videos/Track_3_HalfCheetah_Steady_Before_Smooth_Demo.mp4). The [earlier archived replay](track3_videos/Track_3_HalfCheetah_CUDA_Stability_Demo.mp4) is also available. If the videos appear as Git LFS pointers in your checkout, run `git lfs pull` from a Git clone to retrieve them.

### Reproduction limitations in this snapshot

Baseline, smoothing, upright, coordination, and clean/reset checkpoint-evaluation entry points are present. Two historical experiment components require the original cluster source or further implementation:

- `train_mujoco.py` exposes no pitch-rate penalty option, and `baseline_core.py` does not implement that term. R-containing policies can be downloaded and evaluated, but cannot be retrained with this training entry point as supplied. Archived configurations are records, not a supported `--config` input; the pitch-rate configuration also lacks a separate pitch-rate coefficient field.
- `evaluate_observation_noise.py` passes `observation_noise_std` to `make_env`, whose current signature does not accept it. This helper cannot regenerate the noise evaluations as supplied. The historical `track3_cuda/supplement_cuda_dispatch.py` also requires Linux `fcntl`, missing cluster modules `dispatch` and `evaluate`, and the original server directory layout. Its code is retained.

Existing downloaded policies can be loaded without reconstructing their training reward. Use `evaluate_mujoco.py` for the supported clean and reset-noise evaluations.

## 5. Inspect outputs and generate summaries

A completed training run contains:

```text
config.json                      Resolved training parameters
manifest.json                    Software, hardware, command, and source provenance
completion.json                  Written after successful completion
train_monitor.csv                Training episode returns and lengths
training_metrics.csv             Actor, critic, and entropy-related metrics
checkpoints/                     Periodic SAC checkpoints
models/final_model.zip           Final policy
models/final_replay_buffer.pkl   Replay buffer, unless disabled
tensorboard/                     SB3 logs and progress.csv
evaluations/episodes.csv         Episode returns, components, and behavior metrics
evaluations/steps.csv            Step-level evidence
evaluations/checkpoints.csv      Evaluation summaries
videos/                          Final clean and reset-noise videos
```

Aggregate completed training runs, replacing the paths with actual run directories:

```powershell
python visualization/generate_report.py `
  --run-dir results/baseline/seed_0/baseline-reproduction-seed-0 `
  --run-dir results/baseline/seed_1/baseline-reproduction-seed-1 `
  --run-dir results/baseline/seed_2/baseline-reproduction-seed-2 `
  --output-dir results/baseline_report
```

Outputs include per-seed and cross-seed CSV tables, a LaTeX summary, high/low-return trajectory candidates, learning curves, loss plots, reward-component plots, and a report manifest. The summary includes sample SD, SEM, and a 95% Student-t confidence interval across seeds. Use completed training runs for training AUC and timing; standalone re-evaluation outputs contain evaluation timings and no training curve.

View training logs with:

```powershell
tensorboard --logdir results
```
