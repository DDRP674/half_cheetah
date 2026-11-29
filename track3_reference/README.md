# AIAA 4220 Track 3 Reproduction

The course comparison is SAC versus SAC with the fixed action-change cost λ = 0.3, trained for 500k steps on seeds 0–2. The secondary four-arm ablation starts from those exact three λ = 0.3 final checkpoints and adds 25k steps per arm. The earlier upright-parent study is indexed with the exploratory material.

[Word report](../reports/Track_3_HalfCheetah_Final_Report.docx) · [Per-episode data and source archive](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/reports/Track_3_Reproducibility_Data.zip) · [Figures](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/reports/Track_3_Experiment_Figures.pdf) · [Replay and demo commands](../track3_evidence/README.md)

## Install and check the frozen environment

Extract the data archive to a writable directory. Set `BUNDLE` to that directory, `REPO` to this checkout, `RUN_ROOT` to a writable experiment root on the data volume, and `PYTHON_BIN` to an absolute Python 3.11.13 interpreter from the Track 3 environment.

The archive contains the training source used for the 500k runs, its requirements and the environment receipt. The original 500k runs used an RTX A6000 with PyTorch 2.8.0 and CUDA 12.8. The verified continuation and replay ran on CPU, with Gymnasium 1.4.0, MuJoCo 4.0.0, SB3 2.9.2 and NumPy 2.4.6. To prepare a new Linux CPU environment, install the versions used by the verification commands.

```bash
python3.11 -m venv "$RUN_ROOT/.venv"
PYTHON_BIN="$RUN_ROOT/.venv/bin/python"
"$PYTHON_BIN" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
"$PYTHON_BIN" -m pip install -r "$BUNDLE/source/continuation-requirements.txt"
```

```bash
export PYTHONPATH="$BUNDLE/source"
"$PYTHON_BIN" -c 'import gymnasium, mujoco, stable_baselines3, torch; print(gymnasium.__version__, mujoco.__version__, stable_baselines3.__version__, torch.__version__)'
```

The original requirements list uses a CUDA-specific Torch wheel. Use the archived environment receipt when reproducing the GPU runs. The demo builder requires FFmpeg with `-fps_mode`. The verified replay environment used the FFmpeg bundled with ImageIO-FFmpeg and Mesa llvmpipe.

## Train and evaluate the course comparison

Run from the data directory. `DEVICE` selects the training device. Every evaluation uses CPU and the unmodified task reward.

```bash
cd "$RUN_ROOT"
for seed in 0 1 2; do
  for group in baseline smooth_0p3; do
    weight=0
    if [ "$group" = smooth_0p3 ]; then weight=.3; fi
    "$PYTHON_BIN" "$BUNDLE/source/baseline/train_mujoco.py" \
      --env-id HalfCheetah-v5 --algo sac --total-steps 500000 --eval-freq 50000 \
      --eval-episodes 30 --eval-seed 100000 --seed "$seed" --reset-noise-scale .1 \
      --robust-reset-noise-scale .2 --output-root "$RUN_ROOT/results" --experiment "$group" \
      --run-name "main-rerun-seed-$seed" --device "$DEVICE" \
      --action-smoothness-lambda "$weight" --video-episodes 0 --save-replay-buffer
    "$PYTHON_BIN" "$REPO/track3_evidence/evaluate_primary.py" "$RUN_ROOT" \
      "$RUN_ROOT/analysis/unified_final_noise_20261119" "$group" "$seed"
  done
done
```

The stored result CSVs in the data bundle cover all 720 final episodes in this comparison. Each evaluation receipt identifies its checkpoint hash and common episode range. The evaluated conditions are clean, reset noise 0.2, and observation noise σ = 0.05 and 0.10.

## Continue the four-arm diagnosis on CPU

```bash
bash "$REPO/track3_torso_stability/run_primary_parent.sh" \
  "$RUN_ROOT" "$ABLATION_OUTPUT" "$PYTHON_BIN"
"$PYTHON_BIN" "$REPO/track3_torso_stability/verify_rollouts.py" \
  "$ABLATION_OUTPUT/primary_parent_ablation.json"
```

The launcher fingerprints the parent model, primary-table receipt, replay buffer, configuration and source. It starts from the parent weights and optimizers, keeps the same last 75k transitions per seed, and verifies all 2,700 paired episodes after training. Use a fresh output directory. The archived source bundle can replay the exact environment and checkpoint protocol. Newly trained parent files need their own primary evaluation receipts.

## Reproduce the action analysis and figures

```bash
for seed in 0 1 2; do
  "$PYTHON_BIN" "$REPO/track3_evidence/action_variation_audit.py" \
    "$RUN_ROOT" "$REPO/track3_evidence/data/action_variation" "$seed"
done
"$PYTHON_BIN" "$REPO/track3_evidence/plot_action_variation.py" \
  "$REPO/track3_evidence/data/action_variation" "$REPO/track3_evidence/data/action_variation/figure.png"
"$PYTHON_BIN" "$REPO/track3_evidence/plot_evidence.py" \
  "$REPO/track3_evidence/data" "$REPO/reports/Track_3_Experiment_Figures.pdf"
```

The action audit verifies all 180 clean final trajectories against archived step logs and reports the checkpoint curves, the spectrum of consecutive-command differences, and speed-matched L2. The full-resolution checkpoints, replay buffers and step traces stay on the TAI data volume. The data archive contains per-episode outcomes, configuration and model hashes so results can be inspected without those larger files.

TAI archive roots used in this report

- 500k source and checkpoints at `/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117`.
- Four-arm models, runtime, action audit and 2,700 trajectory records at `/mnt/data/kaigeliang/half_cheetah_primary_parent_20261120_bVsUv6`.
