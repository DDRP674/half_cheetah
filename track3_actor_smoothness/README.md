# Track 3 temporal action regularization pilot

This pilot adds the mean squared difference between deterministic actions at adjacent replay states to the SAC actor loss. It follows the temporal part of CAPS. The environment reward remains the original HalfCheetah return. The first pilot used actor loss weight 10. The follow-up uses 1.0. These weights act on the actor objective and have a different scale from the existing reward penalty λ=0.3. [CAPS paper](https://arxiv.org/abs/2012.06644)

## Reproduce

The input is the Track 3 rerun source snapshot based on `52f40eeef6367e5a45b7c2b4fb7aa86a2bed68ed`, including its observation-noise evaluation option. Use the existing Track 3 runtime with Stable-Baselines3 2.9.2, Gymnasium 1.4.0, MuJoCo 4.0.0, and PyTorch 2.8.0. Set the four paths to absolute paths before running the commands.

```bash
# PATCH_DIR contains this README and the files beside it.
# REF_DIR contains the reference baseline source and its results directory.
# STUDY_DIR is a new writable directory for this pilot.
# TRAINING_PYTHON is the Python executable in the Track 3 environment.

mkdir -p "$STUDY_DIR"
cp -R "$REF_DIR/baseline" "$STUDY_DIR/"
cp "$PATCH_DIR/temporal_sac.py" "$PATCH_DIR/SB3_LICENSE" "$STUDY_DIR/baseline/"
cp "$PATCH_DIR/evaluate.py" "$PATCH_DIR/run_pilot.sh" "$STUDY_DIR/"
patch -d "$STUDY_DIR" -p1 < "$PATCH_DIR/train.patch"
TEMPORAL_ACTOR_WEIGHT=1.0 bash "$STUDY_DIR/run_pilot.sh" "$REF_DIR" "$TRAINING_PYTHON" 0 1 2
```

The last three arguments assign GPUs to training seeds 0, 1, and 2. The script starts the three 100,000-step training runs and evaluates the existing unmodified and fixed reward-penalty checkpoints from the same training step. It uses the periodic 100k checkpoint for each method. Each condition uses the same 30 deterministic episode seeds, `502000–502029`, for each trained seed. Conditions are default, reset noise 0.2, and observation noise σ=0.05 at default reset noise. Per-episode metrics and checkpoint hashes go in `evaluation/`. `summary.json` contains seed-level results and three-seed aggregates.

Read return together with forward reward, control cost, and mean speed. For dynamics, use mean applied action change, torso pitch P90, torso pitch change per second, and prolonged inversion. Pitch statistics exclude the first five seconds. Prolonged inversion is more than 10% of a rollout spent beyond ±90° of upright. The 100k pilot is a development comparison against the current fixed-penalty method. A full-budget result requires matching the 500k protocol and evaluating new episode seeds.
