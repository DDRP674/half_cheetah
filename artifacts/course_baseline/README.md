# Course baseline: HalfCheetah-v5 + SAC

Three completed 500,000-step runs, one per seed. Each checkpoint is evaluated on 30 deterministic episodes with episode seeds 100000–100029; final models are evaluated under reset noise 0.1 and 0.2. Training uses default environment reward, with no observation noise, action smoothness or upright penalty. `results/baseline/course_report/` contains the original summary and plots; `results/baseline/seed_<n>/` contains per-run configuration, original provenance, per-episode CSV, compressed per-step CSV, final model and videos. `steps.csv.gz` decompresses to the original `steps.csv`.

| seed | default mean return | reset noise 0.2 mean return | training device |
|---|---:|---:|---|
| 0 | 9623.67 | 9626.44 | CUDA, RTX A6000 |
| 1 | 7221.87 | 7234.60 | CUDA, RTX A6000 |
| 2 | 6776.22 | 6779.19 | CPU |
| mean ± sample SD | 7873.92 ± 1531.62 | 7880.08 ± 1529.44 | — |

These are independent training seeds, not 90 independent training runs. Observation-noise robustness is not assessed by the reset-noise test. Recorded elapsed times for seeds 1 and 2 include an extended process pause; they are not active training time and must not be compared across hardware. Seed 0 was restarted from scratch after GPU contention; the interrupted earlier run is not included. A representative replay in `course_report/final_seed0_floor_visible.mp4` is a CPU replay with only the floor rendering extent altered; because it was replayed on a different device it is not a bitwise reproduction of the original GPU episode.

## Provenance and reproducibility

The runs used a standalone copy based on commit `1dff7765bcf67e008ab4359e4b0b2a91de220c84`, with the final evaluation timing fix and the optional observation-noise wrapper included in this branch. The wrapper was disabled for all baseline runs. `source-sha256.txt` was captured for the standalone training copy; the original run manifests have null Git fields because that copy was not itself a Git checkout. Original manifests and generated reports contain historical machine-specific paths and are preserved for provenance, not as commands to run. `environment-freeze.txt` records installed packages; Python was 3.11.13, Torch 2.8.0+cu128, Gymnasium 1.4.0, MuJoCo 4.0.0, and SB3 2.9.2. These Linux packages differ from the repository's Windows CUDA requirements; use an appropriate uv environment and record any deviations.

Each replay buffer is approximately 294 MB and remains on the training server in the corresponding run's `models/final_replay_buffer.pkl`; buffers are not included here. Final model files support evaluation but intermediate checkpoints do not contain replay buffers and cannot exactly resume SAC training. TensorBoard event files and intermediate models also remain on the server. Final model files, episode results, full compressed step results, plots, and demonstration videos are included.

From the repository root, after installing the pinned dependencies in a uv-managed environment:

```bash
uv run python train_mujoco.py --seed 0 --device auto
uv run python evaluate_mujoco.py --model-path weights/course_baseline/sac_default_reward/seed_0/seed-0-gpu1/models/final_model.zip --output-dir /tmp/halfcheetah-evaluation --eval-episodes 30 --eval-seed 100000 --video-episodes 0
```

The training command reproduces the protocol, not necessarily the same bitwise trajectory. To regenerate the supplied summary from copied artifacts, pass all three run directories to `visualization/generate_report.py` and choose a new output directory. Rendering on headless Linux may require `MUJOCO_GL=egl`.
