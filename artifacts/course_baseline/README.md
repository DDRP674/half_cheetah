# Course baseline: HalfCheetah-v5 + SAC

The CUDA baseline runs in this directory trained for 500,000 steps each. Every checkpoint uses 30 deterministic evaluation episodes with episode seeds 100000–100029. Final policies were evaluated with reset noise 0.1 and 0.2. Training uses the original environment reward.

| Training seed | Default mean return | Reset noise 0.2 mean return | Training device |
|---|---:|---:|---|
| 0 | 9623.67 | 9626.44 | CUDA, RTX A6000 |
| 1 | 7221.87 | 7234.60 | CUDA, RTX A6000 |

Per-seed configurations, receipts, episode results and compressed step results are under `results/baseline/seed_<n>/`. The final models are in the [CUDA weight directory](../../weights/course_baseline/sac_default_reward/). The representative [seed 0 replay](results/baseline/course_report/final_seed0_floor_visible.mp4) was rendered on CPU using the CUDA-trained policy.

The [course baseline archive](https://github.com/DDRP674/half_cheetah/tree/archive/cpu-experiments/artifacts/course_baseline) contains the CPU seed 2 and the original three-seed aggregate plots and tables.

## Provenance and reproducibility

The runs used a standalone copy based on commit `1dff7765bcf67e008ab4359e4b0b2a91de220c84`, with the final evaluation timing fix and the optional observation-noise wrapper included in this branch. The wrapper was disabled for all baseline runs. `source-sha256.txt` was captured for the standalone training copy; the original run manifests have null Git fields because that copy was not itself a Git checkout. Original manifests and generated reports contain historical machine-specific paths and are preserved for provenance, not as commands to run. `environment-freeze.txt` records installed packages; Python was 3.11.13, Torch 2.8.0+cu128, Gymnasium 1.4.0, MuJoCo 4.0.0, and SB3 2.9.2. These Linux packages differ from the repository's Windows CUDA requirements; use an appropriate uv environment and record any deviations.

Each replay buffer is approximately 294 MB and remains on the training server in the corresponding run's `models/final_replay_buffer.pkl`; buffers are not included here. Final model files support evaluation but intermediate checkpoints do not contain replay buffers and cannot exactly resume SAC training. TensorBoard event files and intermediate models also remain on the server. The CUDA final models, episode results, compressed step results, and demonstration videos are included.

From the repository root, after installing the pinned dependencies in a uv-managed environment:

```bash
uv run python train_mujoco.py --seed 0 --device auto
uv run python evaluate_mujoco.py --model-path weights/course_baseline/sac_default_reward/seed_0/seed-0-gpu1/models/final_model.zip --output-dir /tmp/halfcheetah-evaluation --eval-episodes 30 --eval-seed 100000 --video-episodes 0
```

The training command reproduces the protocol, not necessarily the same bitwise trajectory. To generate a CUDA-only summary, pass the two retained run directories to `visualization/generate_report.py` and choose a new output directory. Rendering on headless Linux may require `MUJOCO_GL=egl`.
