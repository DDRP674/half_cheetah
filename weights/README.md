# HalfCheetah model weights

This directory contains 91 final Stable-Baselines3 SAC checkpoints. Each file is named `final_model.zip`. Paths below are relative to `weights/`.

The checkpoints are stored with Git LFS. After cloning, run `git lfs pull --include="weights/**"` from the repository root to download the model files.

## Course SAC baseline (3)

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`course_baseline/baseline/`](./course_baseline/baseline/) | 0, 1, 2 | 3 |

## Coordination rewards (9)

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`coordination_weights/coord_0p1_smooth_0/`](./coordination_weights/coord_0p1_smooth_0/) | 0, 1, 2 | 3 |
| [`coordination_weights/coord_0p1_smooth_0p3/`](./coordination_weights/coord_0p1_smooth_0p3/) | 0, 1, 2 | 3 |
| [`coordination_weights/upright_periodic/`](./coordination_weights/upright_periodic/) | 0, 1, 2 | 3 |

## Presentation checkpoints (2)

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`presentation_seed2/baseline/`](./presentation_seed2/baseline/) | 2 | 1 |
| [`presentation_seed2/smooth_0p3/`](./presentation_seed2/smooth_0p3/) | 2 | 1 |

## Original controls (10)

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`original_controls/results/smooth_control/`](./original_controls/results/smooth_control/) | 0, 1, 2, 3, 4 | 5 |
| [`original_controls/results/smooth_pitch/`](./original_controls/results/smooth_pitch/) | 0, 1, 2, 3, 4 | 5 |

## Stability development (20)

All four configurations use action smoothness λ = 0.3. The directory names include the added upright cost, pitch-rate cost, or training observation noise (Gaussian σ).

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`stability/results/smooth_0p3_obs_noise_0p05/`](./stability/results/smooth_0p3_obs_noise_0p05/) | 0, 1, 2, 3, 4 | 5 |
| [`stability/results/smooth_0p3_pitch_rate_0p1_upright_0p5/`](./stability/results/smooth_0p3_pitch_rate_0p1_upright_0p5/) | 0, 1, 2, 3, 4 | 5 |
| [`stability/results/smooth_0p3_upright_0p5/`](./stability/results/smooth_0p3_upright_0p5/) | 0, 1, 2, 3, 4 | 5 |
| [`stability/results/smooth_0p3_upright_0p5_obs_noise_0p05/`](./stability/results/smooth_0p3_upright_0p5_obs_noise_0p05/) | 0, 1, 2, 3, 4 | 5 |

## Stability validation (18)

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`stability/validation/results/noise/`](./stability/validation/results/noise/) | 5, 6, 7 | 3 |
| [`stability/validation/results/pitch_upright/`](./stability/validation/results/pitch_upright/) | 5, 6, 7 | 3 |
| [`stability/validation/results/smooth_control/`](./stability/validation/results/smooth_control/) | 5, 6, 7 | 3 |
| [`stability/validation/results/smooth_pitch/`](./stability/validation/results/smooth_pitch/) | 5, 6, 7 | 3 |
| [`stability/validation/results/upright/`](./stability/validation/results/upright/) | 5, 6, 7 | 3 |
| [`stability/validation/results/upright_noise/`](./stability/validation/results/upright_noise/) | 5, 6, 7 | 3 |

## Replication (20)

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`replication/results/pitch_upright/`](./replication/results/pitch_upright/) | 8, 9, 10, 11, 12 | 5 |
| [`replication/results/smooth_control/`](./replication/results/smooth_control/) | 8, 9, 10, 11, 12 | 5 |
| [`replication/results/smooth_pitch/`](./replication/results/smooth_pitch/) | 8, 9, 10, 11, 12 | 5 |
| [`replication/results/upright/`](./replication/results/upright/) | 8, 9, 10, 11, 12 | 5 |

## Action smoothness sweep (9)

| Path | Action smoothness λ | Training seeds | Checkpoints |
| --- | ---: | --- | ---: |
| [`smoothness_sweep/smooth_0p03/`](./smoothness_sweep/smooth_0p03/) | 0.03 | 0, 1, 2 | 3 |
| [`smoothness_sweep/smooth_0p1/`](./smoothness_sweep/smooth_0p1/) | 0.1 | 0, 1, 2 | 3 |
| [`smoothness_sweep/smooth_0p3/`](./smoothness_sweep/smooth_0p3/) | 0.3 | 0, 1, 2 | 3 |

## File layout

- Coordination rewards and the action smoothness sweep use `seed_<n>/final_model.zip` inside each experiment directory.
- Presentation checkpoints use `models/final_model.zip` inside each experiment directory.
- The other experiments use `seed_<n>/<run>/models/final_model.zip` inside each experiment directory.
