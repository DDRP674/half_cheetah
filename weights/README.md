# HalfCheetah model weights

This directory contains 91 final Stable-Baselines3 SAC checkpoints. Each file is named `final_model.zip`. Paths below are relative to `weights/`.

Experiment directory names list the additions used during training. `sac_default_reward` uses the original task reward. `smooth`, `upright`, `pitch_rate`, and `coordination` are reward coefficients. `obs_noise` is the training observation noise standard deviation. The letter `p` marks a decimal point.

The checkpoints are stored with Git LFS. After cloning, run `git lfs pull --include="weights/**"` from the repository root to download the model files.

## Course SAC baseline (3)

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`course_baseline/sac_default_reward/`](./course_baseline/sac_default_reward/) | 0, 1, 2 | 3 |

## Coordination rewards (9)

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`coordination_weights/coordination_0p1/`](./coordination_weights/coordination_0p1/) | 0, 1, 2 | 3 |
| [`coordination_weights/smooth_0p3_coordination_0p1/`](./coordination_weights/smooth_0p3_coordination_0p1/) | 0, 1, 2 | 3 |
| [`coordination_weights/upright_0p5_coordination_0p1/`](./coordination_weights/upright_0p5_coordination_0p1/) | 0, 1, 2 | 3 |

## Presentation checkpoints (2)

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`presentation_seed2/sac_default_reward/`](./presentation_seed2/sac_default_reward/) | 2 | 1 |
| [`presentation_seed2/smooth_0p3/`](./presentation_seed2/smooth_0p3/) | 2 | 1 |

## Original controls (10)

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`original_controls/results/smooth_0p3/`](./original_controls/results/smooth_0p3/) | 0, 1, 2, 3, 4 | 5 |
| [`original_controls/results/smooth_0p3_pitch_rate_0p1/`](./original_controls/results/smooth_0p3_pitch_rate_0p1/) | 0, 1, 2, 3, 4 | 5 |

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
| [`stability/validation/results/smooth_0p3_obs_noise_0p05/`](./stability/validation/results/smooth_0p3_obs_noise_0p05/) | 5, 6, 7 | 3 |
| [`stability/validation/results/smooth_0p3_pitch_rate_0p1_upright_0p5/`](./stability/validation/results/smooth_0p3_pitch_rate_0p1_upright_0p5/) | 5, 6, 7 | 3 |
| [`stability/validation/results/smooth_0p3/`](./stability/validation/results/smooth_0p3/) | 5, 6, 7 | 3 |
| [`stability/validation/results/smooth_0p3_pitch_rate_0p1/`](./stability/validation/results/smooth_0p3_pitch_rate_0p1/) | 5, 6, 7 | 3 |
| [`stability/validation/results/smooth_0p3_upright_0p5/`](./stability/validation/results/smooth_0p3_upright_0p5/) | 5, 6, 7 | 3 |
| [`stability/validation/results/smooth_0p3_upright_0p5_obs_noise_0p05/`](./stability/validation/results/smooth_0p3_upright_0p5_obs_noise_0p05/) | 5, 6, 7 | 3 |

## Replication (20)

| Path | Training seeds | Checkpoints |
| --- | --- | ---: |
| [`replication/results/smooth_0p3_pitch_rate_0p1_upright_0p5/`](./replication/results/smooth_0p3_pitch_rate_0p1_upright_0p5/) | 8, 9, 10, 11, 12 | 5 |
| [`replication/results/smooth_0p3/`](./replication/results/smooth_0p3/) | 8, 9, 10, 11, 12 | 5 |
| [`replication/results/smooth_0p3_pitch_rate_0p1/`](./replication/results/smooth_0p3_pitch_rate_0p1/) | 8, 9, 10, 11, 12 | 5 |
| [`replication/results/smooth_0p3_upright_0p5/`](./replication/results/smooth_0p3_upright_0p5/) | 8, 9, 10, 11, 12 | 5 |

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
