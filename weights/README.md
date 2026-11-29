# HalfCheetah SAC checkpoints

The 91 final checkpoints are grouped below by what was added during training. Reward terms are shown with their coefficients (λ). Observation noise is Gaussian, with standard deviation σ in the original observation units.

The batch column distinguishes runs with the same training configuration. Seed IDs can recur across batches. Training device records the hardware backend used to train the checkpoint. Evaluation and video recording can use a different backend.

## Main experiment — six configurations

The report's direct comparison uses six configurations trained from scratch on CUDA in HalfCheetah-v5 for **500,000 environment steps per seed**. All six share training seeds **5–7**. The five reward variants were also evaluated on seeds 8–12. Values in the table are training reward coefficients. Evaluation uses the original task reward.

| Configuration | Action smoothness λ | Upright penalty λ | Pitch-rate penalty λ |
| --- | ---: | ---: | ---: |
| Original SAC | 0 | 0 | 0 |
| Action smoothness | 0.3 | 0 | 0 |
| Action smoothness + Upright | 0.3 | 0.5 | 0 |
| Action smoothness + Pitch rate | 0.3 | 0 | 0.1 |
| Action smoothness + Pitch rate + Upright | 0.3 | 0.5 | 0.1 |
| Pitch rate + Upright | 0 | 0.5 | 0.1 |

See the [six-way results](../reports/halfcheetah_cuda_stability_results.md#direct-comparison-with-original-sac) and [evaluation manifest](../results/halfcheetah_cuda_20261126/manifest.json) for the CUDA runs. The CPU [stability study](../track3_torso_stability/stability_20261123/README.md) has its own six configurations and training batches, listed by configuration below.

The [smoothness sweep](./smoothness_sweep/) uses CUDA seeds 0–2 and tests λ = 0.03, 0.1, and 0.3. The presentation pairs the CUDA baseline and λ = 0.3 at seed 2. See [which checkpoints were used in the presentation](#which-checkpoints-were-used-in-the-presentation).

## SAC with the original task reward

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Course baseline | [`course_baseline/sac_default_reward/`](./course_baseline/sac_default_reward/) | 0–2 | CUDA (0–1), CPU (2) | 3 |
| Presentation | [`presentation_seed2/sac_default_reward/`](./presentation_seed2/sac_default_reward/) | 2 | CUDA | 1 |

## Action smoothness λ = 0.03

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Smoothness sweep | [`smoothness_sweep/smooth_0p03/`](./smoothness_sweep/smooth_0p03/) | 0–2 | CUDA | 3 |

## Action smoothness λ = 0.1

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Smoothness sweep | [`smoothness_sweep/smooth_0p1/`](./smoothness_sweep/smooth_0p1/) | 0–2 | CUDA | 3 |

## Action smoothness λ = 0.3

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Presentation | [`presentation_seed2/smooth_0p3/`](./presentation_seed2/smooth_0p3/) | 2 | CUDA | 1 |
| Smoothness sweep | [`smoothness_sweep/smooth_0p3/`](./smoothness_sweep/smooth_0p3/) | 0–2 | CUDA | 3 |
| Original controls | [`original_controls/results/smooth_0p3/`](./original_controls/results/smooth_0p3/) | 0–4 | CPU | 5 |
| Stability validation | [`stability/validation/results/smooth_0p3/`](./stability/validation/results/smooth_0p3/) | 5–7 | CPU | 3 |
| Replication | [`replication/results/smooth_0p3/`](./replication/results/smooth_0p3/) | 8–12 | CPU | 5 |

## Coordination reward λ = 0.1

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Coordination experiment | [`coordination_weights/coordination_0p1/`](./coordination_weights/coordination_0p1/) | 0–2 | CUDA | 3 |

## Action smoothness λ = 0.3 + Coordination reward λ = 0.1

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Coordination experiment | [`coordination_weights/smooth_0p3_coordination_0p1/`](./coordination_weights/smooth_0p3_coordination_0p1/) | 0–2 | CUDA | 3 |

## Upright penalty λ = 0.5 + Coordination reward λ = 0.1

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Coordination experiment | [`coordination_weights/upright_0p5_coordination_0p1/`](./coordination_weights/upright_0p5_coordination_0p1/) | 0–2 | CUDA | 3 |

## Action smoothness λ = 0.3 + Pitch-rate penalty λ = 0.1

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Original controls | [`original_controls/results/smooth_0p3_pitch_rate_0p1/`](./original_controls/results/smooth_0p3_pitch_rate_0p1/) | 0–4 | CPU | 5 |
| Stability validation | [`stability/validation/results/smooth_0p3_pitch_rate_0p1/`](./stability/validation/results/smooth_0p3_pitch_rate_0p1/) | 5–7 | CPU | 3 |
| Replication | [`replication/results/smooth_0p3_pitch_rate_0p1/`](./replication/results/smooth_0p3_pitch_rate_0p1/) | 8–12 | CPU | 5 |

## Action smoothness λ = 0.3 + Upright penalty λ = 0.5

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Stability development | [`stability/results/smooth_0p3_upright_0p5/`](./stability/results/smooth_0p3_upright_0p5/) | 0–4 | CPU | 5 |
| Stability validation | [`stability/validation/results/smooth_0p3_upright_0p5/`](./stability/validation/results/smooth_0p3_upright_0p5/) | 5–7 | CPU | 3 |
| Replication | [`replication/results/smooth_0p3_upright_0p5/`](./replication/results/smooth_0p3_upright_0p5/) | 8–12 | CPU | 5 |

## Action smoothness λ = 0.3 + Pitch-rate penalty λ = 0.1 + Upright penalty λ = 0.5

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Stability development | [`stability/results/smooth_0p3_pitch_rate_0p1_upright_0p5/`](./stability/results/smooth_0p3_pitch_rate_0p1_upright_0p5/) | 0–4 | CPU | 5 |
| Stability validation | [`stability/validation/results/smooth_0p3_pitch_rate_0p1_upright_0p5/`](./stability/validation/results/smooth_0p3_pitch_rate_0p1_upright_0p5/) | 5–7 | CPU | 3 |
| Replication | [`replication/results/smooth_0p3_pitch_rate_0p1_upright_0p5/`](./replication/results/smooth_0p3_pitch_rate_0p1_upright_0p5/) | 8–12 | CPU | 5 |

## Action smoothness λ = 0.3 + Observation noise σ = 0.05

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Stability development | [`stability/results/smooth_0p3_obs_noise_0p05/`](./stability/results/smooth_0p3_obs_noise_0p05/) | 0–4 | CPU | 5 |
| Stability validation | [`stability/validation/results/smooth_0p3_obs_noise_0p05/`](./stability/validation/results/smooth_0p3_obs_noise_0p05/) | 5–7 | CPU | 3 |

## Action smoothness λ = 0.3 + Upright penalty λ = 0.5 + Observation noise σ = 0.05

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Stability development | [`stability/results/smooth_0p3_upright_0p5_obs_noise_0p05/`](./stability/results/smooth_0p3_upright_0p5_obs_noise_0p05/) | 0–4 | CPU | 5 |
| Stability validation | [`stability/validation/results/smooth_0p3_upright_0p5_obs_noise_0p05/`](./stability/validation/results/smooth_0p3_upright_0p5_obs_noise_0p05/) | 5–7 | CPU | 3 |

## Which checkpoints were used in the presentation?

Both presentation checkpoints use training seed 2 from the same 500,000-step CUDA batch (`half_cheetah_main_rerun_20261117` on TAI).

| Presentation checkpoint | Corresponding training checkpoint |
| --- | --- |
| [SAC with the original task reward](./presentation_seed2/sac_default_reward/) | CUDA baseline, seed 2. The original run is `results/baseline/seed_2/main-rerun-seed-2/` on TAI. Course baseline seed 2 is a separate CPU run. |
| [Action smoothness λ = 0.3](./presentation_seed2/smooth_0p3/) | [Smoothness sweep λ = 0.3, seed 2](./smoothness_sweep/smooth_0p3/seed_2/). Both GitHub paths have the same SHA-256. Original controls seed 2 is a separate CPU run. |

## Download the weights

The directory links are relative to `weights/`. Each checkpoint file is named `final_model.zip`. After cloning, run `git lfs pull --include="weights/**"` from the repository root to fetch the model files.
