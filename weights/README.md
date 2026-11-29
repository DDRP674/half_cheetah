# HalfCheetah SAC checkpoints

The 22 CUDA-trained final checkpoints are grouped below by what was added during training. Reward terms are shown with their coefficients (λ). Observation noise is Gaussian, with standard deviation σ in the original observation units.

The batch column distinguishes runs with the same training configuration. Seed IDs can recur across batches. Training device refers to model training. Evaluation and video recording can use a different backend. [CPU checkpoints and experiment data](https://github.com/DDRP674/half_cheetah/tree/archive/cpu-experiments) are available in the archive.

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

See the [six-way results](../reports/halfcheetah_cuda_stability_results.md#direct-comparison-with-original-sac) and [evaluation manifest](../results/halfcheetah_cuda_20261126/manifest.json) for the CUDA runs. The separate [CPU stability study](https://github.com/DDRP674/half_cheetah/tree/archive/cpu-experiments/track3_torso_stability/stability_20261123) is available in the archive.

The [smoothness sweep](./smoothness_sweep/) uses CUDA seeds 0–2 and tests λ = 0.03, 0.1, and 0.3. The presentation pairs the CUDA baseline and λ = 0.3 at seed 2. See [which checkpoints were used in the presentation](#which-checkpoints-were-used-in-the-presentation).

## SAC with the original task reward

| Batch | Directory | Training seeds | Training device | Files |
| --- | --- | --- | --- | ---: |
| Course baseline | [`course_baseline/sac_default_reward/`](./course_baseline/sac_default_reward/) | 0–1 | CUDA | 2 |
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

## Which checkpoints were used in the presentation?

Both presentation checkpoints use training seed 2 from the same 500,000-step CUDA batch (`half_cheetah_main_rerun_20261117` on TAI).

| Presentation checkpoint | Corresponding training checkpoint |
| --- | --- |
| [SAC with the original task reward](./presentation_seed2/sac_default_reward/) | CUDA baseline, seed 2. The original run is `results/baseline/seed_2/main-rerun-seed-2/` on TAI. [Course baseline seed 2](https://github.com/DDRP674/half_cheetah/tree/archive/cpu-experiments/weights/course_baseline/sac_default_reward/seed_2) is a separate CPU run. |
| [Action smoothness λ = 0.3](./presentation_seed2/smooth_0p3/) | [Smoothness sweep λ = 0.3, seed 2](./smoothness_sweep/smooth_0p3/seed_2/). Both GitHub paths have the same SHA-256. [Original controls seed 2](https://github.com/DDRP674/half_cheetah/tree/archive/cpu-experiments/weights/original_controls/results/smooth_0p3/seed_2) is a separate CPU run. |

## Download the weights

The directory links are relative to `weights/`. Each checkpoint file is named `final_model.zip`. After cloning, run `git lfs pull --include="weights/**"` from the repository root to fetch the model files.
