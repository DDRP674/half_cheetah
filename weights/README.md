# CUDA Model Weights (`halfcheetah_cuda_20261126`)

All **87** checkpoints in this registry are **CUDA-trained 500,000-step SAC (`MlpPolicy`) policies** on `HalfCheetah-v5` (NVIDIA RTX A6000). CPU-trained models are excluded.

Training reward formula shared across all cohorts:

$$r_{\text{train}} = r_{\text{env}} - \lambda_a \cdot \operatorname{mean}\!\left[(a_t - a_{t-1})^2\right] - \lambda_\theta \cdot (1 - \cos \theta_t) - \lambda_\omega \cdot \min(|\omega_t|, 4)^2 + \lambda_C \cdot C_t$$

where $\theta_t$ is torso pitch (`qpos[2]`), $\omega_t$ is torso pitch rate (`qvel[2]`), and $C_t$ is the front/rear leg coordination bonus. All evaluations use the **unmodified environment reward** $r_{\text{env}}$.

## Complete Weight-to-Experiment Mapping (87 Checkpoints)

### 1. `cuda_seeds_5_12/` — Main 7-Arm × 8-Seed CUDA Ablation (56 checkpoints)
Evaluated on 60 deterministic episodes/seed (IDs `656000–656059`, 480 episodes/arm) across `clean`, `reset_02`, `obs_005`, `obs_010`.

| Weight Folder (`cuda_seeds_5_12/<arm>/`) | Report Name | $\lambda_a$ (smooth) | $\lambda_\theta$ (upright) | $\lambda_\omega$ (pitch rate) | $\lambda_C$ (coord) | Seeds (#) | Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `original_sac/seed_{5..12}/` | Unmodified SAC | 0 | 0 | 0 | 0 | 5–12 (8) | Unmodified SAC baseline |
| `smooth_control/seed_{5..12}/` | Smooth control | 0.3 | 0 | 0 | 0 | 5–12 (8) | Primary modification control |
| `upright_only/seed_{5..12}/` | Upright only | 0 | 0.5 | 0 | 0 | 5–12 (8) | Pure upright ablation |
| `upright/seed_{5..12}/` | Smooth + upright | 0.3 | 0.5 | 0 | 0 | 5–12 (8) | Smooth + upright ablation |
| `smooth_pitch/seed_{5..12}/` | Smooth + pitch rate | 0.3 | 0 | 0.1 | 0 | 5–12 (8) | Smooth + pitch-rate ablation |
| `pitch_upright/seed_{5..12}/` | Smooth + pitch rate + upright | 0.3 | 0.5 | 0.1 | 0 | 5–12 (8) | Full torso-shaping ablation |
| `pitch_upright_no_smooth/seed_{5..12}/` | Pitch rate + upright | 0 | 0.5 | 0.1 | 0 | 5–12 (8) | No-smoothing torso ablation |

### 2. `course_seeds_0_2/` — Course Protocol, Smoothness Sweep & Dev Screen (27 checkpoints)
Evaluated on 30 deterministic episodes/seed (IDs `500000–500029`, 90 episodes/arm) across `clean`, `reset_02`, `obs_005`, `obs_010`.

| Weight Folder (`course_seeds_0_2/<arm>/`) | Report Name | $\lambda_a$ (smooth) | $\lambda_\theta$ (upright) | $\lambda_\omega$ (pitch rate) | $\lambda_C$ (coord) | Seeds (#) | Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline/seed_{0..2}/` | Unmodified SAC | 0 | 0 | 0 | 0 | 0–2 (3) | Course baseline reproduction |
| `smooth_0p03/seed_{0..2}/` | Smooth ($\lambda_a=0.03$) | 0.03 | 0 | 0 | 0 | 0–2 (3) | Smoothness coefficient sweep |
| `smooth_0p1/seed_{0..2}/` | Smooth ($\lambda_a=0.1$) | 0.1 | 0 | 0 | 0 | 0–2 (3) | Smoothness coefficient sweep |
| `smooth_0p3/seed_{0..2}/` | Action smoothing (primary) | 0.3 | 0 | 0 | 0 | 0–2 (3) | Selected primary modification |
| `upright_0p5_smooth_0/seed_{0..2}/` | Upright | 0 | 0.5 | 0 | 0 | 0–2 (3) | Dev upright screen |
| `upright_0p5_smooth_0p3/seed_{0..2}/` | Smooth + upright | 0.3 | 0.5 | 0 | 0 | 0–2 (3) | Dev smooth + upright screen |
| `coord_0p1_smooth_0/seed_{0..2}/` | Leg coordination | 0 | 0 | 0 | 0.1 | 0–2 (3) | Dev coord screen (pruned) |
| `coord_0p1_smooth_0p3/seed_{0..2}/` | Smooth + leg coordination | 0.3 | 0 | 0 | 0.1 | 0–2 (3) | Dev coord screen (pruned) |
| `upright_periodic/seed_{0..2}/` | Upright + leg coordination | 0 | 0.5 | 0 | 0.1 | 0–2 (3) | Dev coord screen (pruned) |

### 3. `extension_seeds_3_4/` — 5-Seed Course Extension Checkpoints (4 checkpoints)
Additional CUDA seeds 3–4 extending `baseline` and `smooth_0p3` to 5 course seeds (`0–4`).

| Weight Folder (`extension_seeds_3_4/<arm>/`) | Report Name | $\lambda_a$ (smooth) | $\lambda_\theta$ (upright) | $\lambda_\omega$ (pitch rate) | $\lambda_C$ (coord) | Seeds (#) | Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline/seed_{3,4}/` | Unmodified SAC (ext.) | 0 | 0 | 0 | 0 | 3–4 (2) | 5-seed baseline extension |
| `smooth_0p3/seed_{3,4}/` | Action smoothing (ext.) | 0.3 | 0 | 0 | 0 | 3–4 (2) | 5-seed primary-mod extension |

---

## Hosting, Download & SHA-256 Verification

To keep Git history lightweight, the `final_model.zip` binaries (~3.1 MB each, ~255 MB compressed total) are hosted on GitHub Release [`v1.0-cuda-weights`](https://github.com/DDRP674/half_cheetah/releases/tag/v1.0-cuda-weights) and indexed by SHA-256 in [`manifest.json`](manifest.json).

Requires GitHub CLI (`gh`):

```sh
# Download all 3 cohort bundles, unpack into weights/halfcheetah_cuda_20261126/, and verify all 87 SHA-256 hashes
python3 weights/download_weights.py

# Download a single cohort
python3 weights/download_weights.py --cohort cuda_seeds_5_12

# Verify already-unpacked local weights without downloading
python3 weights/download_weights.py --verify-only
```

---

## Direct Git LFS Subfolders (22 Legacy Course/Presentation Checkpoints)

The 4 existing LFS subdirectories (`course_baseline/`, `presentation_seed2/`, `smoothness_sweep/`, `coordination_weights/`) remain directly tracked in-tree for backward compatibility with existing scripts and slides.
