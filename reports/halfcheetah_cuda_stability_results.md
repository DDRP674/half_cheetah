# From gait smoothness to stability in HalfCheetah

[English report (PDF)](Track_3_HalfCheetah_CUDA_Stability_Report_Draft.pdf) ·
[Editable report (DOCX)](Track_3_HalfCheetah_CUDA_Stability_Report_Draft.docx) ·
[59-second demo](../track3_videos/Track_3_HalfCheetah_CUDA_Stability_Demo.mp4)

## The baseline replay and the primary modification (action smoothness)

Watching a fast-running cheetah inspired the torso reward. The shoulder–hip line appeared comparatively level as the legs cycled. In a clean unmodified SAC replay (seed 0, episode 500010), the simulated torso pitches from about −12° to +13° while averaging 10.65 m/s. Following the AIAA 4220 Track 3 menu, our **designated primary modification** is **action smoothness regularization** ($\lambda_a = 0.3$); the torso uprightness, pitch-rate damping, and leg-coordination terms below are **controlled ablations** motivated by the clean-inversion failure mode observed under action smoothing.

On paired seeds 0–2, action-change L2 fell from **2.470 to 2.403** on speed-matched upright segments, with a decrease on each seed. Over full episodes it rose from **2.362 to 2.554**. Mean clean original return fell from **7,964 to 6,780** (85.1% retention), falsifying the initial 98% clean-return retention hypothesis for standalone action smoothing. At the course reset-noise setting of 0.20, the means were 7,979 and 6,775. The comparisons match checkpoint steps and episode IDs.

## Upright posture, smoothness sweep, and leg timing (seeds 0–2)

The action cost is the mean squared change across six commands, weighted by $\lambda_a \in \{0.03, 0.1, 0.3\}$ (with $\lambda_a = 0.3$ selected for lowest variance and zero high-noise inversions on seeds 0–2). The upright cost is $0.5 \times (1 - \cos(\text{torso pitch}))$. The leg coordination bonus, weighted by 0.1, rewards shared joint frequency and consistent phase across front and rear legs while gating for forward speed and joint motion. The separate torso-rate cost is $0.1 \times \min(|\text{pitch rate}|, 4)^2$. All evaluations use the original environment reward.

The 500,000-step course cohorts below use CUDA-trained seeds 0–2, with 30 deterministic episodes per seed and condition. Returns are mean ± sample standard deviation over the seed means. Inversion counts are out of 90 episodes per arm and condition.

| Arm (CUDA, seeds 0–2) | Clean return | Clean mean abs. pitch | Clean coordination | Return $\sigma=0.10$ | Inversions $\sigma=0.10$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified SAC | 7,964 ± 1,418 | 5.81° | 0.786 | 3,706 ± 53 | 2 |
| Action smoothing ($\lambda_a=0.03$) | 5,698 ± 3,714 | 67.65° | 0.511 | 2,980 ± 1,353 | 31 |
| Action smoothing ($\lambda_a=0.1$) | 6,361 ± 3,653 | 67.22° | 0.527 | 2,700 ± 1,354 | 31 |
| Action smoothing ($\lambda_a=0.3$, primary) | 6,780 ± 272 | 7.91° | 0.718 | 3,765 ± 377 | 0 |
| Upright | 6,563 ± 533 | 7.81° | 0.688 | 3,873 ± 118 | 1 |
| Leg coordination | 7,910 ± 1,904 | 7.30° | 0.791 | 3,704 ± 139 | 3 |
| Upright + leg coordination | 6,340 ± 205 | 6.79° | 0.684 | 3,957 ± 229 | 0 |
| Smooth + upright | 9,081 ± 1,094 | 5.80° | 0.749 | 3,667 ± 285 | 1 |
| Smooth + leg coordination | 6,922 ± 168 | 6.51° | 0.735 | 3,636 ± 227 | 0 |

Because leg coordination did not consistently improve its own target score or clean return in this 3-seed CUDA screen, we prune it ($\lambda_C = 0$) from the 8-seed CUDA ablation below and focus on the torso terms that directly govern inversion and pitch stability.

## Unified seven-arm CUDA ablation and noise test (seeds 5–12)

All seven arms below use the same eight matched CUDA training seeds (5–12), 500,000 training steps, and 60 deterministic episodes per seed and condition (480 episodes per arm and condition). The leg coordination bonus has weight zero. Inversions denote episodes with more than 10% of steps beyond 90° of absolute wrapped pitch. Pitch P90 summarizes each episode after its first five seconds.

| Arm (CUDA, seeds 5–12, n=8) | Clean return | Clean action $\Delta$ L2 | Clean pitch P90 | Clean inv. | Reset 0.20 | Return $\sigma=0.05$ | Return $\sigma=0.10$ | Pitch P90 $\sigma=0.10$ | Inv. $\sigma=0.10$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmodified SAC | 5,340 ± 1,680 | 2.62 | 40.75° | 60 | 5,328 | 4,429 | 3,404 ± 994 | 54.97° | 73 |
| Smooth control | 5,921 ± 2,738 | 2.16 | 61.93° | 121 | 5,923 | 4,202 | 3,051 ± 1,092 | 77.96° | 147 |
| Upright only | 7,344 ± 1,474 | 2.48 | 15.59° | **0** | 7,344 | 5,186 | **3,804 ± 375** | 28.72° | 10 |
| Smooth + upright | 7,616 ± 1,302 | 2.38 | 16.50° | **0** | 7,603 | **5,293** | 3,731 ± 300 | 27.88° | **6** |
| Smooth + pitch rate | 7,339 ± 2,332 | 2.13 | 36.28° | 60 | 7,338 | 4,641 | 3,026 ± 740 | 48.49° | 61 |
| Smooth + pitch rate + upright | **7,760 ± 1,241** | 2.34 | **9.76°** | **0** | **7,734** | 4,934 | 3,469 ± 347 | **25.13°** | 16 |
| Pitch rate + upright | 6,774 ± 753 | 2.60 | 10.97° | 2 | 6,777 | 5,067 | 3,635 ± 318 | 25.26° | 16 |

Key findings across the full 56-model (7-arm × 8-seed) CUDA matrix:

- **Unmodified SAC also exhibits learned inversions at scale**: across eight seeds, unmodified SAC records 60/480 clean inversions (73/480 at $\sigma=0.10$), mean clean return 5,340, and $\sigma=0.10$ return 3,404 ± 994.
- **Upright shaping works independently of smoothing**: `Upright only` eliminates clean inversions completely (60 → 0), lifts clean return by +2,004 (5,340 → 7,344), cuts clean pitch P90 from 40.75° to 15.59°, and achieves the highest $\sigma=0.10$ return (**3,804 ± 375**, cutting cross-seed SD by 62% and noisy inversions from 73 → 10).
- **Synergy with action smoothing and pitch-rate damping**: adding action smoothing to upright (`Smooth + upright`) further raises clean return to 7,616, achieves the highest $\sigma=0.05$ return (**5,293**), and achieves the fewest $\sigma=0.10$ inversions (**6/480**). Adding pitch-rate damping (`Smooth + pitch rate + upright`) achieves the highest clean return (**7,760**) and tightest torso pitch (**9.76°** clean; **25.13°** at $\sigma=0.10$; and 25.3° → 4.3° in the speed-matched replay at 8.54 vs. 8.55 m/s), at the cost of slightly more high-noise inversions (16 vs. 6).

### Full observation-noise metrics (seeds 5–12, n=8, 480 episodes/arm)

#### Moderate observation noise ($\sigma = 0.05$)

| Arm (CUDA, n=8) | Return | Speed | Fwd / Ctrl | Action $\Delta$ L2 | Pitch P90 | Pitch Rate | Upright-Fwd % | Inversions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmodified SAC | 4,429 ± 1,319 | 4.82 m/s | 4,816 / 387 | 2.56 | 46.94° | 70.7°/s | 84.0% | 65 / 480 |
| Smooth control | 4,202 ± 1,560 | 4.54 m/s | 4,538 / 336 | 2.13 | 70.18° | 67.9°/s | 67.9% | 135 / 480 |
| Upright only | 5,186 ± 435 | 5.56 m/s | 5,556 / 370 | 2.43 | 26.00° | 77.3°/s | 96.3% | 12 / 480 |
| Smooth + upright | **5,293 ± 286** | **5.65 m/s** | 5,652 / 359 | 2.32 | 25.90° | 73.7°/s | 96.4% | 15 / 480 |
| Smooth + pitch rate | 4,641 ± 1,183 | 4.97 m/s | 4,973 / 332 | **2.11** | 43.45° | **55.7°/s** | 73.6% | 64 / 480 |
| Smooth + pitch rate + upright | 4,934 ± 418 | 5.28 m/s | 5,284 / 350 | 2.25 | 25.60° | 59.4°/s | 94.8% | 33 / 480 |
| Pitch rate + upright | 5,067 ± 315 | 5.44 m/s | 5,436 / 369 | 2.52 | **17.78°** | 59.1°/s | **98.0%** | **9 / 480** |

#### High observation noise ($\sigma = 0.10$)

| Arm (CUDA, n=8) | Return | Speed | Fwd / Ctrl | Action $\Delta$ L2 | Pitch P90 | Pitch Rate | Upright-Fwd % | Inversions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmodified SAC | 3,404 ± 994 | 3.77 m/s | 3,772 / 368 | 2.49 | 54.97° | 72.9°/s | 80.2% | 73 / 480 |
| Smooth control | 3,051 ± 1,092 | 3.37 m/s | 3,373 / 321 | 2.11 | 77.96° | 68.3°/s | 65.1% | 147 / 480 |
| Upright only | **3,804 ± 375** | **4.16 m/s** | 4,157 / 354 | 2.40 | 28.72° | 78.7°/s | 95.3% | 10 / 480 |
| Smooth + upright | 3,731 ± 300 | 4.07 m/s | 4,072 / 341 | 2.28 | 27.88° | 73.3°/s | 95.2% | **6 / 480** |
| Smooth + pitch rate | 3,026 ± 740 | 3.34 m/s | 3,341 / 315 | **2.10** | 48.49° | **58.9°/s** | 72.9% | 61 / 480 |
| Smooth + pitch rate + upright | 3,469 ± 347 | 3.80 m/s | 3,803 / 335 | 2.22 | **25.13°** | 62.2°/s | 94.8% | 16 / 480 |
| Pitch rate + upright | 3,635 ± 318 | 3.99 m/s | 3,985 / 351 | 2.43 | 25.26° | 62.3°/s | **95.9%** | 16 / 480 |

## Track 3 return-component and secondary metrics

All Track 3 required secondary metrics — forward reward, control cost, mean $x$-velocity, training AUC (trapezoidal mean over 50k–500k checkpoints), `reset_noise_scale=0.2` return, and mean CUDA training wall-clock time on NVIDIA RTX A6000 — are archived in [`track3_secondary_metrics.json`](../results/halfcheetah_cuda_20261126/track3_secondary_metrics.json).

### Course cohort (seeds 0–2, 30 deterministic episodes/seed)

| Arm | Clean return | Forward reward | Control cost | Mean $x$-vel (m/s) | Reset 0.20 return | Training AUC | Wall-clock (min) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmodified SAC | 7,964 ± 1,418 | 8,361 | 397 | 8.36 | 7,979 | 6,121 | 181.7 |
| Smooth ($\lambda_a=0.03$) | 5,698 ± 3,714 | 6,060 | 362 | 6.06 | 5,681 | 4,320 | 207.4 |
| Smooth ($\lambda_a=0.1$) | 6,361 ± 3,653 | 6,714 | 354 | 6.71 | 6,357 | 4,902 | 175.1 |
| Action smoothing ($\lambda_a=0.3$, primary) | 6,780 ± 272 | 7,174 | 394 | 7.17 | 6,775 | 5,480 | 173.2 |
| Upright | 6,563 ± 533 | 6,956 | 393 | 6.96 | 6,616 | 5,308 | 168.4 |
| Smooth + upright | 9,081 ± 1,094 | 9,454 | 373 | 9.45 | 9,060 | 6,669 | 160.0 |
| Leg coordination | 7,910 ± 1,904 | 8,312 | 401 | 8.31 | 7,867 | 6,088 | 160.1 |
| Smooth + leg coordination | 6,922 ± 168 | 7,304 | 382 | 7.30 | 6,913 | 5,408 | 161.8 |
| Upright + leg coordination | 6,340 ± 205 | 6,743 | 404 | 6.74 | 6,340 | — | — |

### Unified 7-arm CUDA ablation cohort (seeds 5–12, 60 deterministic episodes/seed)

| Arm | Seeds | Clean return | Forward reward | Control cost | Mean $x$-vel (m/s) | Reset 0.20 return | Training AUC | Wall-clock (min) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmodified SAC | 5–12 | 5,340 ± 1,680 | 5,740 | 400 | 5.74 | 5,328 | 4,313 | 406.8* |
| Smooth control | 5–12 | 5,921 ± 2,738 | 6,272 | 352 | 6.27 | 5,923 | 4,807 | 191.9 |
| Upright only | 5–12 | 7,344 ± 1,474 | 7,734 | 390 | 7.73 | 7,344 | 5,920 | 544.6* |
| Smooth + upright | 5–12 | 7,616 ± 1,302 | 8,000 | 384 | 8.00 | 7,603 | 5,931 | 207.4 |
| Smooth + pitch rate | 5–12 | 7,339 ± 2,332 | 7,692 | 353 | 7.69 | 7,338 | 5,581 | 179.1 |
| Smooth + pitch rate + upright | 5–12 | 7,760 ± 1,241 | 8,134 | 375 | 8.13 | 7,734 | 6,066 | 207.7 |
| Pitch rate + upright | 5–12 | 6,774 ± 753 | 7,163 | 389 | 7.16 | 6,777 | 5,497 | 172.1 |

*\*Note: `original_sac` seeds 8–12 and `upright_only` seeds 5–12 were co-located 3–4 runs per GPU on shared A6000s, increasing per-run wall-clock time without changing training steps or evaluation protocol.*

## Evaluation records

- [Episode metrics](../results/halfcheetah_cuda_20261126/episodes.jsonl.gz) contain **16,680** original-reward records across **332** evaluation sets (9 course arms × 3 seeds + 7 core arms × 8 seeds, across 4 conditions).
- [Secondary metrics](../results/halfcheetah_cuda_20261126/track3_secondary_metrics.json) record forward reward, control cost, mean $x$-velocity, training AUC, and CUDA wall-clock time across both cohorts.
- [Manifest](../results/halfcheetah_cuda_20261126/manifest.json) records the four conditions, checkpoint and source hashes, the speed-matched action audit and demo replay receipts.
- [Summary](../results/halfcheetah_cuda_20261126/summary.json) contains per-seed and aggregate metrics for all four conditions.
- [CUDA weights manifest](../weights/manifest.json) indexes all **87** CUDA-trained `final_model.zip` checkpoints hosted on GitHub Release `v1.0-cuda-weights`.

From the repository root, validate and regenerate the summary and figures:

```sh
python3 results/halfcheetah_cuda_20261126/summarize.py | diff - results/halfcheetah_cuda_20261126/summary.json
python3 track3_cuda/plot_figures.py
```
