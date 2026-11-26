# From gait smoothness to stability in HalfCheetah

[English report (PDF)](Track_3_HalfCheetah_CUDA_Stability_Report_Draft.pdf) ·
[Editable report (DOCX)](Track_3_HalfCheetah_CUDA_Stability_Report_Draft.docx) ·
[59-second demo](../track3_videos/Track_3_HalfCheetah_CUDA_Stability_Demo.mp4)

[Presentation replays and GIFs](../track3_videos/presentation/README.md) · [SAC baseline workbook](../results/halfcheetah_cuda_20261126/sac_baseline/HalfCheetah_SAC_Baseline_Metrics.xlsx) · [Baseline evaluation blocks](../results/halfcheetah_cuda_20261126/sac_baseline/evaluation_blocks.json.gz)

The baseline workbook covers 8 checkpoints, 55 evaluation blocks and 2,610 episodes across four evaluation protocols. Some blocks overlap the main episode archive.

## The baseline replay and the action penalty

Watching a fast-running cheetah inspired the torso reward. The shoulder–hip line appeared comparatively level as the legs cycled. In a clean unmodified SAC replay (seed 0, episode 500010), the simulated torso pitches from about −12° to +13° while averaging 10.65 m/s. We tested whether the shoulder–hip line could stay steadier during fast running.

On paired seeds 0–2, action-change L2 fell from **2.470 to 2.403** on speed-matched upright segments, with a decrease on each seed. Over full episodes it rose from **2.362 to 2.554**. Mean clean original return fell from **7,964 to 6,780**. At the course reset-noise setting of 0.20, the means were 7,979 and 6,775. The comparisons match checkpoint steps and episode IDs.

## Upright posture and leg timing

The action cost is the mean squared change across six commands, weighted by 0.3. The upright cost is 0.5 × (1 − cos(torso pitch)). The leg coordination bonus, weighted by 0.1, rewards shared joint frequency and consistent phase across front and rear legs while gating for forward speed and joint motion. The separate torso-rate cost is 0.1 × min(abs(pitch rate), 4)². All evaluations use the original environment reward.

The 500,000-step course cohorts below use seeds 0–2, with 30 deterministic episodes per seed and condition. Returns are mean ± sample standard deviation over the seed means. Inversion counts are out of 90 episodes per arm and condition.

| Arm | Clean return | Clean mean absolute pitch | Clean coordination | Return σ=0.10 | Inversions σ=0.10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified SAC | 7,964 ± 1,418 | 5.81° | 0.786 | 3,706 ± 53 | 2 |
| Action smoothing | 6,780 ± 272 | 7.91° | 0.718 | 3,765 ± 377 | 0 |
| Upright | 6,563 ± 533 | 7.81° | 0.688 | 3,873 ± 118 | 1 |
| Leg coordination | 7,910 ± 1,904 | 7.30° | 0.791 | 3,704 ± 139 | 3 |
| Upright + leg coordination | 6,340 ± 205 | 6.79° | 0.684 | 3,957 ± 229 | 0 |
| Smooth + upright | 9,081 ± 1,094 | 5.80° | 0.749 | 3,667 ± 285 | 1 |
| Smooth + leg coordination | 6,922 ± 168 | 6.51° | 0.735 | 3,636 ± 227 | 0 |

With the upright cost fixed and smoothing at zero, adding leg coordination lowers clean mean absolute pitch from 7.81° to 6.79° and lowers mean clean return by 223. The clean coordination scores are 0.688 and 0.684. At σ=0.10, mean return rises by 84 points and improves on two of three seeds. With action smoothing fixed, adding the bonus lowers clean mean pitch from 7.91° to 6.51°.

## Five-arm CUDA ablation and the noise test

The five core arms use eight matched training seeds (5–12). The leg coordination bonus has weight zero in these arms. Inversions denote episodes with more than 10% of steps beyond 90° of absolute wrapped pitch. Each count below is out of 480 episodes. Pitch P90 summarizes each episode after its first five seconds.

| Arm | Clean return | Clean action Δ L2 | Clean pitch P90 | Clean inversions | Reset 0.20 return | Return σ=0.05 | Return σ=0.10 | Inversions σ=0.10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth control | 5,921 ± 2,738 | 2.16 | 61.93° | 121 | 5,923 | 4,202 | 3,051 ± 1,092 | 147 |
| Smooth + upright | 7,616 ± 1,302 | 2.38 | 16.50° | 0 | 7,603 | 5,293 | 3,731 ± 300 | 6 |
| Smooth + pitch rate | 7,339 ± 2,332 | 2.13 | 36.28° | 60 | 7,338 | 4,641 | 3,026 ± 740 | 61 |
| Smooth + pitch rate + upright | 7,760 ± 1,241 | 2.34 | 9.76° | 0 | 7,734 | 4,934 | 3,469 ± 347 | 16 |
| Pitch rate + upright | 6,774 ± 753 | 2.60 | 10.97° | 2 | 6,777 | 5,067 | 3,635 ± 318 | 16 |

With action smoothing fixed, adding upright shaping changes the clean inversion count from 121 to 0. Adding it with both smoothing and pitch-rate damping fixed changes the clean count from 60 to 0. With the upright cost fixed, pitch-rate damping lowers clean pitch P90 from 16.50° to 9.76° and reduces mean pitch-change rate from 79.0 to 58.3°/s.

In a visually reviewed replay pair at 8.54 and 8.55 m/s, adding pitch-rate damping lowers the displayed-window pitch P90 from 25.3° to 4.3°. The demo matches training seed, reset and episode time across each pair. Window selection uses sustained forward running and torso motion.

We expected a steadier torso to help maintain forward running under noisy observations. The same checkpoints receive matched Gaussian observation noise at evaluation. At σ=0.10, adding upright shaping to action smoothing increases mean speed from **3.37 to 4.07 m/s**, reduces prolonged inversions from **147/480 to 6/480**, and raises mean original return from 3,051 to 3,731. Return rises on five of eight seeds. The mean gain comprises approximately 700 extra forward-reward points and 19 extra control-cost points.

Adding pitch-rate damping to smooth plus upright lowers clean pitch P90 from 16.50° to 9.76°. Its high-noise inversion count is 16, compared with six for smooth plus upright.

## Direct comparison with original SAC

Three additional CUDA runs of unmodified SAC give a common comparison on seeds 5–7 with the same 500,000 training steps and 60 episodes per seed and condition. Inversion counts below are out of 180 per arm and condition.

| Arm | Clean return | Clean pitch P90 | Clean inversions | Return σ=0.10 | Pitch P90 σ=0.10 | Inversions σ=0.10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmodified SAC | 6,332 ± 297 | 24.00° | 0 | 3,895 ± 209 | 38.15° | 4 |
| Smooth control | 5,846 ± 3,083 | 63.95° | 60 | 2,560 ± 1,070 | 87.66° | 76 |
| Smooth + upright | 7,950 ± 1,338 | 12.45° | 0 | 3,684 ± 227 | 23.02° | 1 |
| Smooth + pitch rate | 7,380 ± 1,305 | 26.01° | 0 | 3,191 ± 204 | 38.37° | 1 |
| Smooth + pitch rate + upright | 8,236 ± 1,858 | 9.85° | 0 | 3,501 ± 299 | 23.59° | 3 |
| Pitch rate + upright | 6,841 ± 1,140 | 11.48° | 1 | 3,458 ± 362 | 26.74° | 7 |

Unmodified SAC has the highest mean return at σ=0.10 in this subset. The smooth plus upright policy has a lower pitch P90 and one prolonged inversion, compared with four for SAC.

## Evaluation records

- [Episode metrics](../results/halfcheetah_cuda_20261126/episodes.jsonl.gz) contain 12,840 original-reward records across 256 evaluation sets. These cover the core ablation, the three original SAC controls, and seven course-protocol arms including the new upright-plus-coordination evaluations.
- [Manifest](../results/halfcheetah_cuda_20261126/manifest.json) records the four conditions, checkpoint and source hashes, the speed-matched action audit and demo replay receipts.
- [Summary](../results/halfcheetah_cuda_20261126/summary.json) contains per-seed and aggregate metrics for all four conditions.

From the repository root, validate and regenerate the summary with Python's standard library.

```sh
python3 results/halfcheetah_cuda_20261126/summarize.py | diff - results/halfcheetah_cuda_20261126/summary.json
```
