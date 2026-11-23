# Action regularization, forward return, and torso stability in HalfCheetah

## Research question

Can a penalty on consecutive action changes preserve forward performance while reducing control variation and torso motion? We compare unmodified SAC with action smoothness regularization at **λ = 0.3**. The three-seed comparison reveals a trade-off. Under observation noise with σ = 0.05, the regularized policies completed the sampled rollouts without a prolonged inversion, whereas the baseline had seven. Under default conditions, λ = 0.3 reduced return in all three seeds and increased the action changes measured during evaluation. A matched λ = 0.1 ablation illustrates how a policy can earn more return while pitching farther and faster.

A four-arm diagnostic adds 25k steps to the three λ = 0.3 checkpoints in Table 1. A direct pitch-rate cost reduces both pitch measures at matched speeds in all three seeds and retains 99.6% of the continuation control’s mean clean return and speed.

## Controlled experiment

Both methods train Stable-Baselines3 SAC with `MlpPolicy` on Gymnasium `HalfCheetah-v5` for 500,000 environment steps per seed (0, 1, 2), with reset noise 0.1. Training used RTX A6000 GPUs, Gymnasium 1.4.0, MuJoCo 4.0.0, and Stable-Baselines3 2.9.2. The modified training reward subtracts λ times the mean squared difference between successive six-dimensional action vectors. The first action incurs zero smoothness penalty. All final policies are evaluated with the original HalfCheetah reward, which is forward reward minus control cost.

Final evaluations load `final_model.zip` and use the same 30 deterministic episodes per seed (`500000–500029`) in each condition. The default condition uses reset noise 0.1 with clean observations. The course robustness condition increases **reset noise** to 0.2. Additional stress tests add Gaussian **observation noise** with σ = 0.05 or 0.10 to the policy input while keeping reset noise at 0.1. The periodic evaluations use episodes `100000–100029` every 50k steps. We use those checkpoint evaluations for training AUC and the saved final policies for endpoint comparisons. We chose λ = 0.3 as the primary reporting comparison after inspecting the coefficient sweep.

## Three-seed results

**Table 1. Default-condition results and required secondary metrics.** Each final metric is a mean over 30 episodes for that trained policy. Control cost is shown as a positive quantity subtracted from forward reward.

| Method | Seed | Return | Forward reward | Control cost | Speed (m/s) | Action change L2 | Reset 0.2 return | Normalized training AUC | Wall time (h) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | 9,595.7 | 9,990.1 | 394.4 | 9.99 | 2.068 | 9,641.8 | 6,873.3 | 2.61 |
| Baseline | 1 | 7,261.2 | 7,664.2 | 403.1 | 7.66 | 2.428 | 7,233.4 | 5,716.7 | 2.63 |
| Baseline | 2 | 7,034.9 | 7,429.6 | 394.7 | 7.43 | 2.591 | 7,062.4 | 5,773.3 | 3.85 |
| λ = 0.3 | 0 | 7,093.2 | 7,491.8 | 398.6 | 7.49 | 2.491 | 7,106.6 | 5,394.0 | 2.88 |
| λ = 0.3 | 1 | 6,611.8 | 6,993.9 | 382.1 | 6.99 | 2.513 | 6,600.0 | 5,679.3 | 2.89 |
| λ = 0.3 | 2 | 6,634.9 | 7,034.9 | 400.0 | 7.03 | 2.659 | 6,618.6 | 5,367.7 | 2.89 |

Normalized AUC is the trapezoidal integral of mean checkpoint return from 50k to 500k steps divided by that step interval. Wall time is the recorded run duration, including evaluation and recording. Action change is the mean L2 norm between consecutive action vectors.

The default return was **7,964 ± 1,418** for SAC and **6,780 ± 272** for λ = 0.3 (mean ± sample standard deviation across three training seeds). Mean speed fell from **8.36 to 7.17 m/s** and the mean control cost was similar (**397 vs 394**), so the return gap came from reduced forward reward. Mean action change rose from **2.362 to 2.554**, and each seed had a positive paired change. The evaluation mean of the squared action difference used by the training penalty also rose (**1.06 to 1.15**). The mean episode-level 90th percentile of absolute torso pitch rose from **11.0° to 15.6°**, with the largest difference in seed 0. Pitch statistics here use the trajectory after the first five seconds.

**Table 2. Observation-noise stress test.** Every cell reports mean return and the number of episodes with prolonged inversion out of 30. Prolonged inversion means the torso is beyond ±90° of upright for more than 10% of an episode.

| Seed | Baseline σ = 0.05 | λ = 0.3, σ = 0.05 | Baseline σ = 0.10 | λ = 0.3, σ = 0.10 |
|---|---:|---:|---:|---:|
| 0 | 4,599 · 7/30 | 5,138 · 0/30 | 3,684 · 2/30 | 3,431 · 0/30 |
| 1 | 5,566 · 0/30 | 4,863 · 0/30 | 3,767 · 0/30 | 3,692 · 0/30 |
| 2 | 5,101 · 0/30 | 5,331 · 0/30 | 3,667 · 0/30 | 4,173 · 0/30 |
| Across seeds | 5,088 ± 484 · 7/90 | 5,110 ± 235 · 0/90 | 3,706 ± 53 · 2/90 | 3,765 ± 377 · 0/90 |

Mean returns were close under observation noise. The prolonged-inversion difference came from baseline seed 0 at both noise levels. The other two baseline seeds already completed all sampled episodes without prolonged inversion, and the paired return differences changed sign across seeds.

## Success and failure in matched rollouts

**Success under observation noise.** Use training seed **0**, episode **500029**, observation noise **σ = 0.05**. This episode has the median baseline return among its seven prolonged inversions at this noise level. The baseline's first inversion lasting at least one second began at **15.50 s**. Mean forward speed fell from **5.60 m/s** in the preceding five seconds to **0.13 m/s** over the rest of the episode. The baseline spent **69.1%** of the episode inverted and earned **1,560.2**. With the same initial-state seed and noise draws, λ = 0.3 stayed upright and earned **5,152.2**. [Matched replay](../track3_videos/evidence/noise.mp4)

**Failure of the clean-condition smoothness hypothesis.** Use training seed **0**, episode **500010**, with clean observations. Both policies stayed upright. λ = 0.3 reduced return from **9,716.4 to 7,011.1**, increased action change from **2.03 to 2.49**, and increased the 90th percentile of absolute torso pitch from **9.9° to 26.9°**. This case shows what the aggregate return and action-change losses look like in the same episode. The coefficient sweep also produced a more severe failure: at λ = 0.1, seed **2** spent **98.9%** of clean episode **500010** inverted while its action-change L2 was **1.89**, lower than its baseline value of **2.59**.

## Why the higher-return rollout pitches more

Use the [50-second synchronized replay](../track3_videos/baseline_vs_smooth_0p1_seed1_ep500010.mp4) of training seed **1**, clean episode **500010**. The right-hand policy is the **λ = 0.1 ablation**. The left-hand policy is unmodified SAC.

| Metric | Baseline | λ = 0.1 |
|---|---:|---:|
| Forward reward | 7,644.3 | 7,909.6 |
| Control cost (subtracted) | 403.7 | 387.3 |
| Return | 7,240.6 | 7,522.3 |
| Absolute torso pitch, 90th percentile | 10.0° | 17.2° |
| Mean absolute pitch change per second | 64.2°/s | 95.9°/s |

A **265.3-point increase in forward reward** and a **16.4-point reduction in control cost** account for the **281.7-point return gain**. Over the same rollout, the torso pitches farther from horizontal and changes angle faster. HalfCheetah assigns reward to forward progress and charges for action magnitude, so torso pitch can change independently of the score. The plot in the video shows signed pitch on a shared scale. The two pitch statistics exclude the first five seconds and use absolute wrapped pitch or its frame-to-frame change at 20 Hz. The replay extends the visible floor, and the reward components and pitch match the saved evaluation step by step. [HalfCheetah reward definition](https://gymnasium.farama.org/environments/mujoco/half_cheetah/#rewards)

## Four-arm diagnostic from the primary checkpoints

All four arms continue each Table 1 λ = 0.3 checkpoint for 25,000 steps. Arms retain the same 75,000 transitions and start from the same policy and optimizer state. The control retains the action-change reward. The other arms add squared pitch rate capped at 4 rad/s with weight 0.10, an inversion cost of twice the positive part of minus cosine of pitch, or both. The auxiliary terms use true post-action torso state and are also applied to stored replay rewards.

Evaluate all four arms and the frozen λ = 0.3 parent on the original reward with episode seeds 518000–518059, clean observations, reset noise 0.2, and observation noise σ = 0.05. Each cell has 180 episodes. The evaluation excludes the first five seconds and matches only successive upright frames within common 0.5 m/s bins for the gait metrics. Whole-episode return and inversion metrics use all frames.

| Policy | Clean return | Clean speed (m/s) | Reset 0.2 return | σ = 0.05 return | σ = 0.05 prolonged inversions |
|---|---:|---:|---:|---:|---:|
| 500k λ = 0.3 parent | 6,776 | 7.17 | 6,773 | 5,087 | 1/180 |
| 525k continuation control | 7,094 | 7.47 | 7,082 | 5,030 | 1/180 |
| Pitch-rate cost | 7,067 | 7.44 | 7,035 | 5,063 | 0/180 |
| Extra inversion cost | 7,094 | 7.47 | 7,082 | 5,030 | 1/180 |
| Both costs | 7,067 | 7.44 | 7,035 | 5,063 | 0/180 |

At matched speeds of 7.73 m/s, the mean across training seeds changes from 13.43° to 11.88° for pitch P90 and from 79.56 to 72.64°/s for absolute pitch-change rate. Both improve in each seed. Evaluation traces and policy weights coincide for the control versus inversion-only and pitch-rate versus both pairs. The archived replay delivered zero inversion cost in each seed. [Evaluation and model hashes](../track3_torso_stability/results/primary_parent_ablation_525k_summary.json) · [Inversion equivalence](../track3_torso_stability/results/primary_parent_inversion_equivalence.json)

The four-arm demo excerpt uses episode 518000, seed 0, at 13.7–20.7 s. This window minimizes the RMS gap in rolling speed. The control and rate arm average 8.33 and 8.31 m/s. In shared speed bins, pitch P90 is 18.11° and 16.54°, and pitch-change rate is 106.1 and 102.2°/s. Whole-episode matching after 5 s gives pitch P90 of 20.35° and 18.30°. [Video analysis by timestamp](../track3_videos/README.md)

## Why the action-change metric rises

Replaying all 180 clean 500k episodes reproduces the archived reward, velocity, pitch, and action-change traces. The mean penalty statistic rises from 1.059 to 1.152 across seeds. Mean action norm is close (1.988 versus 1.979 after 5 s). Command-direction change accounts for most of the extra squared action difference, and the spectral contribution at 4–7 Hz increases from 4.318 to 5.388 while the 2–4 Hz contribution declines.

Whole-episode command-change L2 increases from 2.362 to 2.554. With clean forward upright frames matched by episode and velocity, it falls from 2.470 to 2.403 and decreases for each seed. The two rollouts occupy different running regimes. Matching speed covers 17–80% of post-5 s differences across seeds, and gait phase remains unpaired. A separate phase-matched test could help identify the motion behind the frequency shift. [Action-change figure and recorded curves](../track3_evidence/data/action_variation/figure.png)

## Scope and conclusion

The fixed penalty did not meet the clean hypothesis. It retained 85.1% of clean return, and noisy prolonged inversion fell from 7/90 to 0/90 in the sampled episodes. The 25k pitch-rate continuation improved the torso measures at the same speed while retaining 99.6% of clean return. This measures continuation behavior from λ = 0.3 across three training seeds. An instructor-approved 500k pitch-rate sweep could estimate the return–stability frontier.

The exploratory upright-parent ablation remains available in the [supplement](Track_3_Experiment_Figures.pdf). The later [phase reward audit](../track3_torso_stability/results/phase_reward_combined_summary.json) includes a noisy case that inverted at 43.85 s after earning 99.0% of its own score and still reached 98.4% of the paired upright score.

## Mechanism follow-up on high-speed SAC

The follow-up keeps the 500k course comparison and the three-seed diagnostic separate. Every new continuation starts from the single high-speed 500k SAC seed 0 and runs 25k CPU environment steps from the same archived policy, optimizer and final 75k replay transitions. All outcomes use original task reward. The fresh analysis verifies 4,624 screening and diagnostic trajectories, 480 reserved trajectories, and 200 selected-policy torque trajectories. [Mechanism figures](Track_3_Mechanism_Diagnostics.pdf) · [Protocol and per-episode results](../track3_torso_stability/results/seed0_mechanism_summary.json)

### Noise failures emerge at the later SAC checkpoint

| Baseline seed 0 checkpoint | Clean speed (m/s) | Noisy speed (m/s) | Prolonged inversions at σ = 0.05 |
|---|---:|---:|---:|
| 250k periodic | 7.60 | 5.36 | 0/30 |
| 300k periodic | 8.36 | 5.81 | 0/30 |
| 500k final | 9.99 | 4.91 | 7/30 |

The same 30 initial states and noise sequences were replayed. The action-difference spectrum also changes between these checkpoints. Clean change energy contributed by 7–10 Hz is 2.00, 1.78 and 1.14, while the 4–7 Hz contributions are 1.11, 1.65 and 1.85. Policy parameters, gait and speed vary together across checkpoints, so this establishes when vulnerability emerged and leaves the causal role of speed open.

### Which observation noise matters

In the 500k policy, full noise exactly reproduces the archived seven prolonged inversions, including the 15.50 s onset in episode 500029. Using the same full noise vectors and selectively keeping coordinates gives the following counts.

| Observed variables | Noise only in this group | Noise omitted from this group |
|---|---:|---:|
| Root height and pitch angle | 11/30 | 0/30 |
| Joint angles | 0/30 | 7/30 |
| Root velocities | 0/30 | 3/30 |
| Joint angular velocities | 0/30 | 6/30 |
| Root height | 10/30 | 8/30 |
| Pitch angle | 6/30 | 9/30 |
| Pitch rate | 0/30 | 4/30 |

Height and angle can each produce prolonged inversions in isolation. Cleaning either one alone leaves failures, and cleaning both removes them in this paired batch. In episode 500029, masking any one of the four coordinate groups during 13.5–15.5 s averts the inversion. The pre-mask trajectories are identical. This case is sensitive to several inputs just before onset, while the 30-episode comparison implicates root-pose measurements broadly.

### What the weight and training-noise tests show

The clean continuation at weight 0.10 improves both pitch metrics at about 11.13 m/s and retains 98.5% of the same-budget control's clean return in the screen. Its prolonged inversions are 14/60 versus 18/60 for the continuation control and 9/60 for the frozen 500k anchor. It reaches 11/60 on the reserved episodes, with 16/60 for the control and 10/60 for the anchor.

Weight 0.50 was selected among the fixed five weights using the fewest noisy inversions after retaining at least 98% of parent clean return and speed, with common-speed pitch P90 as the tiebreaker. The six-arm common-speed pitch P90 values for weights 0, 0.02, 0.05, 0.10, 0.25 and 0.50 are 9.31°, 10.01°, 9.22°, 8.72°, 9.12° and 6.94°. The selected policy has 4/60 prolonged inversions on the screen and 4/60 on the separate 519100–519159 batch. In that second batch it earns 9,810 clean return at 10.15 m/s, versus 9,604 at 10.00 m/s for the frozen anchor and 10,400 at 10.76 m/s for the continuation control. At matched 10.61 m/s, the anchor comparison gives pitch P90 of 9.77° → 7.32° and pitch-change rate of 84.11 → 65.55°/s. Noisy return is 4,847 versus 5,176 for the frozen anchor. Eight paired anchor failures avert prolonged inversion and two new cases meet the threshold. [Independent episode holdout](../track3_torso_stability/results/seed0_mechanism_holdout.json)

In the separate noisy-interaction ablation, the inversion-only penalty activates on 1,111 training steps over two episodes. Its frozen policy has 7/60 prolonged noise-test inversions versus 6/60 for the noisy continuation control and 10/60 for the noisy pitch-rate arm. The pitch-rate and combined branches each train with zero inverted frames and give identical evaluation trajectories. Activating the sparse term changed training exposure and did not produce a clear reduction in the evaluated inversion count for this seed.

### Physical torso perturbation

Apply one 50 ms generalized pitch torque at 10.0 s in clean observations. The zero-torque and pulse trajectories match step for step before the pulse. Recovery starts when a half-second segment stays within 30° and trailing speed reaches at least 80% of its pre-pulse mean. All cells use 40 paired episode seeds. The initial doses through ±160 N·m yielded zero inversions, so the diagnostic added ±320 and ±480 N·m. The scan-selected 0.50 branch was then evaluated at the four stress doses and zero.

| Applied torque | SAC continuation control | Pitch rate 0.10 | Pitch rate 0.50 |
|---|---:|---:|---:|
| +320 N·m | 5/40 inverted, 32/40 recover | 3/40 inverted, 35/40 recover | 2/40 inverted, 37/40 recover |
| +480 N·m | 23/40 inverted, 17/40 recover | 25/40 inverted, 14/40 recover | 22/40 inverted, 17/40 recover |
| −480 N·m | 1/40 inverted, 38/40 recover | 5/40 inverted, 34/40 recover | 1/40 inverted, 39/40 recover |

The 0.50 arm shortens the mean recovery-start time at +320 N·m from 3.04 to 2.04 s when episodes without recovery are assigned 5 s. At +480 N·m, the number recovering is the same as the control. A paired example shows the 0.10 arm avoiding inversion under the +320 N·m pulse, with pre-pulse speed 11.21 and 10.75 m/s. The episode illustrates one response to a physical disturbance. Each condition's rates come from the full 40-episode batch. [Selected policy torque results](../track3_torso_stability/results/seed0_selected_pulse_summary.json) · [Verified paired replay](../track3_videos/Torso_Torque_Replay.mp4)

[Official handbook §3.3](https://docs.google.com/document/d/1geDg1_UfruM2YMDgxDGzHKjq5Pj6q2ys/edit) · [Report and reproduction commands](../track3_reference/README.md) · [Video index](../track3_videos/README.md)
