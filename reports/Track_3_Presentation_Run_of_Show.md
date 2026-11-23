# HalfCheetah presentation run of show

Plan on **12 minutes speaking + 3 minutes Q&A** under Handbook §4. The handbook's project overview also lists **8 minutes speaking + 2 minutes Q&A**. Use the short cut below if that is the in-class schedule.

| Time | Slide and evidence | What to say |
|---|---|---|
| 0:00–1:10 | Question and opening replay | Play the first 11 seconds of the demo. The λ = 0.1 exploratory replay is from seconds 39–50 of the episode. Forward reward adds 265.3 points and reduced effort cost adds 16.4, even as pitch P90 rises from 10.0° to 17.2°. Ask whether the fixed course modification actually changes both performance and gait. |
| 1:10–2:35 | Controlled 500k comparison | Show the three seed learning curves and identify the one official change, the λ = 0.3 action cost. Explain the original evaluation reward, paired resets, and the separate observation-noise stress test. |
| 2:35–4:25 | Main result and noisy success | Show all three seeds. Clean return goes from 7,964 ± 1,418 to 6,780 ± 272, with mean speed from 8.36 to 7.17 m/s. At σ = 0.05, prolonged inversions go from 7/90 to 0/90. All seven baseline cases are from seed 0. Play 43.4–50.4 s of the demo or point to the full paired recording. |
| 4:25–6:20 | Why the action L2 rises | Show the checkpoint and frequency figure. Full-episode Δ action changes 2.362 to 2.554. For speed-matched upright samples it changes 2.470 to 2.403, with the same sign in all three seeds. Extra change energy sits mainly in 4–7 Hz. The analysis compares observed regimes and leaves the exact gait-phase mechanism open. |
| 6:20–8:50 | Same-parent diagnosis | Draw the branch point from the three primary λ = 0.3 checkpoints to the four 25k arms. Play 36.4–43.4 s of the demo. At 7.73 m/s, pitch-rate shaping shifts pitch P90 from 13.43° to 11.88° and pitch change from 79.56 to 72.64°/s. All three seeds improve both measures and clean return retention is 99.6%. |
| 8:50–10:25 | Why it falls and what a physical pulse changes | In high-speed SAC seed 0, dropping noise from height and pitch angle changes prolonged inversions from 7/30 to 0/30 on the paired batch. Play 50.4–58.4 s of the torque replay edition. At +320 N·m, the 0.10 arm has 3/40 short-window inversions versus 5/40 for its control; at +480 N·m it has 25/40 versus 23/40. The selected seed-0 weight 0.50 replica results can go in Q&A. |
| 10:25–12:00 | Conclusion and handoff | λ = 0.3 did not meet the clean-return and smooth-gait hypothesis. The noisy case and the same-speed diagnosis answer different questions. Close with an instructor-approved full-budget pitch-rate sweep as a possible follow-up. |
| 12:00–15:00 | Q&A | Use the checks below. |

## Eight-minute cut

Use 0:00–0:45 for the short opening clip, 0:45–1:30 for protocol, 1:30–3:10 for the 500k result and noise example, 3:10–4:30 for the action audit, 4:30–6:30 for the 25k branch and replay, and 6:30–8:00 for scope and conclusion. Keep two minutes for questions.

## Likely questions

- **Why use λ = 0.3 in the official comparison?** It is the frozen course-menu change selected from the coefficient sweep. The report describes the selection and keeps the same budget, seeds and original evaluation reward.
- **Why can the penalized policy show higher Δ action overall?** The policies occupy different running regimes. The replay confirms the whole-episode shift toward 4–7 Hz and the sign reversal when matching clean upright speeds. Residual gait-phase and state differences still matter.
- **What did pitch rate improve?** Both torso-angle metrics at matched speed for all three continuation seeds. Retained return is relative to the equal-budget continuation control. Long inversions are sparse in these new evaluation batches.
- **How can the same score coexist with a fall?** One archived policy pocketed 99.0% of its eventual score before a late inversion. Score aggregates reward over the complete rollout. A separate inversion metric exposes the late failure.
- **Did faster running itself cause the noisy falls?** The same SAC seed had 0/30 at 250k and 300k and 7/30 at 500k as speed rose. The saved policy and action spectrum also changed. The channel intervention gives direct evidence about the inputs on the frozen 500k policy.
- **Why show two torque magnitudes?** The moderate positive pulse separates the control and pitch-rate arm in some episodes. The stronger positive pulse produces comparable failure counts and reverses the 0.10 arm's ordering. The 0.50 sweep winner retained about 10.15 m/s and had 4/60 prolonged noisy inversions in its reserved batch, versus 10/60 for the 500k parent. This result uses one trained seed.

[Word report](Track_3_HalfCheetah_Final_Report.docx) · [Figure supplement](Track_3_Experiment_Figures.pdf) · [Mechanism figures](Track_3_Mechanism_Diagnostics.pdf) · [Demo and recording index](../track3_videos/README.md)
