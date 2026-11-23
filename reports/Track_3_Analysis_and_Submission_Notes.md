# Track 3 analysis and submission notes

These notes accompany the revised report. The 500k comparison remains the primary study; the 525k analysis is a continuation from the three trained λ = 0.3 policies, not an independent from-scratch comparison.

## What the seed-level continuation results show

The values below are calculated from `track3_torso_stability/results/primary_parent_ablation_525k_summary.json`. Pitch P90 and pitch-change rate use the paired, speed-matched clean segments described in the report; returns use all 60 clean episodes per policy. Changes are pitch-rate arm minus its equal-budget control.

| Training seed | Pitch P90 change (degrees) | Pitch-change rate change (degrees/s) | Clean return change (points) |
|---|---:|---:|---:|
| 0 | −3.405 | −6.000 | +44.59 |
| 1 | −0.633 | −9.670 | −202.82 |
| 2 | −0.631 | −5.097 | +79.45 |

The direction of both matched pitch metrics is consistent across the three policies, but seed 0 accounts for most of the mean pitch-P90 change, and seed 1 loses return. The mean retention of 99.6% therefore does not mean every seed retained its return. Sixty episodes provide within-policy evaluation; they do not replace independent training seeds.

## Interpreting the action-change reversal

The archived primary comparison shows whole-episode mean consecutive-action L2 of 2.362 for SAC and 2.554 for the action-penalty policies. On the shared speed-matched upright subset the corresponding values are 2.470 and 2.403, with a decrease in each seed. The additional whole-episode squared difference energy is concentrated in 4–7 Hz. Differences in occupied running regimes are consistent with the reversal; speed matching does not also match gait phase or all state variables, so it does not identify a causal mechanism. A gait-phase-aligned spectrum comparison remains a proposed experiment, not an accomplished result.

At observation noise σ = 0.05, all 7 baseline prolonged-inversion episodes among 90 came from one trained policy; the penalized group had 0/90. This is an observed difference on these policies and episodes, not a population-level estimate based on 90 independent training runs.

## Verification performed on 22 November 2026

- Tested the distributed ZIP's integrity with `unzip -t`.
- Extracted the ZIP into a new directory on TAI and ran the archived baseline training entry point for a 120-step CPU smoke test using the existing project Python environment. This checks the archived entry point and environment interaction; it is not a clean-install test or a reproduction of the 500k result.
- Ran `verify_rollouts.py` against the existing TAI continuation records. It verified hashes, episode IDs, core metrics and original reward for 2,700 stored trajectories. This verifies stored data consistency, not fresh inference or retraining.
- Rendered the revised Word report: main text ends on page 6, references are on page 7, and the contribution appendix is on page 8.

## Before submission

1. Fill the actual names, student IDs, individual contributions, and reviewers in the cover and appendix; verify the AI-use disclosure as a team.
2. Record the actual submitted code revision and the person who performs the final verification. The current source-basis commit is not automatically the final submission revision.
3. The small data ZIP excludes the full checkpoints, replay buffers and step traces. The Track 3 README lists their current TAI locations; provide them or a durable accessible route if exact replay and continuation are required. Confirm access for the intended recipient.
4. A clean-environment install and full rerun have not been completed in this revision. New training seeds, fresh-noise evaluations and gait-phase-matched spectra remain future experiments; the shared GPU server already has active runs and the data disk is 98% full as observed during this review.
5. Recheck the final team's Word/PDF export and the six-page main-text limit after filling the placeholders.
