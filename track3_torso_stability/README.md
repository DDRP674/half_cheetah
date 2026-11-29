# HalfCheetah torso-motion fine-tuning

The [historical experiment data](https://github.com/DDRP674/half_cheetah/tree/archive/cpu-experiments/track3_torso_stability) are archived.

The course report uses the [four-arm diagnostic from the primary 500k λ = 0.3 checkpoints](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/primary_parent_ablation_525k_summary.json). Its data and launcher are documented in the [Track 3 reproduction guide](../track3_reference/README.md). The experiments described below start from the earlier upright + λ = 0.3 checkpoint unless the section identifies a different parent.

Starting from each existing 500k checkpoint trained with the upright reward term (0.5) and the action-change penalty (0.3), fine-tune two branches for 25k additional environment steps. The control branch continues the parent reward. The other branch adds a direct cost on torso motion.

The added per-step cost is `0.10 * min(abs(pitch_rate), 4)^2 + 2.0 * max(-cos(pitch), 0)`. Pitch is in radians and rate in radians per second, measured after executing the action. The rate cap bounds the effect of individual impacts. The inversion term grows only after the torso crosses 90° from horizontal. The parent forward reward and control cost contribute throughout every episode. [Locomotion reward reference](https://leggedrobotics.github.io/rl-blindloco/assets/paper/2020_science_robotics_lee_locomotion.pdf)

Both branches reuse the same policy and optimizer state, the last 75k parent transitions, and the same training seed and SAC settings with learning rate `1e-4`. For the new reward, the stored transitions receive the same added cost as incoming transitions. The cost is computable from the stored next observation, and the source replay files remain read-only.

## Evaluation

Evaluate the final 525k policies, their 500k parents, and the 500k fixed action penalty policies using the original environment reward. Use deterministic actions and episode seeds 503000–503029 for every training seed and condition. Conditions are default resets, reset noise 0.2, and observation noise σ=0.05 with the default reset noise. This is a follow-up fine-tuning experiment with an equal-budget continuation control.

Check return, forward velocity, prolonged inversion, and pitch over the portion of each rollout after 5 seconds. A prolonged inversion means absolute wrapped pitch exceeds 90° for more than 10% of an episode. The same-speed comparison uses two consecutive frames with absolute pitch no greater than 45° and speed at least 1 m/s. Sample weights balance 0.5 m/s bins between policies within the same episode.

## Run on TAI

Copy these files and the `baseline/` source from the Track 3 rerun to an isolated study directory. Use the same TAI runtime as that rerun with SB3 2.9.2, Gymnasium 1.4.0, and MuJoCo 4.0.0.

```bash
bash run.sh "$REFERENCE_DIR" "$OUTPUT_DIR" "$TRAINING_PYTHON" 0 1 2
```

Pass absolute paths to the rerun root, a fresh output directory, and the virtual environment's Python. The script assigns GPU IDs to training seeds 0–2, runs both branches, and evaluates all four policy sets. Per-episode data and trajectories go in `evaluation/`. The summary includes checkpoint hashes and seed-level comparisons.

## Ablate the two added terms

Set `TORSO_ABLATION_BASE` to the original fine-tuning output directory, then use the same command with a fresh output directory. The script reuses the original-reward and combined-penalty policies and their evaluation records. It trains the rate-only and extra-inversion-only branches from the same 500k parent weights and replay data, with the same 25k budget and interaction seeds. The parent upright term and action-change penalty apply to all four groups.

The ablation summary includes pairwise speed-matched contrasts and a four-group comparison. The latter gives all four groups equal weight in speed bins they share within each episode.

## Confirm the results on fresh episodes

Use `confirm.py` to reevaluate the frozen 500k parents and the 525k control and pitch-rate-only policies. It verifies the checkpoint hashes against the pilot and ablation evaluation summaries. Each policy runs 60 deterministic episodes per training seed and condition (`504000–504059`), at default resets and with observation noise σ = 0.05. The two policies in each comparison share initial states, noise draws and the within-episode speed matching rule from the pilot. This checks repeatability across episode draws for the same three trained seeds.

```bash
export PYTHONPATH="$REFERENCE_DIR"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 0 1 2; do
    "$TRAINING_PYTHON" confirm.py "$REFERENCE_DIR" "$ABLATION_OUTPUT" \
        "$PILOT_OUTPUT/summary.json" "$FRESH_OUTPUT" --seed "$seed"
done
"$TRAINING_PYTHON" confirm.py "$REFERENCE_DIR" "$ABLATION_OUTPUT" \
    "$PILOT_OUTPUT/summary.json" "$FRESH_OUTPUT"
```

The confirmation checks whether the pitch-rate policy retains at least 98% of the control's mean clean return and speed, improves both clean matched-speed pitch metrics in every seed, and incurs fewer prolonged inversions under observation noise. The summary also reports episode-paired inversion counts against the frozen parent.

## Evaluate the continuation curve

`continuation_curve.py` replays the 500k parents, both branches' periodic saves from 505k through 525k, and their final 525k saves. The final save includes one more optimizer update than the periodic 525k save. The script freezes the checkpoint hashes, source hashes, runtime versions and evaluation protocol in `protocol.json`. It uses the original environment reward and pairs 30 episodes per seed and condition (`505000–505029`) at default resets, with and without observation noise σ = 0.05.

```bash
export PYTHONPATH="$REFERENCE_DIR"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$TRAINING_PYTHON" continuation_curve.py prepare "$REFERENCE_DIR" "$ABLATION_OUTPUT" \
    "$PILOT_OUTPUT/summary.json" "$FRESH_OUTPUT/confirmation_summary.json" "$CURVE_OUTPUT"
for seed in 0 1 2; do
    for branch in control pitch_rate_only; do
        "$TRAINING_PYTHON" continuation_curve.py evaluate "$CURVE_OUTPUT" "$seed" "$branch"
    done
done
"$TRAINING_PYTHON" continuation_curve.py summarize "$CURVE_OUTPUT"
```

Each `evaluate` command owns one seed and branch and can run in parallel with the others. The `control` command also evaluates that seed's parent. Per-episode measurements and compressed traces go in `evaluation/`. The trace columns are forward velocity, position, torso pitch in radians, and L2 action change. The first frame's action change is NaN because it has no previous action. The summary includes file hashes, per-seed speed-matched comparisons, and paired inversion counts against the parent and the equal-budget control.

The earliest saved point qualifies for a holdout if it retains at least 98% of the control's clean mean return and speed, lowers both speed-matched pitch metrics in all three seeds, and has at most the parent's total prolonged inversions and fewer than the control. Use `prepare-holdout "$CURVE_OUTPUT" "$HOLDOUT_OUTPUT"` to freeze the selected point, its same-step control and the parent on 60 fresh episodes per seed and condition (`505100–505159`). Run the same `evaluate` and `summarize` commands with the holdout directory to check whether the gains repeat across episode draws.

## Train with actor observation augmentation

The three CPU branches continue each 500k parent for 5k steps using the parent reward, the parent reward with the pitch-rate cost, and the same pitch-rate cost with actor observation augmentation, respectively. The augmented branch adds Gaussian noise with σ = 0.05 to each coordinate of a randomly selected half of the state vectors passed to the actor during SAC updates. This includes the actor used to sample next actions for critic targets. Critics receive the true observations, and environment interaction, reward and replay storage use the existing clean path. Evaluation uses the saved standard SAC policy. State augmentation during RL updates has precedent in RAD. [Laskin et al., NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/e615c82aba461681ade82da2da38004a-Abstract.html)

```bash
export PYTHONPATH="$REFERENCE_DIR"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$TRAINING_PYTHON" actor_noise_study.py prepare "$REFERENCE_DIR" \
    "$HOLDOUT_OUTPUT/continuation_curve_summary.json" "$ACTOR_NOISE_OUTPUT"
for seed in 0 1 2; do
    for branch in control pitch_rate_only pitch_rate_actor_noise; do
        "$TRAINING_PYTHON" actor_noise_study.py train "$ACTOR_NOISE_OUTPUT" "$seed" "$branch"
        "$TRAINING_PYTHON" actor_noise_study.py evaluate "$ACTOR_NOISE_OUTPUT" "$seed" "$branch"
    done
done
"$TRAINING_PYTHON" actor_noise_study.py summarize "$ACTOR_NOISE_OUTPUT"
```

The study freezes the models, source code hashes and evaluation ranges before training. The same 40 episodes (`506000–506039`) are used for each seed and condition. Observation noise σ = 0.05 is the primary noise condition, and σ = 0.10 is a stress test. The augmented checkpoint advances if it retains at least 98% of the pitch-rate-only branch's clean return and speed, improves both clean speed-matched pitch metrics over the original-reward control in each seed, and incurs fewer prolonged inversions than the rate-only branch and at most as many as the parent at σ = 0.05. If it advances, add `--phase holdout` to the evaluation and summary commands to use the sealed 60-episode range `506100–506159`.

## Inspect inversion onset and recovery

`inversion_audit.py SUMMARY_JSON GROUP [GROUP ...] --condition obs_005` reads the paired trajectory files alongside the summary. It lists every case with more than 10% inverted frames in any named group, including the start, duration and speed of each continuous inversion of at least 0.5 seconds. It also identifies recovery to at least 1 second within 45° of level.

`diagnose_observation_noise.py SUMMARY_JSON AUDIT_JSON TRAINING_SEED` replays the original inversion cases, preserving the random noise draw sequence while masking time windows or the vertical root position channel. It checks that full noise reproduces the original trajectory's score and inversion rate. These comparisons describe selected failure cases.

## Evaluate the root-height observer

The observer starts each episode with the measured root height. On later steps it predicts height by integrating the previous and current vertical velocities over one control interval, then blends that prediction with the measured height using a fixed gain of 0.35. It reads only the policy's observations, replaces only the height coordinate, and uses the frozen 505k pitch-rate policy.

```bash
export PYTHONPATH="$REFERENCE_DIR"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$TRAINING_PYTHON" height_observer_study.py prepare \
    "$HOLDOUT_OUTPUT/continuation_curve_summary.json" "$NOISE_DIAGNOSTICS_JSON" "$OBSERVER_OUTPUT"
for seed in 0 1 2; do
    for group in parent_500k control_505k pitch_rate_505k pitch_rate_505k_height_observer; do
        "$TRAINING_PYTHON" height_observer_study.py evaluate "$OBSERVER_OUTPUT" "$seed" "$group"
    done
done
"$TRAINING_PYTHON" height_observer_study.py summarize "$OBSERVER_OUTPUT"
```

Each evaluation cell uses 60 episodes (`507000–507059`). The observer advances if it retains clean return and speed within 2% of the unfiltered model, preserves both pitch improvements over the same-budget continuation control in every seed, matches or improves the parent's and unfiltered model's inversion counts at σ = 0.05, and improves the unfiltered inversion count at σ = 0.10. The independent `--phase holdout` uses `507100–507159`.

### Gate the height observer

Run `height_observer_study.py calibrate-gated "$HOLDOUT_OUTPUT/continuation_curve_summary.json" "$CALIBRATION_JSON"` first. This sets a common threshold from the largest per-seed 99.9th percentile of absolute kinematic residuals on 8 separate clean episodes per seed (`61200–61207`). Pass `--calibration "$CALIBRATION_JSON"` to `prepare` with a fresh study directory. The gate activates when 3 of the last 5 residuals exceed the threshold and switches off after 10 consecutive frames within it. The new screening range is `508000–508059`, with `508100–508159` held out. The gate permits an inversion count equal to the unfiltered policy's at σ = 0.10.

## Train height consistency from frozen actor targets

This study initializes the student with each 505k pitch-rate actor and uses its unchanged copy as a teacher. The target is the teacher's deterministic action for a clean replay observation. The student matches that target with the original input and with independent σ = 0.05 Gaussian noise on the height coordinate. The objective weights the two losses at 0.75 and 0.25. Each seed uses 1,200 Adam updates on the recent 75k parent transitions, reserving the most recent 5k for a held-out action error check. Critics and environment step counts stay at the frozen teacher's values.

```bash
"$TRAINING_PYTHON" height_consistency_study.py prepare \
    "$GATED_OUTPUT/screen/height_observer_summary.json" "$ACTOR_NOISE_OUTPUT/protocol.json" "$CONSISTENCY_OUTPUT"
for seed in 0 1 2; do
    "$TRAINING_PYTHON" height_consistency_study.py train "$CONSISTENCY_OUTPUT" "$seed"
done
"$TRAINING_PYTHON" height_consistency_study.py seal "$CONSISTENCY_OUTPUT"
for seed in 0 1 2; do
    for group in parent_500k control_505k pitch_rate_505k pitch_rate_505k_height_consistency; do
        "$TRAINING_PYTHON" height_consistency_study.py evaluate "$CONSISTENCY_OUTPUT" "$seed" "$group"
    done
done
"$TRAINING_PYTHON" height_consistency_study.py summarize "$CONSISTENCY_OUTPUT"
```

The masked training noise targets height sensitivity. Evaluation uses full-coordinate noise alongside the clean condition on `509000–509059`, with `509100–509159` held out. Sealing verifies each student against its teacher, replay source and distillation receipt.

## Route between the frozen 505k and 500k policies

The routed policy starts each episode with the 505k pitch-rate policy. If the calibrated kinematic gate detects persistent measurement noise, it switches to that seed's 500k parent for the rest of the episode. Both policies receive the current observation. The route uses measured height and vertical velocity without access to the evaluation condition or simulator state.

```bash
"$TRAINING_PYTHON" noise_routing_study.py prepare \
    "$GATED_OUTPUT/screen/height_observer_summary.json" "$ROUTING_OUTPUT"
for seed in 0 1 2; do
    for group in parent_500k control_505k pitch_rate_505k pitch_rate_505k_noise_routed; do
        "$TRAINING_PYTHON" noise_routing_study.py evaluate "$ROUTING_OUTPUT" "$seed" "$group"
    done
done
"$TRAINING_PYTHON" noise_routing_study.py summarize "$ROUTING_OUTPUT"
```

The screening range is `510000–510059`, with `510100–510159` held out. The protocol records both checkpoint roles, their hashes, and the calibrated threshold. The episode record uses the primary checkpoint hash.

## Diagnose height noise and recovery separately

`height_noise_oracle.py SUMMARY_JSON OUTPUT --seed SEED` retains the original noise draws on every observation coordinate except height. Run it for seeds 0–2, then omit `--seed` for the summary. This is a simulator diagnostic with a clean height measurement. It quantifies the return and inversion changes when that measurement is available.

`recovery_probe.py SUMMARY_JSON AUDIT_JSON ABLATION_OUTPUT TRAINING_SEED` replays the known inversions and tries the frozen parent and inversion-only policies once the observed body has spent 10 consecutive frames upside down. The diagnostic checks exact trace equality up to the switch.

`recovery_study.py capture SUMMARY_JSON AUDIT_JSON STATES_JSON` reproduces the matching episodes and saves physical states from sustained inversions. Create separate captures from disjoint source episodes for training and screening. The recovery task starts from these states under σ = 0.05 and ends after at most 5 seconds. Success requires 0.5 seconds of forward motion above 1 m/s with pitch within ±45°. The recovery reward includes pitch alignment, progress toward upright, forward motion and a success bonus.

```bash
"$TRAINING_PYTHON" recovery_study.py prepare "$TRAIN_STATES_JSON" "$HELD_STATES_JSON" "$RECOVERY_OUTPUT"
for seed in 0 1 2; do
    "$TRAINING_PYTHON" recovery_study.py train "$RECOVERY_OUTPUT" "$seed"
    "$TRAINING_PYTHON" recovery_study.py evaluate "$RECOVERY_OUTPUT" "$seed"
done
"$TRAINING_PYTHON" recovery_study.py summarize "$RECOVERY_OUTPUT"
```

The CPU pilot trains one SAC recovery actor per seed for 10k steps. Its screen compares recovery on the held physical states and paired noise draws against the frozen parent and pitch-rate policies. The pilot advances when success is at least 70% overall and exceeds both frozen policies in each seed.

`recovery_action_search.py STATES_JSON OUTPUT --case CASE` searches a bounded set of action sequences from the first recorded state per source case. It uses the physical state for simulation and replays any successful sequence through the recovery environment. Omit `--case` after running all case indices to summarize the diagnostic. Successful action sequences are a feasibility check for the selected states.

Pass `--noise-trial 0`, `1`, or `2` with a separate output directory to plan from one noisy observation. `recovery_replanning.py STATES_JSON OUTPUT --case CASE` instead checks the warm-started plan every 10 steps and can replan up to three times after the initial plan. The paired benchmark includes both frozen policies on the same states and noise seeds. Finish the benchmark with `--open-loop OPEN_LOOP_SUMMARY_JSON` to compare the results, including planning time.

`recovery_imitation.py demonstrate "$TRAIN_STATES_JSON" "$DEMOS_OUTPUT" WORKER` runs the same search across the training-state snapshots. Run workers 0–5 to generate disjoint batches. Then use `prepare "$RECOVERY_OUTPUT" "$DEMOS_OUTPUT" "$IMITATION_OUTPUT"`, followed by the three `train` and `evaluate` jobs and `summarize`, with `recovery_imitation.py`. The student starts from the 10k recovery actor and fits the actions of verified successful replays, with Gaussian noise on half the training inputs. Its evaluation uses the same held states as the recovery pilot.

`prepare` requires at least 24 successful expert trajectories from at least six source episodes. Pass additional disjoint development batches with `--additional STATES_JSON DEMONSTRATIONS_DIR` in order of episode seed range. The held states follow all training sources.

### Test recovery assistance in full episodes

`recovery_assist_study.py prepare PREVIOUS_SUMMARY REPLANNING_SUMMARY OUTPUT` freezes the 505k pitch-rate controller and its controls. The assisted policy starts planning after 10 consecutive observed inverted frames and returns to the 505k actor after 10 consecutive upright-forward observations or 100 recovery steps. It attempts recovery once per episode. Planning uses reconstructed observations and a separate MuJoCo data instance.

Run `evaluate OUTPUT SEED GROUP` across seeds 0–2 and the groups `parent_500k`, `control_505k`, `pitch_rate_505k`, and `pitch_rate_505k_recovery_assist`, then `summarize OUTPUT`. The screening range is `511000–511059`. The candidate advances when it preserves at least 98% of clean and σ = 0.05 return and speed, preserves both clean matched-speed pitch improvements in each seed, lowers σ = 0.05 prolonged inversion counts to at most the parent's, and matches or improves the unassisted inversion count at σ = 0.10. The independent `--phase holdout` uses `511100–511159`.

`prepare --defer-self-recovery` waits one second if any of three replica forecasts shows the primary actor recovering. Its episode ranges are `512000–512059` and `512100–512159`. `prepare --sustain-upright` sets a one-second upright-forward criterion in both planning and handoff. Its episode ranges are `513000–513079` and `513100–513179`. The summary also measures total inverted time per episode.

`recovery_assist_cross_eval.py SOURCE_SCREEN OUTPUT --seed SEED` evaluates the other intervention timing on an archived screen. Omit `--seed` to verify original files and summarize the paired comparison. `recovery_handoff_audit.py` reproduces affected episodes to locate handoff timing, action changes and subsequent inversions. `recovery_stability_probe.py` tests the longer recovery objective on those cases before the fresh screen.

The action search batches trajectories through the native MuJoCo rollout. A first half-horizon check skips the rest of the initial batch when it already contains an earlier successful recovery. Pass `--threads 4` to `recovery_replanning.py` to use four CPU simulation threads. [MuJoCo Python rollout documentation](https://mujoco.readthedocs.io/en/stable/python.html#rollout)

`paired_episode_effects.py SUMMARY_JSON REFERENCE_GROUP CANDIDATE_GROUP --condition obs_005` estimates differences by resampling matched episode IDs jointly across the three trained seeds. It also lists discordant inversion cases. The interval reflects episode sampling variability conditional on the frozen policies.

Use `verify_rollouts.py SUMMARY_JSON --evaluation RAW_EVALUATION_DIR` to verify the raw trace and episode hashes and recompute forward speed, inversion counts and the original reward from the underlying records. Summarization and unfinished runs require the sources and runtime frozen when each protocol was created.

New replay records include the base environment condition and trace digest. Evaluation writes the complete trace before publishing its episode record. If a retry finds a trace with a mismatched digest, it recomputes that cell. Existing records can still be read and reused.

## Train with alternating noisy interaction

`noise_exposure_study.py` continues each 500k parent for 12k steps on CPU. The four factorial cells add the inversion cost and alternating noisy interaction to the pitch-rate reward independently. An additional parent-reward continuation provides an equal-budget clean comparison for matched-speed pitch. The noisy branches alternate six clean episodes with six σ = 0.05 episodes, starting clean. The observation wrapper sits outside the reward wrapper so both posture costs use the physical state. Training receipts and Monitor logs record and verify the observation schedule.

```bash
"$TRAINING_PYTHON" noise_exposure_study.py prepare "$REFERENCE_DIR" \
    "$HOLDOUT_OUTPUT/continuation_curve_summary.json" "$EXPOSURE_OUTPUT"
for seed in 0 1 2; do
    for group in control pitch_rate_only torso_cost rate_alternating_noise both_alternating_noise; do
        "$TRAINING_PYTHON" noise_exposure_study.py train "$EXPOSURE_OUTPUT" "$seed" "$group"
        "$TRAINING_PYTHON" noise_exposure_study.py evaluate "$EXPOSURE_OUTPUT" "$seed" "$group"
    done
done
"$TRAINING_PYTHON" noise_exposure_study.py summarize "$EXPOSURE_OUTPUT"
```

The paired screen uses episode seeds `515000–515039` with clean observations and σ = 0.05 and 0.10. A qualifying combined branch advances to `515100–515159` with `--phase holdout`. The summary includes the paired contrasts that isolate each training treatment.

### Confirm the simpler alternating-noise policy

`noise_exposure_confirmation.py` verifies that the two noisy branches have identical policy parameters and screening trajectories for all three seeds before selecting the branch with the pitch-rate cost alone. It freezes the four checkpoints per seed and evaluates them on the reserved `515100–515159` episodes. The three comparisons use the 500k parent, the equal-budget parent-reward continuation, and the clean pitch-rate continuation.

```bash
"$TRAINING_PYTHON" noise_exposure_confirmation.py prepare "$EXPOSURE_OUTPUT" "$EXPOSURE_CONFIRMATION"
for seed in 0 1 2; do
    for group in parent control pitch_rate_only rate_alternating_noise; do
        "$TRAINING_PYTHON" noise_exposure_confirmation.py evaluate "$EXPOSURE_CONFIRMATION" "$seed" "$group"
    done
done
"$TRAINING_PYTHON" noise_exposure_confirmation.py summarize "$EXPOSURE_CONFIRMATION"
"$TRAINING_PYTHON" verify_rollouts.py "$EXPOSURE_CONFIRMATION/noise_exposure_confirmation.json"
```

The confirmation checks at least 98% clean return and speed retention relative to the clean pitch-rate branch, both matched-speed pitch metrics relative to the parent-reward continuation, and prolonged inversion counts relative to the clean pitch-rate branch and parent.

### Cycle the training noise strength

`noise_cycle_study.py` holds the three 500k parents, 12k continuation budget, pitch-rate cost, and clean/noisy episode pattern fixed. The six noisy episodes cycle through σ = 0.05, 0.075, and 0.10 twice. The Monitor file records the actual strength for all 12 episodes. The cycle changes both the average noise strength and the range of strengths.

```bash
"$TRAINING_PYTHON" noise_cycle_study.py prepare "$EXPOSURE_OUTPUT" "$EXPOSURE_CONFIRMATION/noise_exposure_confirmation.json" "$NOISE_CYCLE_OUTPUT"
for seed in 0 1 2; do
    "$TRAINING_PYTHON" noise_cycle_study.py train "$NOISE_CYCLE_OUTPUT" "$seed"
    for group in parent control pitch_rate_only rate_alternating_noise rate_cycled_noise; do
        "$TRAINING_PYTHON" noise_cycle_study.py evaluate "$NOISE_CYCLE_OUTPUT" "$seed" "$group"
    done
done
"$TRAINING_PYTHON" noise_cycle_study.py summarize "$NOISE_CYCLE_OUTPUT"
"$TRAINING_PYTHON" verify_rollouts.py "$NOISE_CYCLE_OUTPUT/screen/noise_cycle_summary.json"
```

Screening uses episode seeds `516000–516059`. The protocol checks return and speed retention in clean and noisy rollouts, both clean matched-speed pitch metrics in each seed, and prolonged inversion counts relative to the fixed-noise policy and the 500k parent. A qualifying cycle advances to the reserved `516100–516159` episodes with `--phase holdout`.

### Audit reward across an inversion

`phase_reward_audit.py SUMMARY_JSON AUDIT_OUTPUT --seed SEED` scans the archived evaluation cells and replays every episode with more than 10% inverted steps. It checks checkpoint and trace hashes, reproduces the archived trajectories exactly, and partitions the original return into reward before the first sustained inversion, inverted reward after onset, and non-inverted reward before and after recovery. An inverted bout is sustained after 0.5 seconds. Recovery requires a full second within 45° of level.

The audit uses the same episode and training seed for a comparator that never inverted, selecting the first eligible policy in a fixed order. It applies the failed policy's time masks to both trajectories so the reward components cover identical times. Run seeds 0–2, then omit `--seed` to combine the shards into `phase_reward_summary.json`.

`phase_reward_audit.py FIRST_BATCH_SUMMARY COMBINED_JSON --combine SECOND_BATCH_SUMMARY` groups cases by the first quarter, middle half, and last quarter of the episode. It verifies that the phase totals reproduce both the failed and matched episode returns.

### Penalize large pitch excursions before inversion

`pitch_precursor_audit.py COMBINED_JSON PRECURSOR_JSON` checks the archived pitch traces during the second before the first sustained inversion and the corresponding window of each paired upright rollout. Among 100 archived failures, all exceeded 30° during that window and the median first crossing was 0.45 seconds before inversion. The paired upright rollouts exceeded 30° in 18 windows.

`pitch_margin_study.py` resumes the three 500k parents for 12k steps with the existing pitch-rate cost and alternating clean and σ = 0.05 episodes. The added cost grows linearly from zero at 30° of absolute wrapped pitch to two reward units at 90° and stays capped there. It uses true post-action pitch and applies to both retained parent replay and new interaction. The summary records how often the term was active.

```bash
export PYTHONPATH="$REFERENCE_DIR"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$TRAINING_PYTHON" pitch_margin_study.py prepare "$EXPOSURE_OUTPUT" \
    "$EXPOSURE_CONFIRMATION/noise_exposure_confirmation.json" "$PRECURSOR_JSON" "$PITCH_MARGIN_OUTPUT"
for seed in 0 1 2; do
    "$TRAINING_PYTHON" pitch_margin_study.py train "$PITCH_MARGIN_OUTPUT" "$seed"
    for group in parent control rate_alternating_noise rate_noise_pitch_margin; do
        "$TRAINING_PYTHON" pitch_margin_study.py evaluate "$PITCH_MARGIN_OUTPUT" "$seed" "$group"
    done
done
"$TRAINING_PYTHON" pitch_margin_study.py summarize "$PITCH_MARGIN_OUTPUT"
"$TRAINING_PYTHON" verify_rollouts.py "$PITCH_MARGIN_OUTPUT/screen/pitch_margin_summary.json"
```

The screen uses episodes `517000–517059` at each of three observation noise levels. The candidate must retain 98% of the fixed-noise policy's mean return and speed in every condition, lower both matched-speed clean pitch metrics in every seed versus the same-budget parent-reward control, and reduce prolonged inversion counts at σ = 0.05 without increasing them at σ = 0.10. At σ = 0.05 the count must also stay at or below the 500k parent's. If it qualifies, run evaluation and summary with `--phase holdout` on `517100–517159`.

The [512k screen](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/pitch_margin_512k_summary.json) retained at least 98% of mean return and speed in all three conditions. Prolonged inversions increased from 3 to 4 at σ = 0.05 and from 1 to 2 at σ = 0.10, with 180 episodes per group in each condition. The second training seed also missed the clean pitch-amplitude criterion. The candidate did not advance to the holdout.

## Diagnose the high-speed 500k SAC checkpoint

The [mechanism figures](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/reports/Track_3_Mechanism_Diagnostics.pdf) and [report notes](../reports/track3_action_smoothness_report.md#mechanism-follow-up-on-high-speed-sac) use one frozen training seed. The primary course comparison and the three-seed 525k diagnostic use their original protocols. The CPU runs for this follow-up are archived at `/mnt/data/kaigeliang/half_cheetah_mechanisms_20261121_9T3qiH`. Raw tape hashes, model hashes, and per-episode torque outcomes are in [the summary](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/seed0_mechanism_summary.json).

Run the commands from a writable data directory with the frozen main baseline modules on `PYTHONPATH`. Set `REFERENCE` to the pinned 500k rerun root, `STUDY` to the new output root and `PRIOR` to the existing three-seed course continuation root containing `primary_parent_ablation.json`. Set `CODE` to the directory containing these Python scripts.

```bash
export PYTHONPATH="$REFERENCE" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PYTHON_BIN" "$CODE/high_speed_continuation.py" prepare "$REFERENCE" "$STUDY/continuations"
for name in clean_r00 clean_r02 clean_r05 clean_r10 clean_r25 clean_r50 noisy_control noisy_rate noisy_inversion noisy_both; do
  "$PYTHON_BIN" "$CODE/high_speed_continuation.py" train "$STUDY/continuations" "$name"
  for condition in clean full; do
    "$PYTHON_BIN" "$CODE/mechanism_rollouts.py" "$REFERENCE" "$STUDY" "$PRIOR" continuation "$name" "$condition"
  done
done
```

`mechanism_rollouts.py REFERENCE STUDY PRIOR history GROUP CONDITION` takes each of `sac_250k`, `sac_300k`, `sac_500k` and `smooth_500k` with `clean` or `full`. Run the frozen `sac_500k` in both `continuation` conditions as well. For `mask sac_500k CONDITION`, run the `only_` and `drop_` variants of every channel listed in `CHANNELS` and the four `preflip_drop_` group variants. The full and clean masks reuse verified history tapes. `mechanism_pitch_channel.py REFERENCE STUDY PRIOR CONDITION` supplies the separate `only_pitch_angle` and `drop_pitch_angle` cells. Noisy modes consume the full original 17-dimensional noise vector per observation before masking selected coordinates.

For `impulse GROUP TORQUE`, evaluate each group in `IMPULSE_GROUPS` from `mechanism_rollouts.py` at −160, −80, −40, 0, 40, 80 and 160 N·m. Use `mechanism_impulse_extension.py REFERENCE STUDY PRIOR GROUP TORQUE` at −480, −320, 320 and 480 N·m. The physics code applies a generalized pitch torque on the torso root coordinate for one 0.05 s control step at 10 s and verifies that each episode's prefix agrees with its sham. [MuJoCo simulator inputs](https://mujoco.readthedocs.io/en/latest/programming/simulation.html)

```bash
"$PYTHON_BIN" "$CODE/mechanism_summary.py" "$STUDY"
for group in prepare sac_500k clean_r00 clean_r10 clean_r50 summarize; do
  "$PYTHON_BIN" "$CODE/mechanism_holdout.py" "$REFERENCE" "$STUDY" "$PRIOR" "$group"
done
for torque in -480 -320 0 320 480 summarize; do
  "$PYTHON_BIN" "$CODE/mechanism_selected_pulse.py" "$REFERENCE" "$STUDY" "$PRIOR" "$torque"
done
"$PYTHON_BIN" track3_evidence/plot_mechanism_diagnostics.py "$STUDY/mechanism_summary.json" \
  reports/Track_3_Mechanism_Diagnostics.pdf --holdout "$STUDY/holdout/holdout_summary.json" \
  --selected-pulse "$STUDY/selected_pulse_summary.json"
```
