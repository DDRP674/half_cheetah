"""Verify the raw tapes and summarize the four HalfCheetah mechanism tests."""

import argparse
from pathlib import Path

import numpy as np

import high_speed_continuation as continuation
import mechanism_impulse_extension as impulse_extension
import mechanism_pitch_channel as pitch_channel
import mechanism_rollouts as rollout
from continuation_curve import digest, read_json, write_json
from trajectory_metrics import DT, match_speed, match_speed_groups, upright_samples, wrapped_pitch


SUSTAINED_FRAMES = 20
BANDS = (0, 2, 4, 7, 10)
RECOVERY_FRAMES = 10
FOLLOWUP = 100


def load(output, study, group, condition, manifest):
    file_study, mode = study, str(condition)
    if study == "mask" and condition in ("clean", "full"):
        file_study = "history"
    path = output / file_study / f"{group}_{mode}"
    receipt = path.with_suffix(".json")
    trace = path.with_suffix(".npz")
    info = read_json(receipt)
    if (digest(trace) != info["trace_sha256"] or digest(Path(info["model"]["path"])) != info["model"]["sha256"]
            or info["script_sha256"] != digest(Path(rollout.__file__))):
        raise ValueError(f"Invalid rollout provenance: {path}")
    with np.load(trace) as data:
        values, ids = data["traces"], data["episode_ids"]
    start, count = rollout.EPISODES[study]
    expected_ids = [rollout.PRE_FLIP_EPISODE] if mode.startswith("preflip_") else list(range(start, start + count))
    if (ids.tolist() != expected_ids or info["episode_ids"] != expected_ids
            or values.shape != (len(ids), rollout.STEPS, len(rollout.COLUMNS))
            or tuple(info["columns"]) != rollout.COLUMNS or info["dt"] != DT):
        raise ValueError(f"Unexpected episode protocol: {path}")
    assert np.isnan(values[:, 0, 3]).all()
    assert np.isfinite(values[:, 1:]).all() and np.isfinite(np.delete(values[:, 0], 3, axis=1)).all()
    np.testing.assert_allclose(values[:, :, 4], values[:, :, 5] - values[:, :, 6], atol=1e-10, rtol=0)
    manifest[f"{file_study}/{path.name}"] = {"receipt": digest(receipt), "trace": info["trace_sha256"],
                                            "episode_count": len(ids), "step": info["model"]["step"],
                                            "checkpoint": info["model"]["sha256"]}
    return values, ids, info


def inverted(tape):
    return np.cos(tape[..., 2]) < 0


def basic(tape):
    pitch = wrapped_pitch(tape)
    facing_down = inverted(tape)
    return {
        "episodes": len(tape), "mean_return": float(tape[:, :, 4].sum(axis=1).mean()),
        "mean_speed_m_s": float(tape[:, :, 0].mean()), "long_inversions": int((facing_down.mean(1) > .1).sum()),
        "mean_inverted_s": float(facing_down.sum(axis=1).mean() * DT),
        "absolute_pitch_p90_deg": float(np.quantile(np.abs(pitch[:, 100:]), .9, axis=1).mean()),
        "mean_action_change_l2": float(tape[:, 1:, 3].mean()),
    }


def spectrum(tape):
    diff = np.diff(tape[:, 100:, 8:], axis=1)
    n = diff.shape[1]
    frequency = np.fft.rfftfreq(n, DT)
    energy = np.square(np.abs(np.fft.rfft(diff, axis=1))) / n ** 2
    energy[:, 1:] *= 2
    total = energy.sum(axis=2).mean(axis=0)
    np.testing.assert_allclose(total.sum(), np.square(diff).sum(axis=2).mean(), atol=1e-12)
    return {"band_edges_hz": BANDS, "band_energy": [float(total[(frequency >= lo) & (frequency < hi)].sum())
                                                    for lo, hi in zip(BANDS[:-1], BANDS[1:], strict=True)],
            "centroid_hz": float(np.dot(frequency, total) / total.sum())}


def episode(tape):
    down = inverted(tape)
    bouts = np.flatnonzero(np.convolve(down.astype(int), np.ones(SUSTAINED_FRAMES, dtype=int), "valid")
                           == SUSTAINED_FRAMES)
    return {"return": float(tape[:, 4].sum()), "inverted_s": float(down.sum() * DT),
            "first_inversion_at_least_one_second_s": float((int(bouts[0]) + 1) * DT) if len(bouts) else None,
            "long_inversion": bool(down.mean() > .1)}


def inversion_changes(reference, candidate, ids):
    a, b = (inverted(tape).mean(1) > .1 for tape in (reference, candidate))
    return {"reference_only": ids[a & ~b].tolist(), "candidate_only": ids[b & ~a].tolist(),
            "both": ids[a & b].tolist()}


def history(output, manifest):
    return {group: {condition: basic(tape) | {"action_difference_spectrum": spectrum(tape)}
                    for condition in ("clean", "full")
                    for tape, _, _ in (load(output, "history", group, condition, manifest),)}
            for group in rollout.HISTORY}


def masks(output, manifest):
    reference, ids, source = load(output, "mask", "sac_500k", "full", manifest)
    if not source["original_trace_archive_sha256"]:
        raise ValueError("Full Gaussian replay was not checked against the course records")
    i, = np.flatnonzero(ids == rollout.PRE_FLIP_EPISODE)
    result = {}
    for mode in (*rollout.MASKS, *pitch_channel.MODES):
        tapes, episodes, receipt = load(output, "mask", "sac_500k", mode, manifest)
        if mode in pitch_channel.MODES and (
            receipt["pitch_angle_index"] != 1 or receipt["extension_sha256"] != digest(Path(pitch_channel.__file__))
        ):
            raise ValueError("Pitch-angle mask provenance differs")
        if mode.startswith("preflip_"):
            np.testing.assert_array_equal(tapes[0, :rollout.PRE_FLIP_START], reference[i, :rollout.PRE_FLIP_START])
            baseline = reference[i:i + 1]
            selected = tapes[0]
        else:
            assert np.array_equal(ids, episodes)
            baseline = reference
            selected = tapes[i]
        result[mode] = basic(tapes) | {"paired_long_inversions_vs_full": inversion_changes(baseline, tapes, episodes),
                                     "episode_500029": episode(selected)}
    return result


def continuation_eval(output, manifest):
    cells, tapes, training = {}, {}, {}
    for group in ("sac_500k", *continuation.METHODS):
        cells[group], tapes[group] = {}, {}
        for condition in ("clean", "full"):
            tape, ids, meta = load(output, "continuation", group, condition, manifest)
            cells[group][condition] = basic(tape)
            tapes[group][condition] = tape
        if group in continuation.METHODS:
            steps = meta["model"]["inverted_steps_by_training_episode"]
            training[group] = {
                "retained_replay_inverted_steps": meta["model"]["inverted_steps_in_parent_replay"],
                "inverted_steps": sum(steps), "episodes_with_inversion": sum(n > 0 for n in steps),
                "inverted_steps_by_episode": steps,
            }
    dry = {group: upright_samples(cell["clean"], wrapped_pitch(cell["clean"]), 45, 1, 100)
           for group, cell in tapes.items()}
    pairs = [(group, "clean_r00") for group in continuation.CLEAN if group != "clean_r00"] + [
        ("clean_r10", "sac_500k"), ("noisy_rate", "noisy_control"), ("noisy_inversion", "noisy_control"),
        ("noisy_both", "noisy_control"), ("noisy_both", "noisy_rate"), ("noisy_both", "noisy_inversion"),
    ]
    return {"groups": cells, "training_inversions": training,
            "matched_speed_and_inversion_pairs": {
                f"{group}_vs_{ref}": {"clean": match_speed(dry[ref], dry[group]),
                                      "noisy_inversions": inversion_changes(tapes[ref]["full"], tapes[group]["full"], ids)}
                for group, ref in pairs},
            "common_speed_support_all_sweep_weights": match_speed_groups({group: dry[group] for group in continuation.CLEAN})}


def pulse_episode(tape):
    pitch = np.abs(wrapped_pitch(tape))
    speed = tape[:, 0]
    start = rollout.PULSE_AT
    speed_before = float(speed[start - 20:start].mean())
    eligible = speed_before >= 1. and pitch[start - 1] <= 45.
    after = slice(start, start + FOLLOWUP)
    rolling = np.convolve(np.pad(speed, (9, 0), mode="edge"), np.full(10, .1), "valid")
    stable = (pitch <= 30.) & (rolling >= .8 * speed_before)
    good = np.flatnonzero(np.convolve(stable[after].astype(int), np.ones(RECOVERY_FRAMES, dtype=int), "valid")
                          == RECOVERY_FRAMES)
    return {"pre_pulse_running": bool(eligible), "pre_pulse_speed_m_s": speed_before,
            "any_inverted_first_5_s": bool(np.any(pitch[after] > 90.)),
            "inverted_seconds_first_5_s": float((pitch[after] > 90.).sum() * DT),
            "peak_pitch_first_1_s_deg": float(pitch[start:start + 20].max()),
            "recovery_start_after_pulse_s": float(int(good[0]) * DT) if len(good) and eligible else None}


def impulse(output, manifest, policies=rollout.IMPULSE_GROUPS, torques=None):
    levels = sorted((*rollout.TORQUES, *impulse_extension.TORQUES)) if torques is None else torques
    groups = {}
    for group in policies:
        base, ids, zero = load(output, "impulse", group, 0, manifest)
        assert zero["torque_nm"] == 0
        groups[group] = {}
        for torque in levels:
            if torque:
                tape, paired, info = load(output, "impulse", group, torque, manifest)
                assert np.array_equal(ids, paired) and info["torque_nm"] == torque
                if torque in impulse_extension.TORQUES:
                    assert info["extension_sha256"] == digest(Path(impulse_extension.__file__))
                np.testing.assert_array_equal(base[:, :rollout.PULSE_AT], tape[:, :rollout.PULSE_AT])
                assert np.all(base[:, rollout.PULSE_AT, 7] != tape[:, rollout.PULSE_AT, 7])
            else:
                tape = base
            cases = {int(i): pulse_episode(x) for i, x in zip(ids, tape, strict=True)}
            eligible = [r for r in cases.values() if r["pre_pulse_running"]]
            elapsed = [r["recovery_start_after_pulse_s"] for r in eligible if r["recovery_start_after_pulse_s"] is not None]
            groups[group][str(torque)] = {
                "original_episodes": len(ids), "pre_pulse_running": len(eligible),
                "any_inverted_first_5_s": sum(r["any_inverted_first_5_s"] for r in eligible),
                "recovered_in_5_s": len(elapsed),
                "median_recovery_start_s_among_recovered": float(np.median(elapsed)) if elapsed else None,
                "mean_recovery_start_censored_at_5_s": (sum(elapsed) + 5 * (len(eligible) - len(elapsed))) / len(eligible),
                "mean_peak_pitch_first_1_s_deg": float(np.mean([r["peak_pitch_first_1_s_deg"] for r in eligible])),
                "mean_inverted_s_first_5_s": float(np.mean([r["inverted_seconds_first_5_s"] for r in eligible])),
                "episodes": cases,
            }
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", choices=("history", "mask", "continuation", "impulse"))
    args = parser.parse_args()
    jobs = {"history": history, "mask": masks, "continuation": continuation_eval, "impulse": impulse}
    selected = (args.only,) if args.only else tuple(jobs)
    manifest = {}
    report = {key: jobs[key](args.output, manifest) for key in selected}
    report.update({
        "rollout_protocol": {"episodes": rollout.EPISODES, "noise_channels": rollout.CHANNELS | {"pitch_angle": (1,)},
                             "preflip_window": [rollout.PRE_FLIP_START * DT, rollout.PRE_FLIP_STOP * DT],
                             "pulse_at_s": rollout.PULSE_AT * DT, "pulse_duration_s": DT,
                             "public_mask_condition_std": .05, "initial_pulse_nm": rollout.TORQUES,
                             "stress_extension_pulse_nm": impulse_extension.TORQUES},
        "continuation_protocol": read_json(args.output / "continuations/protocol.json"),
        "raw_evaluation_sha256": manifest, "episode_count": sum(x["episode_count"] for x in manifest.values()),
    })
    write_json(args.output / (f"{args.only}_summary.json" if args.only else "mechanism_summary.json"), report)
    print(f"Verified {report['episode_count']} episodes in {len(manifest)} cells", flush=True)


if __name__ == "__main__":
    main()
