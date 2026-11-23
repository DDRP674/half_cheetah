"""Replay archived inversions and separate their reward by physical phase."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
from stable_baselines3 import SAC

from baseline.baseline_core import evaluate_policy_episodes, make_env
from continuation_curve import TRAINING_SEEDS, digest, read_json, write_json
from inversion_audit import SPEED_WINDOW_STEPS, SUSTAINED_STEPS, segments
from trajectory_metrics import DT, wrapped_pitch


REFERENCE_ORDER = ("rate_alternating_noise", "parent", "pitch_rate_only", "control", "rate_cycled_noise")
TRACE_FIELDS = ("x_velocity", "x_position", "torso_pitch", "action_delta_l2")
REWARD_FIELDS = ("reward", "forward_reward", "control_cost")
SUMMARY_NAME = "phase_reward_summary.json"
BEFORE = "before_first_sustained_inversion"
INVERTED = "inverted_after_onset"


def model_for(summary, report, group, seed, expected_hash):
    pinned = report["protocol"]["models"].get(group)
    if pinned is None:
        if group != "rate_cycled_noise":
            raise ValueError(f"No pinned checkpoint path for {group}")
        folder = summary.parent.parent / "model" / "training" / "pitch_rate_only" / f"seed_{seed}"
        receipt = read_json(folder / "completion.json")
        model_path = folder / "final_model.zip"
        expected_step = receipt["parent_start_step"] + receipt["fine_tune_steps"]
        if receipt["model_sha256"] != expected_hash:
            raise ValueError(f"Training receipt differs from the archived rollout: {folder}")
    else:
        model_path = Path(pinned[seed]["path"])
        expected_step = pinned[seed]["step"]
        if pinned[seed]["sha256"] != expected_hash:
            raise ValueError(f"Pinned checkpoint differs from the archived rollout: {model_path}")
    if digest(model_path) != expected_hash:
        raise ValueError(f"Model bytes differ from the archived rollout: {model_path}")
    policy = SAC.load(model_path, device="cpu")
    if policy.num_timesteps != expected_step:
        raise ValueError(f"Model step differs from the archived rollout: {model_path}")
    return policy


def phase_masks(trace):
    inverted = np.cos(trace[:, 2]) < 0
    bouts = list(segments(inverted))
    first = next(((start, end) for start, end in bouts if end - start >= SUSTAINED_STEPS), None)
    start, end = first if first is not None else bouts[0]
    upright = np.abs(wrapped_pitch(trace)) <= 45.
    recovery = next((max(left, end) for left, right in segments(upright)
                     if right - max(left, end) >= SPEED_WINDOW_STEPS), None)
    t = np.arange(len(trace))
    before = t < start
    after = (t >= recovery) & ~inverted if recovery is not None else np.zeros(len(trace), dtype=bool)
    upside_down = inverted & ~before
    transition = ~(before | after | upside_down)
    return start, recovery, first is not None, {
        BEFORE: before,
        INVERTED: upside_down,
        "non_inverted_before_recovery": transition,
        "non_inverted_after_recovery": after,
    }


def phase_reward(steps, masks):
    values = np.asarray([[row[key] for key in REWARD_FIELDS] for row in steps])
    if not np.isfinite(values).all() or not np.allclose(values[:, 0], values[:, 1] - values[:, 2], atol=1e-10, rtol=0):
        raise ValueError("Step rewards do not equal forward reward less control cost")
    speed = np.asarray([row["x_velocity"] for row in steps])
    return {
        phase: {"seconds": int(mask.sum()) * DT,
                **dict(zip(("return", "forward_reward", "control_cost"), values[mask].sum(axis=0).tolist(), strict=True)),
                "mean_speed_m_s": float(speed[mask].mean()) if mask.any() else None}
        for phase, mask in masks.items()
    }


def replay(model, episode, condition, reset_noise, obs_noise, archived, trace):
    actual, rows = evaluate_policy_episodes(
        model, lambda: make_env("HalfCheetah-v5", seed=episode, reset_noise_scale=reset_noise,
                                observation_noise_std=obs_noise),
        n_episodes=1, seed_start=episode, condition=condition, checkpoint_step=model.num_timesteps,
    )
    replayed = np.asarray([[row[key] for key in TRACE_FIELDS] for row in rows])
    if not np.array_equal(trace, replayed, equal_nan=True) or any(
        actual[0][key] != archived[key] for key in
        ("return", "forward_reward", "control_cost", "upside_down_fraction", "episode_length", "checkpoint_step")
    ):
        raise ValueError(f"Trajectory or reward differs from the original evaluation: {condition}, episode {episode}")
    return rows


def load_group(summary, report, group, condition, seed, episode_ids):
    name = f"{group}-seed{seed}-{condition}"
    path = summary.parent / "evaluation" / f"{name}.json"
    trace_path = path.with_suffix(".npz")
    receipt = report["raw_evaluation_sha256"][name]
    if digest(path) != receipt["episodes_sha256"] or digest(trace_path) != receipt["traces_sha256"]:
        raise ValueError(f"Evaluation files differ from their archived hashes: {path}")
    data = read_json(path)
    scored = data["episodes"]
    expected = report["groups"][group][condition]["seeds"][seed]
    if data["model_sha256"] != expected["model_sha256"] or [row["episode_seed"] for row in scored] != episode_ids:
        raise ValueError(f"Unpaired evaluation file: {path}")
    with np.load(trace_path) as archive:
        traces = archive["traces"]
    if traces.shape != (len(episode_ids), 1000, 4):
        raise ValueError(f"Unexpected trace shape: {trace_path}")
    return scored, traces, data["model_sha256"]


def analyze(summary, output, seed):
    report = read_json(summary)
    low, high = report["episode_seed_range"]
    episode_ids = list(range(low, high + 1))
    groups = tuple(report["groups"])
    models, cases = {}, []
    for condition, (reset_noise, obs_noise) in report["conditions"].items():
        archive = {group: load_group(summary, report, group, condition, seed, episode_ids) for group in groups}
        for index, episode in enumerate(episode_ids):
            failed = [group for group in groups if archive[group][0][index]["upside_down_fraction"] > .1]
            if not failed:
                continue
            reference = next((group for group in REFERENCE_ORDER
                              if group in archive and archive[group][0][index]["upside_down_fraction"] == 0), None)
            replayed = {}
            for group in (failed if reference is None else [*failed, reference]):
                scored, traces, sha256 = archive[group]
                if group not in models:
                    models[group] = model_for(summary, report, group, seed, sha256)
                replayed[group] = replay(
                    models[group], episode, condition, reset_noise, obs_noise, scored[index], traces[index],
                )
            for group in failed:
                scored, traces, _ = archive[group]
                episode_return = scored[index]["return"]
                start, recovery, sustained, masks = phase_masks(traces[index])
                rewards = phase_reward(replayed[group], masks)
                reference_return = archive[reference][0][index]["return"] if reference is not None else None
                cases.append({
                    "condition": condition, "training_seed": seed, "episode_seed": episode, "group": group,
                    "return": episode_return, "upside_down_fraction": scored[index]["upside_down_fraction"],
                    "onset_s": round((start + 1) * DT, 4), "has_sustained_bout": sustained,
                    "recovered_upright_s": round((recovery + 1) * DT, 4) if recovery is not None else None,
                    "ended_inverted": bool(np.cos(traces[index, -1, 2]) < 0),
                    "reward_by_phase": rewards,
                    "reference": reference,
                    "reference_return": reference_return,
                    "reference_reward_at_same_times": phase_reward(replayed[reference], masks)
                    if reference is not None else None,
                    "return_ratio_vs_reference": episode_return / reference_return
                    if reference_return is not None and reference_return > 0 else None,
                })
    for group in groups:
        for condition in report["conditions"]:
            observed = sum(row["group"] == group and row["condition"] == condition for row in cases)
            expected = report["groups"][group][condition]["seeds"][seed]["long_inversions"]
            if observed != expected:
                raise ValueError(f"Failure coverage differs for {group}, {condition}, seed {seed}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"seed{seed}.json", {
        "source": str(summary.absolute()), "source_sha256": digest(summary), "training_seed": seed,
        "episodes_scanned": len(groups) * len(episode_ids) * len(report["conditions"]),
        "cases": cases,
    })
    print(f"Verified {len(cases)} inversion cases for training seed {seed}", flush=True)


def describe(cases):
    matched = [row["return_ratio_vs_reference"] for row in cases if row["return_ratio_vs_reference"] is not None]
    before_shares = [row["reward_by_phase"][BEFORE]["return"] / row["return"]
                     for row in cases if row["return"] > 0]
    return {
        "count": len(cases), "matched": len(matched),
        "median_onset_s": median(row["onset_s"] for row in cases) if cases else None,
        "median_pre_onset_return_share": median(before_shares) if before_shares else None,
        "median_inverted_speed_m_s": median(row["reward_by_phase"][INVERTED]["mean_speed_m_s"] for row in cases)
        if cases else None,
        "inverted_net_reward_positive": sum(row["reward_by_phase"][INVERTED]["return"] > 0 for row in cases),
        "median_score_ratio": median(matched) if matched else None,
        "at_least_80_percent": sum(ratio >= .8 for ratio in matched),
        "at_least_90_percent": sum(ratio >= .9 for ratio in matched),
        "exceeds_paired_score": sum(ratio > 1. for ratio in matched),
    }


def summarize(summary, output):
    shards = [read_json(output / f"seed{seed}.json") for seed in TRAINING_SEEDS]
    if any(shard["source_sha256"] != digest(summary) for shard in shards):
        raise ValueError("The replay shards came from different source summaries")
    cases = [case for shard in shards for case in shard["cases"]]
    stats = {condition: describe([row for row in cases if row["condition"] == condition])
             for condition in read_json(summary)["conditions"]}
    path = output / SUMMARY_NAME
    write_json(path, {
        "source": str(summary.absolute()), "source_sha256": digest(summary),
        "analysis_source_sha256": digest(Path(__file__)),
        "episodes_scanned": sum(row["episodes_scanned"] for row in shards),
        "reference_priority": list(REFERENCE_ORDER), "by_condition": stats, "cases": cases,
    })
    print(f"Wrote {path}", flush=True)


def combine(inputs, output):
    sources = {}
    cases = []
    for path in inputs:
        name = path.parent.name
        item = read_json(path)
        if name in sources or any(entry["source_sha256"] == item["source_sha256"] for entry in sources.values()):
            raise ValueError(f"Duplicate evaluation batch: {path}")
        sources[name] = {key: value for key, value in item.items() if key != "cases"}
        cases.extend(dict(batch=name, **row) for row in item["cases"])
    for row in cases:
        for phases, value in ((row["reward_by_phase"], row["return"]),
                              (row["reference_reward_at_same_times"], row["reference_return"])):
            if phases is None:
                continue
            if abs(sum(phase["return"] for phase in phases.values()) - value) > 1e-8 or abs(
                sum(phase["seconds"] for phase in phases.values()) - 50.
            ) > 1e-8:
                raise ValueError(f"Phase totals differ from the original episode: {row['episode_seed']}")
    write_json(output, {
        "episodes_scanned": sum(source["episodes_scanned"] for source in sources.values()),
        "combination_source_sha256": digest(Path(__file__)),
        "all_cases": describe(cases),
        "by_condition": {condition: describe([row for row in cases if row["condition"] == condition])
                         for condition in sorted({row["condition"] for row in cases})},
        "by_onset": {
            key: describe([row for row in cases if start <= row["onset_s"] < end])
            for key, start, end in (("first_quarter", 0., 12.5), ("middle_half", 12.5, 37.5),
                                    ("final_quarter", 37.5, 50. + DT))
        },
        "source_runs": sources, "cases": cases,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--seed", type=int, choices=TRAINING_SEEDS)
    action.add_argument("--combine", type=Path, nargs="+", metavar="BATCH_SUMMARY")
    args = parser.parse_args()
    if args.combine:
        combine((args.summary, *args.combine), args.output)
    elif args.seed is None:
        summarize(args.summary, args.output)
    else:
        analyze(args.summary, args.output, args.seed)


if __name__ == "__main__":
    main()
