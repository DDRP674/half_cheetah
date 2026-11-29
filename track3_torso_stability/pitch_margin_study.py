"""Test an early pitch penalty against the fixed-noise continuation."""

import argparse
import csv
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import confirm
import noise_exposure_study as exposure
import train
from continuation_curve import TRAINING_SEEDS, checkpoint, digest, environment, read_json, write_json
from evaluate import evaluate_checkpoint, summarize


PARENT, CONTROL, METHOD, FIXED = exposure.ANCHOR, exposure.CONTROL, exposure.RATE, exposure.RATE_NOISY
CANDIDATE = "rate_noise_pitch_margin"
GROUPS = (PARENT, CONTROL, FIXED, CANDIDATE)
PAIRS = tuple((reference, CANDIDATE) for reference in (CONTROL, FIXED, PARENT))
NOISY = ("obs_005", "obs_010")
PHASES = {"screen": (517_000, 60), "holdout": (517_100, 60)}
SUMMARY = "pitch_margin_summary.json"


def runtime():
    info = environment()
    for path in (Path(__file__), Path(exposure.__file__)):
        info["source_sha256"][path.name] = digest(path)
    return info


def frozen_model(info):
    path = Path(info["path"])
    if digest(path) != info["sha256"]:
        raise ValueError(f"Checkpoint changed: {path}")
    return path, info["sha256"], info["step"]


def prepare(exposure_root, confirmation, precursor, output):
    original = read_json(exposure_root / "protocol.json")
    prior = read_json(confirmation)
    if prior["episode_seed_range"][1] >= PHASES["screen"][0]:
        raise ValueError("Previous confirmation overlaps the screen")
    if prior["protocol"]["source_screen_sha256"] != digest(exposure_root / "screen" / exposure.SUMMARY_NAME):
        raise ValueError("Confirmation and exposure study do not match")
    models = {group: prior["protocol"]["models"][group] for group in GROUPS[:-1]}
    for seed in TRAINING_SEEDS:
        parent = original["anchors"][seed]
        if parent["sha256"] != models[PARENT][seed]["sha256"]:
            raise ValueError(f"Parent checkpoint mismatch for seed {seed}")
        for group, entries in models.items():
            _, sha256, step = frozen_model(entries[seed])
            expected_step = train.START_STEP if group == PARENT else train.START_STEP + exposure.STEPS
            if step != expected_step or sha256 != prior["groups"][group]["clean"]["seeds"][seed]["model_sha256"]:
                raise ValueError(f"Reference mismatch for {group}, seed {seed}")
    protocol = {
        "runtime": runtime(), "reference": original["reference"], "parents": original["anchors"],
        "models": models, "source_confirmation_sha256": digest(confirmation),
        "precursor_audit_sha256": digest(precursor), "fine_tune_steps": exposure.STEPS, "noise_std": .05,
        "pitch_margin": {"starts_deg": train.PITCH_MARGIN_START_DEG, "caps_deg": train.PITCH_MARGIN_CAP_DEG,
                         "max_cost": 2.},
        "episodes": {phase: {"episode_start": start, "episode_count": count, "conditions": exposure.CONDITIONS}
                     for phase, (start, count) in PHASES.items()},
        "selection_rule": {
            "return_and_speed_retention_vs_fixed_in_each_condition": confirm.CLEAN_RETENTION_MIN,
            "both_clean_matched_speed_pitch_metrics_lower_than_control_in_every_seed": True,
            "obs_005_long_inversions": "fewer than fixed and no more than parent",
            "obs_010_long_inversions": "no more than fixed",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError(f"Cannot change the frozen protocol: {path}")
    write_json(path, protocol)


def train_candidate(output, protocol, seed):
    parent = protocol["parents"][seed]
    path, _, _ = frozen_model(parent)
    if digest(path.with_name("final_replay_buffer.pkl")) != parent["replay_sha256"]:
        raise ValueError(f"Parent replay changed for seed {seed}")
    train.train(SimpleNamespace(
        reference=Path(protocol["reference"]), output=output / "model", method=METHOD, seed=seed,
        steps=protocol["fine_tune_steps"], device="cpu", alternate_observation_noise_std=protocol["noise_std"],
        pitch_margin_cost=protocol["pitch_margin"]["max_cost"],
    ))


def candidate_record(output, protocol, seed):
    folder = output / "model" / "training" / METHOD / f"seed_{seed}"
    receipt = read_json(folder / "completion.json")
    recipe = {
        "training_seed": seed, "interaction_seed": 61_000 + seed, "method": METHOD,
        "parent_model_sha256": protocol["parents"][seed]["sha256"], "parent_start_step": train.START_STEP,
        "fine_tune_steps": protocol["fine_tune_steps"], "learning_rate": train.LEARNING_RATE,
        "replay_history_steps": train.RETAINED_STEPS, "pitch_rate_cost": train.RATE_COST,
        "pitch_rate_cap_rad_s": train.MAX_ABS_RATE, "extra_inversion_cost": 0.,
        "alternating_observation_noise": {"std": protocol["noise_std"], "schedule": "clean_then_noisy"},
    }
    margin = receipt["pitch_margin"]
    if any(receipt[key] != value for key, value in recipe.items()) or any(
        margin[key] != value for key, value in protocol["pitch_margin"].items()
    ):
        raise ValueError(f"Training receipt differs from the protocol: {folder}")
    with (folder / "train_monitor.csv").open() as stream:
        next(stream)
        rows = list(csv.DictReader(stream))
    schedule = [(1000, str(i % 2 == 1)) for i in range(protocol["fine_tune_steps"] // 1000)]
    if [(int(row["l"]), row["training_observation_noise_active"]) for row in rows] != schedule:
        raise ValueError(f"Unexpected training schedule: {folder}")
    activity = {"parent_replay": margin}
    for condition, subset in (("clean", rows[::2]), ("obs_005", rows[1::2])):
        active = [int(row["episode_pitch_margin_active_steps"]) for row in subset]
        cost = [float(row["episode_pitch_margin_cost"]) for row in subset]
        if any(not (0 <= steps <= 1000 and 0 <= value <= margin["max_cost"] * steps) or
               (steps > 0) != (value > 0) for steps, value in zip(active, cost, strict=True)):
            raise ValueError(f"Unexpected margin activity: {folder}")
        activity[condition] = {"total_steps": 1000 * len(subset), "active_steps": sum(active),
                               "sum_added_cost": sum(cost)}
    model = checkpoint(folder / "final_model.zip", seed, train.START_STEP + protocol["fine_tune_steps"], "final")
    if model["sha256"] != receipt["model_sha256"]:
        raise ValueError(f"Checkpoint differs from the completion receipt: {folder}")
    return (Path(model["path"]), model["sha256"], model["step"]), activity


def model_for(output, protocol, group, seed):
    if group == CANDIDATE:
        return candidate_record(output, protocol, seed)[0]
    return frozen_model(protocol["models"][group][seed])


def finish(output, protocol, phase):
    target = output / phase
    options = protocol["episodes"][phase]
    manifest = {}
    for group in GROUPS:
        for seed in TRAINING_SEEDS:
            _, sha256, step = model_for(output, protocol, group, seed)
            for condition, (reset_noise, obs_noise) in options["conditions"].items():
                name = f"{group}-seed{seed}-{condition}"
                path = target / "evaluation" / f"{name}.json"
                raw = read_json(path)
                expected = {"condition": condition, "checkpoint_step": step, "reset_noise_scale": reset_noise,
                            "base_observation_noise_std": obs_noise, "wraps_environment": False, "wraps_policy": False}
                trace_hash = digest(path.with_suffix(".npz"))
                if raw["model_sha256"] != sha256 or raw["evaluation_spec"] != expected or raw["trace_sha256"] != trace_hash:
                    raise ValueError(f"Unexpected rollout provenance: {path}")
                manifest[name] = {"episodes_sha256": digest(path), "traces_sha256": trace_hash}
    report = summarize(target, groups=GROUPS, pairs=PAIRS, **options)
    groups = report["groups"]
    retention = {
        condition: {metric: groups[CANDIDATE][condition]["mean"][metric] / groups[FIXED][condition]["mean"][metric]
                    for metric in exposure.RETENTION_METRICS} for condition in options["conditions"]
    }
    counts = {condition: {group: groups[group][condition]["long_inversions"] for group in GROUPS} for condition in NOISY}
    pitch = {
        reference: [row[f"{CANDIDATE}_vs_{reference}"] for row in report["matched_speed"]["clean"]]
        for reference in (CONTROL, FIXED)
    }
    checks = {
        "return_and_speed_retained_vs_fixed_in_each_condition":
            all(min(metrics.values()) >= confirm.CLEAN_RETENTION_MIN for metrics in retention.values()),
        "both_clean_pitch_metrics_lower_than_control_in_every_seed": all(
            row["paired_episodes"] > 0 and all(row["candidate"][key] < row["reference"][key]
                                               for key in exposure.PITCH_METRICS) for row in pitch[CONTROL]
        ),
        "obs_005_fewer_inversions_than_fixed": counts["obs_005"][CANDIDATE] < counts["obs_005"][FIXED],
        "obs_005_at_most_parent": counts["obs_005"][CANDIDATE] <= counts["obs_005"][PARENT],
        "obs_010_at_most_fixed": counts["obs_010"][CANDIDATE] <= counts["obs_010"][FIXED],
    }
    report.update(
        protocol=protocol, raw_evaluation_sha256=manifest, checks=checks, qualifies=all(checks.values()),
        retention_vs_fixed=retention, inversion_counts=counts,
        clean_speed_matched_means={
            reference: {key: {side: mean(row[side][key] for row in rows) for side in ("reference", "candidate")}
                        for key in (*exposure.PITCH_METRICS, "mean_speed_m_s")}
            for reference, rows in pitch.items() if all(row["paired_episodes"] > 0 for row in rows)
        },
        training_margin_activity=[candidate_record(output, protocol, seed)[1] for seed in TRAINING_SEEDS],
        paired_prolonged_inversions={
            condition: {f"{b}_vs_{a}": confirm.paired_inversions(
                target, a, b, condition=condition,
                episode_start=options["episode_start"], episode_count=options["episode_count"],
            ) for a, b in PAIRS} for condition in NOISY
        },
    )
    write_json(target / SUMMARY, report)
    print(f"Wrote {target / SUMMARY}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    for name in ("exposure_root", "confirmation", "precursor", "output"):
        setup.add_argument(name, type=Path)
    for command in ("train", "evaluate", "summarize"):
        worker = commands.add_parser(command)
        worker.add_argument("output", type=Path)
        if command != "summarize":
            worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
        if command == "evaluate":
            worker.add_argument("group", choices=GROUPS)
        if command != "train":
            worker.add_argument("--phase", choices=PHASES, default="screen")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.exposure_root, args.confirmation, args.precursor, args.output)
        return
    protocol = read_json(args.output / "protocol.json")
    if protocol["runtime"] != runtime():
        raise ValueError("Source or runtime differs from the frozen protocol")
    if args.command == "train":
        train_candidate(args.output, protocol, args.seed)
        return
    if args.phase == "holdout" and not read_json(args.output / "screen" / SUMMARY)["qualifies"]:
        raise ValueError("The screening result did not meet the holdout criteria")
    if args.command == "evaluate":
        evaluate_checkpoint(args.output / args.phase, args.group, args.seed,
                            model_for(args.output, protocol, args.group, args.seed), **protocol["episodes"][args.phase])
    else:
        finish(args.output, protocol, args.phase)


if __name__ == "__main__":
    main()
