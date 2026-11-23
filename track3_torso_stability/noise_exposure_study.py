"""Continue from matched parents to test noisy interaction and an inversion cost."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import confirm
from continuation_curve import TRAINING_SEEDS, checkpoint, digest, environment, read_json, write_json
from evaluate import evaluate_checkpoint, summarize
from train import METHOD_COSTS, START_STEP, parent_run, train


ANCHOR, CONTROL, RATE = "parent", "control", "pitch_rate_only"
RATE_NOISY, BOTH, BOTH_NOISY = "rate_alternating_noise", "torso_cost", "both_alternating_noise"
BRANCHES = {
    CONTROL: (CONTROL, 0.), RATE: (RATE, 0.), BOTH: (BOTH, 0.),
    RATE_NOISY: (RATE, .05), BOTH_NOISY: (BOTH, .05),
}
GROUPS = (ANCHOR, *BRANCHES)
PAIRS = ((CONTROL, RATE), (CONTROL, BOTH_NOISY), (RATE, RATE_NOISY), (BOTH, BOTH_NOISY),
         (RATE, BOTH), (RATE_NOISY, BOTH_NOISY), (ANCHOR, BOTH_NOISY))
STEPS = 12_000
PHASES = {"screen": (515_000, 40), "holdout": (515_100, 60)}
CONDITIONS = {"clean": [.1, 0.], "obs_005": [.1, .05], "obs_010": [.1, .10]}
PITCH_METRICS = ("pitch_abs_p90_deg", "pitch_abs_change_deg_s")
RETENTION_METRICS = ("return", "mean_x_velocity")
SUMMARY_NAME = "noise_exposure_summary.json"


def runtime():
    data = environment()
    path = Path(__file__)
    data["source_sha256"][path.name] = digest(path)
    return data


def prepare(reference, validated_parents, output):
    earlier = read_json(validated_parents)
    expected = earlier["protocol"]["groups"]["parent_500k"]
    anchors = []
    for seed in TRAINING_SEEDS:
        model = checkpoint(parent_run(reference, seed) / "models" / "final_model.zip", seed, START_STEP, "parent")
        if model["sha256"] != expected[seed]["sha256"]:
            raise ValueError(f"Wrong frozen continuation parent for seed {seed}")
        model["replay_sha256"] = digest(Path(model["path"]).with_name("final_replay_buffer.pkl"))
        anchors.append(model)
    protocol = {
        "runtime": runtime(), "reference": str(reference.absolute()), "anchors": anchors,
        "training": {branch: {"method": method, "noise_std": std} for branch, (method, std) in BRANCHES.items()},
        "steps": STEPS,
        "episodes": {phase: {"episode_start": start, "episode_count": count, "conditions": CONDITIONS}
                     for phase, (start, count) in PHASES.items()},
        "minimum_clean_retention_vs_rate_only": confirm.CLEAN_RETENTION_MIN,
        "selection_rule": {
            "both_clean_matched_speed_pitch_metrics_lower_than_control_in_every_seed": True,
            "obs_005_long_inversions": "fewer than both rate-only branches, at most the 500k parent",
            "obs_010_long_inversions": "at most the clean rate-only branch",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    target = output / "protocol.json"
    if target.exists() and read_json(target) != protocol:
        raise ValueError(f"Cannot change an existing protocol: {target}")
    write_json(target, protocol)


def training_args(output, protocol, group, seed):
    config = protocol["training"][group]
    return SimpleNamespace(
        reference=Path(protocol["reference"]), output=output / "models" / group, method=config["method"],
        seed=seed, steps=protocol["steps"], device="cpu", alternate_observation_noise_std=config["noise_std"],
    )


def model_for(output, protocol, group, seed):
    parent = protocol["anchors"][seed]
    if group == ANCHOR:
        model = parent
    else:
        args = training_args(output, protocol, group, seed)
        folder = args.output / "training" / args.method / f"seed_{seed}"
        receipt = read_json(folder / "completion.json")
        std = args.alternate_observation_noise_std
        expected = {"std": std, "schedule": "clean_then_noisy"} if std else None
        if receipt.get("alternating_observation_noise") != expected:
            raise ValueError(f"Unexpected noise treatment in {folder}")
        if std:
            with (folder / "train_monitor.csv").open() as stream:
                next(stream)
                schedule = [row["training_observation_noise_active"] == "True" for row in csv.DictReader(stream)]
            if schedule != [bool(i % 2) for i in range(args.steps // 1000)]:
                raise ValueError(f"Unexpected observed noise schedule: {folder}")
        rate, inversion = METHOD_COSTS[args.method]
        if (receipt["parent_model_sha256"] != parent["sha256"] or receipt["training_seed"] != seed
                or receipt["fine_tune_steps"] != args.steps or receipt["method"] != args.method
                or receipt["pitch_rate_cost"] != rate or receipt["extra_inversion_cost"] != inversion):
            raise ValueError(f"Unexpected training provenance: {folder}")
        model = checkpoint(folder / "final_model.zip", seed, START_STEP + args.steps, "final")
        if model["sha256"] != receipt["model_sha256"]:
            raise ValueError(f"Training receipt differs from final checkpoint: {folder}")
    path = Path(model["path"])
    if digest(path) != model["sha256"]:
        raise ValueError(f"Checkpoint differs from the frozen hash: {path}")
    return path, model["sha256"], model["step"]


def evaluate(output, protocol, phase, group, seed):
    for candidate in (group, ANCHOR) if group == CONTROL else (group,):
        model = model_for(output, protocol, candidate, seed)
        evaluate_checkpoint(output / phase, candidate, seed, model, **protocol["episodes"][phase])


def finish(output, protocol, phase):
    target = output / phase
    options = protocol["episodes"][phase]
    raw = {}
    for group in GROUPS:
        for seed in TRAINING_SEEDS:
            _, identity, _ = model_for(output, protocol, group, seed)
            for condition in CONDITIONS:
                name = f"{group}-seed{seed}-{condition}"
                path = target / "evaluation" / f"{name}.json"
                if read_json(path)["model_sha256"] != identity:
                    raise ValueError(f"Checkpoint differs from rollout identity: {path}")
                raw[name] = {"episodes_sha256": digest(path), "traces_sha256": digest(path.with_suffix(".npz"))}
    report = summarize(target, groups=GROUPS, pairs=PAIRS, **options)
    group = report["groups"]
    retention = {m: group[BOTH_NOISY]["clean"]["mean"][m] / group[RATE]["clean"]["mean"][m]
                 for m in RETENTION_METRICS}
    pitch = [row[f"{BOTH_NOISY}_vs_{CONTROL}"] for row in report["matched_speed"]["clean"]]
    counts = {condition: {name: group[name][condition]["long_inversions"] for name in GROUPS}
              for condition in ("obs_005", "obs_010")}
    moderate = counts["obs_005"]
    checks = {
        "clean_retention_vs_rate_only": min(retention.values()) >= protocol["minimum_clean_retention_vs_rate_only"],
        "both_clean_pitch_metrics_lower_in_every_seed": all(
            row["paired_episodes"] > 0 and all(row["candidate"][m] < row["reference"][m] for m in PITCH_METRICS)
            for row in pitch
        ),
        "obs_005_fewer_than_both_rate_only_branches": moderate[BOTH_NOISY] < min(moderate[RATE], moderate[RATE_NOISY]),
        "obs_005_at_most_parent": moderate[BOTH_NOISY] <= moderate[ANCHOR],
        "obs_010_at_most_clean_rate_only": counts["obs_010"][BOTH_NOISY] <= counts["obs_010"][RATE],
    }
    report.update({"checks": checks, "qualifies": all(checks.values()), "inversion_counts": counts,
                   "clean_retention_vs_rate_only": retention, "protocol": protocol, "raw_evaluation_sha256": raw})
    report["paired_prolonged_inversions"] = {
        condition: {
            f"{b}_vs_{a}": confirm.paired_inversions(
                target, a, b, condition=condition,
                episode_start=options["episode_start"], episode_count=options["episode_count"],
            ) for a, b in PAIRS
        } for condition in counts
    }
    write_json(target / SUMMARY_NAME, report)
    print(f"Wrote {target / SUMMARY_NAME}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("reference", type=Path)
    setup.add_argument("validated_parents", type=Path)
    setup.add_argument("output", type=Path)
    for command in ("train", "evaluate", "summarize"):
        worker = commands.add_parser(command)
        worker.add_argument("output", type=Path)
        if command != "summarize":
            worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
            worker.add_argument("group", choices=BRANCHES)
        if command != "train":
            worker.add_argument("--phase", choices=PHASES, default="screen")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.reference, args.validated_parents, args.output)
        return
    protocol = read_json(args.output / "protocol.json")
    if protocol["runtime"] != runtime():
        raise ValueError("Source or runtime differs from the frozen protocol")
    if args.command == "train":
        parent, _, _ = model_for(args.output, protocol, ANCHOR, args.seed)
        if digest(parent.with_name("final_replay_buffer.pkl")) != protocol["anchors"][args.seed]["replay_sha256"]:
            raise ValueError("Parent replay differs from the frozen hash")
        train(training_args(args.output, protocol, args.group, args.seed))
        return
    if args.phase == "holdout" and not read_json(args.output / "screen" / SUMMARY_NAME)["qualifies"]:
        raise ValueError("The screening result did not meet the holdout criteria")
    if args.command == "evaluate":
        evaluate(args.output, protocol, args.phase, args.group, args.seed)
    else:
        finish(args.output, protocol, args.phase)


if __name__ == "__main__":
    main()
