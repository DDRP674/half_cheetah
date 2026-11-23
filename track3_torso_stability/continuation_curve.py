"""Replay the saved HalfCheetah continuation checkpoints on paired CPU episodes."""

import argparse
import hashlib
from importlib.metadata import version
import json
import sys
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

import confirm
import evaluate
import train
import trajectory_metrics
from baseline import baseline_core


PARENT_GROUP = "parent_500k"
BRANCHES = ("control", "pitch_rate_only")
TRAINING_SEEDS = (0, 1, 2)
STEPS = tuple(range(505_000, 526_000, 5_000))
EPISODE_START, EPISODE_COUNT = 505_000, 30
HOLDOUT_START, HOLDOUT_COUNT = 505_100, 60
CONDITIONS = {key: list(evaluate.CONDITIONS[key]) for key in ("clean", "obs_005")}
PITCH_METRICS = ("pitch_abs_p90_deg", "pitch_abs_change_deg_s")
RETENTION_METRICS = ("return", "mean_x_velocity")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def environment():
    sources = (Path(__file__), *(Path(module.__file__) for module in
               (confirm, evaluate, train, trajectory_metrics, baseline_core)))
    return {
        "device": "cpu",
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in
                     ("gymnasium", "mujoco", "numpy", "stable-baselines3", "torch")},
        "source_sha256": {path.name: digest(path) for path in sources},
    }


def checkpoint(path, seed, step, kind):
    with ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
    updates = step - (101 if kind == "periodic" else 100)
    if data["num_timesteps"] != step or data["_n_updates"] != updates:
        raise ValueError(f"Unexpected step or optimizer update count in {path}")
    return {"seed": seed, "path": str(path.absolute()), "sha256": digest(path),
            "step": step, "kind": kind, "optimizer_updates": updates}


def comparisons():
    points = [(step, "periodic") for step in STEPS] + [(STEPS[-1], "final")]
    return [
        {"step": step, "kind": kind,
         **{branch: f"{branch}_{step // 1000}k_{kind}" for branch in BRANCHES}}
        for step, kind in points
    ]


def prepare(args):
    hashes = confirm.previous_hashes(args.ablation_root, args.pilot_summary)
    previous = read_json(args.previous_summary)
    if previous["episode_seed_range"][1] >= EPISODE_START:
        raise ValueError("The prior confirmation episode range overlaps or follows this sweep")
    for group, digests in hashes.items():
        previous_hashes = [row["model_sha256"] for row in previous["groups"][group]["clean"]["seeds"]]
        if digests != previous_hashes:
            raise ValueError(f"Earlier evaluations disagree on model hashes for {group}")

    points = comparisons()
    groups = {PARENT_GROUP: [], **{point[branch]: [] for point in points for branch in BRANCHES}}
    for seed in TRAINING_SEEDS:
        path, _, step = evaluate.models(args.reference, args.ablation_root, "parent", seed)
        parent = checkpoint(path, seed, step, "parent")
        if parent["sha256"] != hashes["parent"][seed]:
            raise ValueError(f"Parent differs from the prior evaluation for seed {seed}")
        groups[PARENT_GROUP].append(parent)
        for branch in BRANCHES:
            root = args.ablation_root / "training" / branch / f"seed_{seed}"
            receipt = read_json(root / "completion.json")
            rate, inversion = train.METHOD_COSTS[branch]
            expected = {
                "method": branch, "training_seed": seed, "interaction_seed": 61_000 + seed,
                "parent_group": train.PARENT, "parent_start_step": train.START_STEP,
                "parent_model_sha256": parent["sha256"], "fine_tune_steps": STEPS[-1] - train.START_STEP,
                "learning_rate": train.LEARNING_RATE, "replay_history_steps": train.RETAINED_STEPS,
                "pitch_rate_cost": rate, "extra_inversion_cost": inversion,
                "pitch_rate_cap_rad_s": train.MAX_ABS_RATE,
                "model_sha256": hashes[branch][seed],
            }
            if any(receipt[key] != value for key, value in expected.items()):
                raise ValueError(f"Unexpected training provenance in {root / 'completion.json'}")
            for point in points:
                step, kind = point["step"], point["kind"]
                path = (root / "final_model.zip" if kind == "final"
                        else root / "checkpoints" / f"rl_model_{step}_steps.zip")
                model = checkpoint(path, seed, step, kind)
                if kind == "final" and model["sha256"] != receipt["model_sha256"]:
                    raise ValueError(f"Final checkpoint differs from its completion receipt: {path}")
                groups[point[branch]].append(model)
    save_protocol(args.output, points, groups, EPISODE_START, EPISODE_COUNT)


def save_protocol(output, points, groups, start, count):
    protocol = {
        "environment": environment(),
        "episode_start": start, "episode_count": count, "conditions": CONDITIONS,
        "comparisons": points, "groups": groups,
        "selection_rule": {
            "minimum_clean_return_and_speed_ratio_vs_control": confirm.CLEAN_RETENTION_MIN,
            "clean_matched_speed_pitch_metrics_lower_vs_control_for_each_seed": list(PITCH_METRICS),
            "noisy_prolonged_inversions": "at most parent total and fewer than same-step control",
            "tie_break": "earliest saved checkpoint by optimizer update count",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    target = output / "protocol.json"
    if target.exists() and read_json(target) != protocol:
        raise ValueError(f"Cannot change an existing protocol: {target}")
    write_json(target, protocol)


def prepare_holdout(args):
    sweep = read_json(args.sweep / "continuation_curve_summary.json")
    selected = sweep["selected_checkpoint"]
    if selected is None:
        raise ValueError("No checkpoint qualified for independent holdout evaluation")
    protocol = read_json(args.sweep / "protocol.json")
    if protocol["episode_start"] != EPISODE_START or protocol["episode_count"] != EPISODE_COUNT:
        raise ValueError("Expected the discovery protocol for holdout selection")
    if selected not in protocol["comparisons"]:
        raise ValueError("The selected checkpoint is absent from the discovery protocol")
    groups = {group: protocol["groups"][group]
              for group in (PARENT_GROUP, *(selected[branch] for branch in BRANCHES))}
    save_protocol(args.output, [selected], groups, HOLDOUT_START, HOLDOUT_COUNT)


def load_protocol(output):
    protocol = read_json(output / "protocol.json")
    if protocol["environment"] != environment():
        raise ValueError("Evaluation source or runtime differs from the frozen protocol")
    options = {key: protocol[key] for key in ("episode_start", "episode_count", "conditions")}
    return protocol, options


def run_worker(args, protocol, options):
    groups = [point[args.branch] for point in protocol["comparisons"]]
    if args.branch == "control":
        groups.insert(0, PARENT_GROUP)
    for group in groups:
        model = protocol["groups"][group][args.seed]
        path = Path(model["path"])
        if digest(path) != model["sha256"]:
            raise ValueError(f"Checkpoint changed after the protocol was frozen: {path}")
        evaluate.evaluate_checkpoint(args.output, group, args.seed,
                                     (path, model["sha256"], model["step"]), **options)


def evaluate_point(report, point):
    groups = report["groups"]
    control = groups[point["control"]]
    rate = groups[point["pitch_rate_only"]]
    parent = groups[PARENT_GROUP]
    pair = f"{point['pitch_rate_only']}_vs_{point['control']}"
    matched = [row[pair] for row in report["matched_speed"]["clean"]]
    retention = {key: rate["clean"]["mean"][key] / control["clean"]["mean"][key]
                 for key in RETENTION_METRICS}
    pitch_lower = all(
        row["paired_episodes"] > 0 and all(
            row["candidate"][key] < row["reference"][key] for key in PITCH_METRICS
        ) for row in matched
    )
    inversions = {group: cell["obs_005"]["long_inversions"]
                  for group, cell in (("parent", parent), ("control", control), ("pitch_rate_only", rate))}
    checks = {
        "retains_clean_return_and_speed": min(retention.values()) >= confirm.CLEAN_RETENTION_MIN,
        "both_clean_pitch_metrics_lower_in_every_seed": pitch_lower,
        "no_more_noisy_inversions_than_parent": inversions["pitch_rate_only"] <= inversions["parent"],
        "fewer_noisy_inversions_than_control": inversions["pitch_rate_only"] < inversions["control"],
    }
    matched_pitch = {
        key: {side: mean(row[side][key] for row in matched) for side in ("reference", "candidate")}
        for key in (*PITCH_METRICS, "mean_speed_m_s")
    } if all(row["paired_episodes"] > 0 for row in matched) else None
    return {**point, "clean_retention_vs_control": retention, "clean_matched_speed_means": matched_pitch,
            "noisy_prolonged_inversions": inversions, "checks": checks, "qualifies": all(checks.values())}


def finish(output, protocol, options):
    groups = protocol["groups"]
    pairs = [(reference, point["pitch_rate_only"]) for point in protocol["comparisons"]
             for reference in (point["control"], PARENT_GROUP)]
    raw = {}
    for group, models in groups.items():
        for model in models:
            if digest(Path(model["path"])) != model["sha256"]:
                raise ValueError(f"Checkpoint changed during evaluation: {model['path']}")
            for condition in options["conditions"]:
                name = f"{group}-seed{model['seed']}-{condition}"
                record = output / "evaluation" / f"{name}.json"
                traces = record.with_suffix(".npz")
                evaluated = read_json(record)
                if evaluated["model_sha256"] != model["sha256"] or any(
                    row["checkpoint_step"] != model["step"] or row["condition"] != condition
                    or row["episode_length"] != 1000 for row in evaluated["episodes"]
                ):
                    raise ValueError(f"Rollout provenance differs from the protocol: {record}")
                with np.load(traces) as archive:
                    if archive["traces"].shape != (options["episode_count"], 1000, 4):
                        raise ValueError(f"Unexpected rollout trace shape: {traces}")
                raw[name] = {"episodes_sha256": digest(record), "traces_sha256": digest(traces)}
    report = evaluate.summarize(output, groups=groups, pairs=pairs, **options)
    report["paired_prolonged_inversions"] = {
        f"{candidate}_vs_{reference}": confirm.paired_inversions(
            output, reference, candidate,
            episode_start=options["episode_start"], episode_count=options["episode_count"],
        ) for reference, candidate in pairs
    }
    report["curve"] = [evaluate_point(report, point) for point in protocol["comparisons"]]
    report["selected_checkpoint"] = next(
        (point for point, result in zip(protocol["comparisons"], report["curve"], strict=True)
         if result["qualifies"]), None,
    )
    report["raw_evaluation_sha256"] = raw
    report["protocol"] = protocol
    write_json(output / "continuation_curve_summary.json", report)
    print(f"Wrote {output / 'continuation_curve_summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare", help="Freeze the model grid and discovery episodes")
    setup.add_argument("reference", type=Path)
    setup.add_argument("ablation_root", type=Path)
    setup.add_argument("pilot_summary", type=Path)
    setup.add_argument("previous_summary", type=Path)
    setup.add_argument("output", type=Path)
    holdout = commands.add_parser("prepare-holdout", help="Freeze fresh episodes for the selected checkpoint")
    holdout.add_argument("sweep", type=Path)
    holdout.add_argument("output", type=Path)
    worker = commands.add_parser("evaluate", help="Run one seed and branch on CPU")
    worker.add_argument("output", type=Path)
    worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
    worker.add_argument("branch", choices=BRANCHES)
    summary = commands.add_parser("summarize", help="Verify and summarize the completed rollouts")
    summary.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "prepare-holdout":
        prepare_holdout(args)
    else:
        protocol, options = load_protocol(args.output)
        if args.command == "evaluate":
            run_worker(args, protocol, options)
        else:
            finish(args.output, protocol, options)


if __name__ == "__main__":
    main()
