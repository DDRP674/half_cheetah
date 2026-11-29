"""Compare training-only actor observation noise on paired HalfCheetah continuations."""

import argparse
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import actor_observation_noise
import confirm
from continuation_curve import TRAINING_SEEDS, checkpoint, digest, environment, read_json, write_json
from evaluate import evaluate_checkpoint, summarize
from train import ACTOR_NOISE_FRACTION, LEARNING_RATE, METHOD_COSTS, PARENT, RETAINED_STEPS, parent_run, train


ANCHOR = "parent"
CONTROL = "control"
RATE = "pitch_rate_only"
AUGMENTED = "pitch_rate_actor_noise"
BRANCHES = (CONTROL, RATE, AUGMENTED)
GROUPS = (ANCHOR, *BRANCHES)
PAIRS = ((CONTROL, RATE), (CONTROL, AUGMENTED), (RATE, AUGMENTED), (ANCHOR, AUGMENTED))
STEPS = 5_000
NOISE_STD = .05
EPISODE_START, EPISODE_COUNT = 506_000, 40
HOLDOUT_START, HOLDOUT_COUNT = 506_100, 60
CONDITIONS = {"clean": [.1, 0.], "obs_005": [.1, .05], "obs_010": [.1, .10]}
PITCH_METRICS = ("pitch_abs_p90_deg", "pitch_abs_change_deg_s")
RETENTION_METRICS = ("return", "mean_x_velocity")


def runtime():
    receipt = environment()
    for path in (Path(__file__), Path(actor_observation_noise.__file__)):
        receipt["source_sha256"][path.name] = digest(path)
    return receipt


def prepare(reference, previous, output):
    previous = read_json(previous)
    if previous["episode_seed_range"][1] >= EPISODE_START:
        raise ValueError("Expected a disjoint earlier evaluation")
    anchors = [
        checkpoint(parent_run(reference, seed) / "models" / "final_model.zip", seed, 500_000, "parent")
        for seed in TRAINING_SEEDS
    ]
    old_anchors = previous["protocol"]["groups"]["parent_500k"]
    if [model["sha256"] for model in anchors] != [model["sha256"] for model in old_anchors]:
        raise ValueError("The parent model hashes differ from the 505k posture study")
    for model in anchors:
        replay = Path(model["path"]).with_name("final_replay_buffer.pkl")
        model["replay_sha256"] = digest(replay)
    protocol = {
        "reference": str(reference.absolute()), "runtime": runtime(), "parent_group": PARENT,
        "anchors": anchors, "fine_tune_steps": STEPS, "training_seeds": list(TRAINING_SEEDS),
        "treatment": {"actor_observation_noise_std": NOISE_STD, "fraction": ACTOR_NOISE_FRACTION},
        "screen": {"episode_start": EPISODE_START, "episode_count": EPISODE_COUNT, "conditions": CONDITIONS},
        "holdout": {"episode_start": HOLDOUT_START, "episode_count": HOLDOUT_COUNT, "conditions": CONDITIONS},
        "minimum_clean_return_and_speed_vs_rate_only": confirm.CLEAN_RETENTION_MIN,
        "clean_matched_speed_pitch_metrics_lower_than_control_in_each_seed": list(PITCH_METRICS),
        "noisy_inversions": "at sigma=.05 fewer than rate-only and at most the 500k anchor",
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError(f"Cannot change an existing protocol: {path}")
    write_json(path, protocol)


def train_options(branch, seed, output, protocol):
    method = CONTROL if branch == CONTROL else RATE
    return SimpleNamespace(reference=Path(protocol["reference"]), output=output / "models" / branch,
                           method=method, seed=seed, steps=protocol["fine_tune_steps"], device="cpu",
                           actor_observation_noise_std=NOISE_STD if branch == AUGMENTED else 0.0)


def anchor_model(protocol, seed):
    model = protocol["anchors"][seed]
    if digest(Path(model["path"])) != model["sha256"]:
        raise ValueError(f"Parent changed after protocol freeze for seed {seed}")
    return model


def branch_model(branch, seed, output, protocol):
    anchor = anchor_model(protocol, seed)
    args = train_options(branch, seed, output, protocol)
    folder = args.output / "training" / args.method / f"seed_{seed}"
    receipt = read_json(folder / "completion.json")
    rate_cost, inversion_cost = METHOD_COSTS[args.method]
    expected = {
        "parent_model_sha256": anchor["sha256"], "training_seed": seed,
        "method": args.method, "fine_tune_steps": args.steps, "interaction_seed": 61_000 + seed,
        "pitch_rate_cost": rate_cost, "extra_inversion_cost": inversion_cost,
        "learning_rate": LEARNING_RATE, "replay_history_steps": RETAINED_STEPS,
    }
    augmentation = {"std": args.actor_observation_noise_std, "fraction": ACTOR_NOISE_FRACTION,
                    "seed": 71_000 + seed} if branch == AUGMENTED else None
    if any(receipt[key] != value for key, value in expected.items()) or (
        receipt.get("actor_observation_noise") != augmentation
    ):
        raise ValueError(f"Training provenance differs from the protocol: {folder}")
    model = checkpoint(folder / "final_model.zip", seed, anchor["step"] + args.steps, "final")
    if model["sha256"] != receipt["model_sha256"]:
        raise ValueError(f"Training receipt does not match checkpoint: {folder}")
    return model


def eval_group(output, group, seed, model, phase, protocol):
    eval_root = output / phase
    evaluate_checkpoint(eval_root, group, seed, (Path(model["path"]), model["sha256"], model["step"]),
                        **protocol[phase])


def summarize_study(output, phase, protocol):
    eval_root = output / phase
    traces = {}
    for group in GROUPS:
        for seed in TRAINING_SEEDS:
            model = (anchor_model(protocol, seed) if group == ANCHOR
                     else branch_model(group, seed, output, protocol))
            for condition in protocol[phase]["conditions"]:
                name = f"{group}-seed{seed}-{condition}"
                measurement = eval_root / "evaluation" / f"{name}.json"
                data = read_json(measurement)
                if data["model_sha256"] != model["sha256"] or any(
                    row["condition"] != condition or row["checkpoint_step"] != model["step"]
                    or row["episode_length"] != 1000 for row in data["episodes"]
                ):
                    raise ValueError(f"Unexpected rollout provenance: {measurement}")
                traces[name] = {"episodes_sha256": digest(measurement),
                                "traces_sha256": digest(measurement.with_suffix(".npz"))}
    report = summarize(eval_root, groups=GROUPS, pairs=PAIRS, **protocol[phase])
    groups = report["groups"]
    holdout_options = {key: value for key, value in protocol[phase].items() if key != "conditions"}
    report["paired_prolonged_inversions"] = {
        f"{candidate}_vs_{reference}": confirm.paired_inversions(
            eval_root, reference, candidate, **holdout_options,
        ) for reference, candidate in PAIRS
    }
    matched = [row[f"{AUGMENTED}_vs_{CONTROL}"] for row in report["matched_speed"]["clean"]]
    clean_retention = {key: groups[AUGMENTED]["clean"]["mean"][key] / groups[RATE]["clean"]["mean"][key]
                       for key in RETENTION_METRICS}
    noisy = {group: groups[group]["obs_005"]["long_inversions"] for group in GROUPS}
    checks = {
        "retains_clean_return_and_speed_vs_rate_only": min(clean_retention.values()) >=
        protocol["minimum_clean_return_and_speed_vs_rate_only"],
        "both_clean_pitch_metrics_lower_than_control_in_every_seed": all(
            row["paired_episodes"] > 0 and all(
                row["candidate"][key] < row["reference"][key] for key in PITCH_METRICS
            ) for row in matched
        ),
        "no_more_noisy_inversions_than_parent": noisy[AUGMENTED] <= noisy[ANCHOR],
        "fewer_noisy_inversions_than_rate_only": noisy[AUGMENTED] < noisy[RATE],
    }
    report["clean_retention_vs_rate_only"] = clean_retention
    report["clean_upright_speed_matched_means_vs_control"] = {
        key: {side: mean(row[side][key] for row in matched) for side in ("reference", "candidate")}
        for key in (*PITCH_METRICS, "mean_speed_m_s")
    } if all(row["paired_episodes"] > 0 for row in matched) else None
    report["checks"] = checks
    report["qualifies"] = all(checks.values())
    report["raw_evaluation_sha256"] = traces
    report["protocol"] = protocol
    final = eval_root / "actor_noise_summary.json"
    write_json(final, report)
    print(f"Wrote {final}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("reference", type=Path)
    setup.add_argument("previous", type=Path)
    setup.add_argument("output", type=Path)
    for command in ("train", "evaluate", "summarize"):
        worker = commands.add_parser(command)
        worker.add_argument("output", type=Path)
        if command != "summarize":
            worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
            worker.add_argument("branch", choices=BRANCHES)
        if command != "train":
            worker.add_argument("--phase", choices=("screen", "holdout"), default="screen")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.reference, args.previous, args.output)
        return
    protocol = read_json(args.output / "protocol.json")
    if protocol["runtime"] != runtime():
        raise ValueError("Source or runtime differs from the frozen protocol")
    if args.command == "train":
        anchor = anchor_model(protocol, args.seed)
        replay = Path(anchor["path"]).with_name("final_replay_buffer.pkl")
        if digest(replay) != anchor["replay_sha256"]:
            raise ValueError(f"Replay buffer changed after protocol freeze: {replay}")
        train(train_options(args.branch, args.seed, args.output, protocol))
        return
    if args.phase == "holdout" and not read_json(args.output / "screen" / "actor_noise_summary.json")["qualifies"]:
        raise ValueError("The screening result did not meet the holdout criteria")
    if args.command == "summarize":
        summarize_study(args.output, args.phase, protocol)
        return
    model = branch_model(args.branch, args.seed, args.output, protocol)
    eval_group(args.output, args.branch, args.seed, model, args.phase, protocol)
    if args.branch == CONTROL:
        eval_group(args.output, ANCHOR, args.seed, anchor_model(protocol, args.seed), args.phase, protocol)


if __name__ == "__main__":
    main()
