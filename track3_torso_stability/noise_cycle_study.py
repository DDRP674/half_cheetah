"""Compare fixed and cycled noise strengths in paired CPU continuations."""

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


PARENT, CONTROL, CLEAN, FIXED = exposure.ANCHOR, exposure.CONTROL, exposure.RATE, exposure.RATE_NOISY
CYCLE = "rate_cycled_noise"
GROUPS = (PARENT, CONTROL, CLEAN, FIXED, CYCLE)
PAIRS = ((CONTROL, FIXED), (CONTROL, CYCLE), (CLEAN, CYCLE), (FIXED, CYCLE), (PARENT, CYCLE))
LEVELS = (.05, .075, .10)
PHASES = {"screen": (516_000, 60), "holdout": (516_100, 60)}
SUMMARY = "noise_cycle_summary.json"


def runtime():
    info = environment()
    for path in (Path(__file__), Path(exposure.__file__)):
        info["source_sha256"][path.name] = digest(path)
    return info


def load_model(info):
    path = Path(info["path"])
    if digest(path) != info["sha256"]:
        raise ValueError(f"Checkpoint differs from its pinned hash: {path}")
    return path, info["sha256"], info["step"]


def prepare(exposure_root, confirmation, output):
    original = read_json(exposure_root / "protocol.json")
    result = read_json(confirmation)
    if result["episode_seed_range"][1] >= PHASES["screen"][0]:
        raise ValueError("The prior evaluation overlaps the new screen")
    if result["protocol"]["source_screen_sha256"] != digest(exposure_root / "screen" / exposure.SUMMARY_NAME):
        raise ValueError("The earlier screen and confirmation do not belong to the same study")
    models = result["protocol"]["models"]
    for group in GROUPS[:-1]:
        for seed in TRAINING_SEEDS:
            info = models[group][seed]
            load_model(info)
            if info["sha256"] != result["groups"][group]["clean"]["seeds"][seed]["model_sha256"]:
                raise ValueError(f"Reference checkpoint differs from confirmation: {group}, seed {seed}")
    for seed, parent in enumerate(original["anchors"]):
        if parent["sha256"] != models[PARENT][seed]["sha256"]:
            raise ValueError(f"Parent mismatch for training seed {seed}")
    protocol = {
        "runtime": runtime(), "reference": original["reference"], "parents": original["anchors"],
        "models": models, "source_confirmation_sha256": digest(confirmation),
        "fine_tune_steps": exposure.STEPS, "noise_cycle": list(LEVELS),
        "episodes": {phase: {"episode_start": start, "episode_count": count, "conditions": exposure.CONDITIONS}
                     for phase, (start, count) in PHASES.items()},
        "selection_rule": {
            "clean_return_and_speed_min_vs_fixed_and_clean_rate": confirm.CLEAN_RETENTION_MIN,
            "noisy_return_and_speed_min_vs_fixed_each_condition": confirm.CLEAN_RETENTION_MIN,
            "both_clean_pitch_metrics_lower_than_reward_control_in_each_seed": True,
            "inversions": "at most fixed-level in both noise conditions, fewer in at least one; "
                          "at most 500k parent under sigma=.05",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError(f"Cannot change the frozen protocol: {path}")
    write_json(path, protocol)


def train_candidate(output, protocol, seed):
    parent = protocol["parents"][seed]
    model, _, _ = load_model(parent)
    if digest(model.with_name("final_replay_buffer.pkl")) != parent["replay_sha256"]:
        raise ValueError(f"Replay buffer differs from the frozen source for seed {seed}")
    train.train(SimpleNamespace(
        reference=Path(protocol["reference"]), output=output / "model", method=CLEAN, seed=seed,
        steps=protocol["fine_tune_steps"], device="cpu", alternate_observation_noise_cycle=protocol["noise_cycle"],
    ))


def model_for(output, protocol, group, seed):
    if group != CYCLE:
        return load_model(protocol["models"][group][seed])
    folder = output / "model" / "training" / CLEAN / f"seed_{seed}"
    receipt = read_json(folder / "completion.json")
    recipe = {
        "training_seed": seed, "interaction_seed": 61_000 + seed, "method": CLEAN,
        "parent_model_sha256": protocol["parents"][seed]["sha256"], "parent_start_step": train.START_STEP,
        "fine_tune_steps": protocol["fine_tune_steps"], "learning_rate": train.LEARNING_RATE,
        "replay_history_steps": train.RETAINED_STEPS, "pitch_rate_cost": train.RATE_COST,
        "pitch_rate_cap_rad_s": train.MAX_ABS_RATE, "extra_inversion_cost": 0.,
        "alternating_observation_noise": {"std_cycle": protocol["noise_cycle"], "schedule": "clean_then_noisy"},
    }
    if any(receipt[key] != value for key, value in recipe.items()):
        raise ValueError(f"Training receipt differs from the cycle protocol: {folder}")
    with (folder / "train_monitor.csv").open() as stream:
        next(stream)
        rows = list(csv.DictReader(stream))
    levels = protocol["noise_cycle"]
    expected = [levels[(i // 2) % len(levels)] if i % 2 else 0.
                for i in range(protocol["fine_tune_steps"] // 1000)]
    if [(int(row["l"]), float(row["training_observation_noise_std"])) for row in rows] != [
        (1000, level) for level in expected
    ]:
        raise ValueError(f"Episode noise schedule differs from the cycle protocol: {folder}")
    info = checkpoint(folder / "final_model.zip", seed, train.START_STEP + protocol["fine_tune_steps"], "final")
    if info["sha256"] != receipt["model_sha256"]:
        raise ValueError(f"Final checkpoint differs from its completion receipt: {folder}")
    return Path(info["path"]), info["sha256"], info["step"]


def assess(report):
    groups = report["groups"]
    retention = {
        reference: {
            condition: {
                metric: groups[CYCLE][condition]["mean"][metric] / groups[reference][condition]["mean"][metric]
                for metric in exposure.RETENTION_METRICS
            } for condition in exposure.CONDITIONS
        } for reference in (CLEAN, FIXED)
    }
    counts = {
        condition: {group: groups[group][condition]["long_inversions"] for group in GROUPS}
        for condition in ("obs_005", "obs_010")
    }
    pitch = [row[f"{CYCLE}_vs_{CONTROL}"] for row in report["matched_speed"]["clean"]]
    have_pairs = all(row["paired_episodes"] > 0 for row in pitch)
    checks = {
        "clean_return_and_speed_retained": all(
            min(cells["clean"].values()) >= confirm.CLEAN_RETENTION_MIN for cells in retention.values()
        ),
        "noisy_return_and_speed_retained_vs_fixed": all(
            min(retention[FIXED][condition].values()) >= confirm.CLEAN_RETENTION_MIN for condition in counts
        ),
        "both_clean_pitch_metrics_lower_than_control_in_every_seed": have_pairs and all(
            row["candidate"][metric] < row["reference"][metric]
            for row in pitch for metric in exposure.PITCH_METRICS
        ),
        "obs_005_at_most_parent": counts["obs_005"][CYCLE] <= counts["obs_005"][PARENT],
        "no_more_inversions_than_fixed_under_both_noise_levels": all(cell[CYCLE] <= cell[FIXED] for cell in counts.values()),
        "fewer_inversions_than_fixed_under_at_least_one_noise_level": any(cell[CYCLE] < cell[FIXED] for cell in counts.values()),
    }
    matched = {
        key: {side: mean(row[side][key] for row in pitch) for side in ("reference", "candidate")}
        for key in (*exposure.PITCH_METRICS, "mean_speed_m_s")
    } if have_pairs else None
    return {"checks": checks, "qualifies": all(checks.values()), "retention": retention,
            "inversion_counts": counts, "clean_speed_matched_means_vs_control": matched}


def finish(output, protocol, phase):
    target = output / phase
    options = protocol["episodes"][phase]
    raw = {}
    for group in GROUPS:
        for seed in TRAINING_SEEDS:
            _, sha256, step = model_for(output, protocol, group, seed)
            for condition in options["conditions"]:
                name = f"{group}-seed{seed}-{condition}"
                path = target / "evaluation" / f"{name}.json"
                scored = read_json(path)
                if scored["model_sha256"] != sha256 or any(
                    row["checkpoint_step"] != step or row["condition"] != condition for row in scored["episodes"]
                ):
                    raise ValueError(f"Unexpected rollout provenance: {path}")
                raw[name] = {"episodes_sha256": digest(path), "traces_sha256": digest(path.with_suffix(".npz"))}
    report = summarize(target, groups=GROUPS, pairs=PAIRS, **options)
    report.update(assess(report))
    report["paired_prolonged_inversions"] = {
        condition: {
            f"{b}_vs_{a}": confirm.paired_inversions(
                target, a, b, condition=condition,
                episode_start=options["episode_start"], episode_count=options["episode_count"],
            ) for a, b in PAIRS
        } for condition in ("obs_005", "obs_010")
    }
    report.update(protocol=protocol, raw_evaluation_sha256=raw)
    write_json(target / SUMMARY, report)
    print(f"Wrote {target / SUMMARY}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("exposure_root", type=Path)
    setup.add_argument("confirmation", type=Path)
    setup.add_argument("output", type=Path)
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
        prepare(args.exposure_root, args.confirmation, args.output)
        return
    protocol = read_json(args.output / "protocol.json")
    if protocol["runtime"] != runtime():
        raise ValueError("Source or runtime differs from the frozen protocol")
    if args.command == "train":
        train_candidate(args.output, protocol, args.seed)
    else:
        if args.phase == "holdout" and not read_json(args.output / "screen" / SUMMARY)["qualifies"]:
            raise ValueError("The screening result did not meet the holdout criteria")
        if args.command == "evaluate":
            evaluate_checkpoint(args.output / args.phase, args.group, args.seed,
                                model_for(args.output, protocol, args.group, args.seed),
                                **protocol["episodes"][args.phase])
        else:
            finish(args.output, protocol, args.phase)


if __name__ == "__main__":
    main()
