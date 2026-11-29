"""Confirm the simpler alternating-noise continuation on reserved episodes."""

import argparse
import hashlib
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

import confirm
import noise_exposure_study as exposure
from continuation_curve import TRAINING_SEEDS, digest, read_json, write_json
from evaluate import evaluate_checkpoint, summarize


ANCHOR, CONTROL, RATE, CANDIDATE = exposure.ANCHOR, exposure.CONTROL, exposure.RATE, exposure.RATE_NOISY
GROUPS = (ANCHOR, CONTROL, RATE, CANDIDATE)
PAIRS = ((CONTROL, CANDIDATE), (RATE, CANDIDATE), (ANCHOR, CANDIDATE))
SUMMARY = "noise_exposure_confirmation.json"


def runtime():
    info = exposure.runtime()
    path = Path(__file__)
    info["source_sha256"][path.name] = digest(path)
    return info


def assess(report, pitch_group=CANDIDATE):
    cells = report["groups"]
    retention = {
        metric: cells[CANDIDATE]["clean"]["mean"][metric] / cells[RATE]["clean"]["mean"][metric]
        for metric in exposure.RETENTION_METRICS
    }
    pitch = [row[f"{pitch_group}_vs_{CONTROL}"] for row in report["matched_speed"]["clean"]]
    counts = {condition: {group: cells[group][condition]["long_inversions"] for group in GROUPS}
              for condition in ("obs_005", "obs_010")}
    checks = {
        "clean_return_and_speed_retained": min(retention.values()) >= confirm.CLEAN_RETENTION_MIN,
        "both_clean_pitch_metrics_lower_than_control_in_every_seed": all(
            row["paired_episodes"] > 0 and all(
                row["candidate"][metric] < row["reference"][metric] for metric in exposure.PITCH_METRICS
            ) for row in pitch
        ),
        "obs_005_fewer_inversions_than_clean_rate": counts["obs_005"][CANDIDATE] < counts["obs_005"][RATE],
        "obs_005_no_more_inversions_than_parent": counts["obs_005"][CANDIDATE] <= counts["obs_005"][ANCHOR],
        "obs_010_no_more_inversions_than_clean_rate": counts["obs_010"][CANDIDATE] <= counts["obs_010"][RATE],
    }
    matched = {
        key: {side: mean(row[side][key] for row in pitch) for side in ("reference", "candidate")}
        for key in (*exposure.PITCH_METRICS, "mean_speed_m_s")
    } if all(row["paired_episodes"] > 0 for row in pitch) else None
    return {"checks": checks, "qualifies": all(checks.values()), "clean_retention_vs_clean_rate": retention,
            "noise_inversions": counts, "clean_speed_matched_means_vs_control": matched}


def prepare(study, output):
    original = read_json(study / "protocol.json")
    if exposure.runtime() != original["runtime"]:
        raise ValueError("The original study sources or runtime do not match")
    screen_path = study / "screen" / exposure.SUMMARY_NAME
    screen = read_json(screen_path)
    if original != screen["protocol"]:
        raise ValueError("The screening summary belongs to a different protocol")
    options = original["episodes"]["holdout"]
    if screen["episode_seed_range"][1] >= options["episode_start"]:
        raise ValueError("The reserved episodes overlap the screen")
    models = {group: [] for group in GROUPS}
    equivalent = []
    for seed in TRAINING_SEEDS:
        for group in GROUPS:
            path, sha256, step = exposure.model_for(study, original, group, seed)
            if sha256 != screen["groups"][group]["clean"]["seeds"][seed]["model_sha256"]:
                raise ValueError(f"Checkpoint differs from the screen: {group}, seed {seed}")
            models[group].append({"path": str(path.absolute()), "sha256": sha256, "step": step})
        combined, sha256, _ = exposure.model_for(study, original, exposure.BOTH_NOISY, seed)
        if sha256 != screen["groups"][exposure.BOTH_NOISY]["clean"]["seeds"][seed]["model_sha256"]:
            raise ValueError(f"Combined checkpoint differs from the screen: seed {seed}")
        with ZipFile(models[CANDIDATE][seed]["path"]) as simple, ZipFile(combined) as extra:
            policy = simple.read("policy.pth")
            if policy != extra.read("policy.pth"):
                raise ValueError(f"The two noisy branches have different policy parameters: seed {seed}")
        for condition in options["conditions"]:
            tapes = []
            for group in (CANDIDATE, exposure.BOTH_NOISY):
                name = f"{group}-seed{seed}-{condition}"
                path = screen_path.parent / "evaluation" / f"{name}.json"
                trace = path.with_suffix(".npz")
                expected = screen["raw_evaluation_sha256"][name]
                if digest(path) != expected["episodes_sha256"] or digest(trace) != expected["traces_sha256"]:
                    raise ValueError(f"Screen rollout files changed: {path}")
                with np.load(trace) as archive:
                    tapes.append(archive["traces"])
            a, b = (read_json(screen_path.parent / "evaluation" / f"{group}-seed{seed}-{condition}.json")
                    for group in (CANDIDATE, exposure.BOTH_NOISY))
            if a["episodes"] != b["episodes"] or not np.array_equal(*tapes, equal_nan=True):
                raise ValueError(f"The two noisy branches have different screen rollouts: seed {seed}, {condition}")
        equivalent.append({"seed": seed, "policy_sha256": hashlib.sha256(policy).hexdigest(),
                           "combined_checkpoint_sha256": sha256})
    screening = assess(screen, pitch_group=exposure.BOTH_NOISY)
    if not screening["qualifies"]:
        raise ValueError("The simpler branch did not meet the confirmation criteria on the screen")
    protocol = {
        "runtime": runtime(), "episodes": options, "models": models, "screening": screening,
        "source_screen_sha256": digest(screen_path), "equivalent_noisy_policies_on_screen": equivalent,
        "selection_rule": {
            "clean_return_and_speed_min_vs_clean_rate": confirm.CLEAN_RETENTION_MIN,
            "clean_matched_speed_pitch": "both metrics lower than the reward control in every seed",
            "obs_005_long_inversions": "fewer than the clean rate branch and no more than the parent",
            "obs_010_long_inversions": "no more than the clean rate branch",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError(f"Cannot change an existing protocol: {path}")
    write_json(path, protocol)


def model_for(protocol, group, seed):
    model = protocol["models"][group][seed]
    path = Path(model["path"])
    if digest(path) != model["sha256"]:
        raise ValueError(f"Checkpoint changed after confirmation freeze: {path}")
    return path, model["sha256"], model["step"]


def finish(output, protocol):
    options = protocol["episodes"]
    raw = {}
    for group in GROUPS:
        for seed in TRAINING_SEEDS:
            _, model_hash, step = model_for(protocol, group, seed)
            for condition in options["conditions"]:
                name = f"{group}-seed{seed}-{condition}"
                path = output / "evaluation" / f"{name}.json"
                entries = read_json(path)
                if entries["model_sha256"] != model_hash or any(
                    row["checkpoint_step"] != step or row["condition"] != condition
                    for row in entries["episodes"]
                ):
                    raise ValueError(f"Rollout provenance differs from the confirmation protocol: {path}")
                raw[name] = {"episodes_sha256": digest(path), "traces_sha256": digest(path.with_suffix(".npz"))}
    report = summarize(output, groups=GROUPS, pairs=PAIRS, **options)
    report.update(assess(report))
    report["paired_prolonged_inversions"] = {
        condition: {
            f"{b}_vs_{a}": confirm.paired_inversions(
                output, a, b, condition=condition,
                episode_start=options["episode_start"], episode_count=options["episode_count"],
            ) for a, b in PAIRS
        } for condition in ("obs_005", "obs_010")
    }
    report.update(protocol=protocol, raw_evaluation_sha256=raw)
    write_json(output / SUMMARY, report)
    print(f"Wrote {output / SUMMARY}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("study", type=Path)
    setup.add_argument("output", type=Path)
    for command in ("evaluate", "summarize"):
        worker = commands.add_parser(command)
        worker.add_argument("output", type=Path)
        if command == "evaluate":
            worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
            worker.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.study, args.output)
        return
    protocol = read_json(args.output / "protocol.json")
    if protocol["runtime"] != runtime():
        raise ValueError("Source or runtime differs from the confirmation protocol")
    if args.command == "evaluate":
        evaluate_checkpoint(args.output, args.group, args.seed, model_for(protocol, args.group, args.seed),
                            **protocol["episodes"])
    else:
        finish(args.output, protocol)


if __name__ == "__main__":
    main()
