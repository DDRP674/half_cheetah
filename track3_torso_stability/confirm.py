"""Evaluate frozen torso-cost checkpoints on a fresh, paired episode set."""

import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

from evaluate import CONDITIONS, evaluate, models, summarize


EPISODE_START = 504_000
EPISODE_COUNT = 60
GROUPS = ("parent", "control", "pitch_rate_only")
PAIRS = (("parent", "control"), ("parent", "pitch_rate_only"), ("control", "pitch_rate_only"))
EVAL_OPTIONS = {
    "episode_start": EPISODE_START,
    "episode_count": EPISODE_COUNT,
    "conditions": {condition: CONDITIONS[condition] for condition in ("clean", "obs_005")},
}
CLEAN_RETENTION_MIN = 0.98


def previous_hashes(ablation_root, pilot_summary):
    pilot = json.loads(pilot_summary.read_text())
    ablation = json.loads((ablation_root / "summary.json").read_text())
    assert pilot["episode_seed_range"][1] < EPISODE_START
    assert ablation["episode_seed_range"][1] < EPISODE_START
    return {
        group: [row["model_sha256"] for row in book["groups"][group]["clean"]["seeds"]]
        for group, book in zip(GROUPS, (pilot, ablation, ablation), strict=True)
    }


def paired_inversions(
    output, reference, candidate, *, episode_start=EPISODE_START, episode_count=EPISODE_COUNT, condition="obs_005",
):
    paired = []
    for seed in range(3):
        episodes = [
            json.loads((output / "evaluation" / f"{group}-seed{seed}-{condition}.json").read_text())["episodes"]
            for group in (reference, candidate)
        ]
        counts = {"training_seed": seed, "both_inverted": 0, "reference_only": 0,
                  "candidate_only": 0, "neither_inverted": 0}
        cases = {(True, True): "both_inverted", (True, False): "reference_only",
                 (False, True): "candidate_only", (False, False): "neither_inverted"}
        for offset, (a, b) in enumerate(zip(*episodes, strict=True)):
            assert a["episode_seed"] == b["episode_seed"] == episode_start + offset
            counts[cases[a["upside_down_fraction"] > .1, b["upside_down_fraction"] > .1]] += 1
        assert sum(counts[key] for key in cases.values()) == episode_count
        paired.append(counts)
    return paired


def finish(output, hashes):
    for group, seed, condition in itertools.product(GROUPS, range(3), EVAL_OPTIONS["conditions"]):
        row = json.loads((output / "evaluation" / f"{group}-seed{seed}-{condition}.json").read_text())
        assert row["model_sha256"] == hashes[group][seed]
        assert len(row["episodes"]) == EPISODE_COUNT
    report = summarize(output, groups=GROUPS, pairs=PAIRS, **EVAL_OPTIONS)
    control = report["groups"]["control"]
    rate = report["groups"]["pitch_rate_only"]
    clean_pairs = [row["pitch_rate_only_vs_control"] for row in report["matched_speed"]["clean"]]
    retention = {
        key: rate["clean"]["mean"][key] / control["clean"]["mean"][key]
        for key in ("return", "mean_x_velocity")
    }
    pitch_metrics = ("pitch_abs_p90_deg", "pitch_abs_change_deg_s")
    report["paired_prolonged_inversions"] = {
        f"{candidate}_vs_{reference}": paired_inversions(output, reference, candidate)
        for reference, candidate in PAIRS
    }
    report["confirmation_checks"] = {
        "clean_retention_min": CLEAN_RETENTION_MIN,
        "clean_retention_vs_control": retention,
        "both_clean_pitch_metrics_lower_in_every_seed": all(
            all(row["candidate"][key] < row["reference"][key] for key in pitch_metrics)
            for row in clean_pairs
        ),
        "fewer_noisy_prolonged_inversions_than_control":
            rate["obs_005"]["long_inversions"] < control["obs_005"]["long_inversions"],
    }
    final = output / "confirmation_summary.json"
    tmp = final.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("ablation_root", type=Path)
    parser.add_argument("pilot_summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, choices=range(3))
    args = parser.parse_args()
    hashes = previous_hashes(args.ablation_root, args.pilot_summary)
    if args.seed is None:
        finish(args.output, hashes)
        return
    for group in GROUPS:
        _, digest, _ = models(args.reference, args.ablation_root, group, args.seed)
        if digest != hashes[group][args.seed]:
            raise ValueError(f"Checkpoint differs from the original evaluation: {group}, seed {args.seed}")
        evaluate(SimpleNamespace(reference=args.reference, output=args.output, method=group, seed=args.seed),
                 model_root=args.ablation_root, **EVAL_OPTIONS)


if __name__ == "__main__":
    main()
