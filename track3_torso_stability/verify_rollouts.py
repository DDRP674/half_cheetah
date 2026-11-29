"""Verify frozen rollout hashes and recompute core metrics from the traces."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(summary, evaluation):
    report = json.loads(summary.read_text())
    start, end = report["episode_seed_range"]
    episode_ids = list(range(start, end + 1))
    receipts = report["raw_evaluation_sha256"]
    verified = set()
    for group, conditions in report["groups"].items():
        for condition, cell in conditions.items():
            inversions = 0
            for seed in cell["seeds"]:
                name = f"{group}-seed{seed['training_seed']}-{condition}"
                entries = evaluation / f"{name}.json"
                traces_path = entries.with_suffix(".npz")
                expected = receipts[name]
                if digest(entries) != expected["episodes_sha256"] or digest(traces_path) != expected["traces_sha256"]:
                    raise ValueError(f"Raw file hashes differ from the summary: {name}")
                raw = json.loads(entries.read_text())
                rows = raw["episodes"]
                if raw["model_sha256"] != seed["model_sha256"] or [r["episode_seed"] for r in rows] != episode_ids:
                    raise ValueError(f"Unexpected episode seeds or model hash: {name}")
                with np.load(traces_path) as data:
                    traces = data["traces"]
                if traces.shape != (len(episode_ids), 1000, 4):
                    raise ValueError(f"Unexpected trace size: {name}")
                if not (np.isfinite(traces[:, :, :3]).all() and np.isnan(traces[:, 0, 3]).all()
                        and np.isfinite(traces[:, 1:, 3]).all()):
                    raise ValueError(f"Unexpected missing values in traces: {name}")
                speed = traces[:, :, 0].mean(axis=1)
                inverted = (np.cos(traces[:, :, 2]) < 0).mean(axis=1)
                control = np.array([r["forward_reward"] - r["control_cost"] for r in rows])
                scores = np.array([r["return"] for r in rows])
                if not np.allclose(speed, [r["mean_x_velocity"] for r in rows], rtol=1e-12, atol=1e-12):
                    raise ValueError(f"Speed differs from the step averages: {name}")
                if not np.array_equal(inverted, [r["upside_down_fraction"] for r in rows]):
                    raise ValueError(f"Inversion fraction differs from the recorded pitch: {name}")
                if not np.allclose(scores, control, rtol=0., atol=1e-8):
                    raise ValueError(f"Original reward does not equal forward reward less control cost: {name}")
                long_inversions = int((inverted > .1).sum())
                if (long_inversions != seed["long_inversions"] or not np.isclose(speed.mean(), seed["mean_x_velocity"])
                        or not np.isclose(scores.mean(), seed["return"])):
                    raise ValueError(f"Seed-level summary differs from the raw episode data: {name}")
                inversions += long_inversions
                verified.add(name)
            if inversions != cell["long_inversions"]:
                raise ValueError(f"Group inversion count differs from the raw episodes: {group} / {condition}")
    if verified != receipts.keys():
        raise ValueError("The raw file manifest does not match the summary's groups and conditions")
    return len(verified) * len(episode_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--evaluation", type=Path, help="Defaults to the evaluation/ directory beside the summary")
    args = parser.parse_args()
    total = verify(args.summary, args.evaluation or args.summary.parent / "evaluation")
    print(f"Verified {total} trajectories, model and raw hashes, and the original task reward.")


if __name__ == "__main__":
    main()
