"""Estimate paired rollout differences conditional on the three frozen training seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from trajectory_metrics import DT


METRICS = ("return", "forward_reward", "control_cost", "mean_x_velocity", "upright_forward_fraction")
BOOTSTRAP_DRAWS = 10_000


def episodes(summary, report, group, seed, condition, episode_ids):
    name = f"{group}-seed{seed}-{condition}"
    path = summary.parent / "evaluation" / f"{name}.json"
    source = json.loads(path.read_text())
    expected = report["groups"][group][condition]["seeds"][seed]["model_sha256"]
    rows = source["episodes"]
    if source["model_sha256"] != expected or [row["episode_seed"] for row in rows] != episode_ids:
        raise ValueError(f"Unpaired rollout records: {path}")
    return np.asarray([
        [*(row[key] for key in METRICS),
         row["upside_down_fraction"] * row["episode_length"] * DT,
         float(row["upside_down_fraction"] > .1)]
        for row in rows
    ])


def compare(summary, reference, candidate, condition):
    report = json.loads(summary.read_text())
    start, end = report["episode_seed_range"]
    episode_ids = list(range(start, end + 1))
    seeds = [row["training_seed"] for row in report["groups"][reference][condition]["seeds"]]
    ref, new = (
        np.asarray([episodes(summary, report, group, seed, condition, episode_ids) for seed in seeds])
        for group in (reference, candidate)
    )
    deltas = new - ref
    # Episode IDs cross all training seeds. Resample a shared ID across the entire seed panel.
    by_episode = deltas.mean(axis=0)
    random = np.random.default_rng(456_021)
    indices = random.integers(len(episode_ids), size=(BOOTSTRAP_DRAWS, len(episode_ids)))
    quantiles = np.quantile(by_episode[indices].mean(axis=1), [.025, .975], axis=0).T
    paired_mean = deltas.mean(axis=(0, 1))
    return {
        "condition": condition, "reference": reference, "candidate": candidate,
        "episode_seed_range": [start, end], "training_seeds": seeds,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_scope": "evaluation episode IDs, conditional on these trained policies",
        "effects": {
            metric: {
                "candidate_minus_reference": float(paired_mean[i]),
                "paired_episode_percentile_95_interval": quantiles[i].tolist(),
                "mean_by_training_seed": deltas[:, :, i].mean(axis=1).tolist(),
            } for i, metric in enumerate((*METRICS, "inverted_seconds", "prolonged_inversion_fraction"))
        },
        "inversion_discordant_cases": {
            "reference_only": int(np.sum(deltas[:, :, -1] < 0)),
            "candidate_only": int(np.sum(deltas[:, :, -1] > 0)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--condition", default="obs_005")
    args = parser.parse_args()
    print(json.dumps(compare(args.summary, args.reference, args.candidate, args.condition),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
