"""Diagnostic benchmark with a noise-free height channel and noisy remaining observations."""

import argparse
from pathlib import Path
from statistics import mean

from continuation_curve import TRAINING_SEEDS, digest, read_json, write_json
from diagnose_observation_noise import MaskedGaussianObservationNoise
from evaluate import evaluate_checkpoint
from height_observer_study import PARENT, RATE, load_model


ORACLE = "pitch_rate_505k_height_noise_oracle"
CONDITIONS = ("obs_005", "obs_010")


def benchmark(summary, output, seed):
    report = read_json(summary)
    start, end = report["episode_seed_range"]
    model = load_model(report["protocol"], RATE, seed)
    for condition in CONDITIONS:
        reset, std = report["conditions"][condition]
        evaluate_checkpoint(
            output, ORACLE, seed, model, episode_start=start, episode_count=end - start + 1,
            conditions={condition: [reset, 0.]},
            wrap_env=lambda env: MaskedGaussianObservationNoise(env, std, "except_height"),
        )


def finish(summary, output):
    report = read_json(summary)
    start, end = report["episode_seed_range"]
    episodes = list(range(start, end + 1))
    compare = {}
    for condition in CONDITIONS:
        rows = []
        for seed in TRAINING_SEEDS:
            path = output / "evaluation" / f"{ORACLE}-seed{seed}-{condition}.json"
            raw = read_json(path)
            source = summary.parent / "evaluation" / f"{RATE}-seed{seed}-{condition}.json"
            full = read_json(source)
            file_base = source.stem
            seed_data = report["groups"][RATE][condition]["seeds"][seed]
            if (digest(source) != report["raw_evaluation_sha256"][file_base]["episodes_sha256"]
                    or raw["model_sha256"] != full["model_sha256"]
                    or raw["model_sha256"] != seed_data["model_sha256"]
                    or any([row["episode_seed"] for row in values["episodes"]] != episodes for values in (raw, full))):
                raise ValueError(f"Unpaired source or diagnostic rollouts: {source}")
            seeded = {
                "training_seed": seed, "full_noise": seed_data,
                "height_noise_removed": {
                    metric: mean(row[metric] for row in raw["episodes"])
                    for metric in ("return", "forward_reward", "control_cost", "mean_x_velocity",
                                   "upright_forward_fraction")
                },
                "episodes_sha256": digest(path), "traces_sha256": digest(path.with_suffix(".npz")),
            }
            failures, oracle_failures = (
                [row["upside_down_fraction"] > .1 for row in values["episodes"]] for values in (full, raw)
            )
            seeded["height_noise_removed"]["long_inversions"] = sum(oracle_failures)
            seeded["paired_inversions"] = {
                "full_noise_only": sum(a and not b for a, b in zip(failures, oracle_failures, strict=True)),
                "height_noise_removed_only": sum(b and not a for a, b in zip(failures, oracle_failures, strict=True)),
            }
            rows.append(seeded)
        compare[condition] = {
            "per_seed": rows, "reference_parent_inversions": report["groups"][PARENT][condition]["long_inversions"],
            "full_noise_inversions": sum(row["full_noise"]["long_inversions"] for row in rows),
            "height_noise_removed_inversions": sum(row["height_noise_removed"]["long_inversions"] for row in rows),
            "mean_return_change": mean(row["height_noise_removed"]["return"] - row["full_noise"]["return"] for row in rows),
            "mean_forward_reward_change": mean(
                row["height_noise_removed"]["forward_reward"] - row["full_noise"]["forward_reward"] for row in rows
            ),
            "mean_control_cost_change": mean(
                row["height_noise_removed"]["control_cost"] - row["full_noise"]["control_cost"] for row in rows
            ),
        }
    target = output / "height_noise_oracle_summary.json"
    write_json(target, {
        "source_summary": str(summary.absolute()), "source_sha256": digest(summary),
        "diagnostic": "all original Gaussian draws retained except the height coordinate",
        "episode_seed_range": [start, end], "conditions": compare,
    })
    print(f"Wrote {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, choices=TRAINING_SEEDS)
    args = parser.parse_args()
    if args.seed is None:
        finish(args.summary, args.output)
    else:
        benchmark(args.summary, args.output, args.seed)


if __name__ == "__main__":
    main()
