"""Paired evaluation of the three Track 3 policies at 100k training steps."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from stable_baselines3 import SAC

from baseline.baseline_core import evaluate_policy_episodes, make_env


EPISODE_START = 502_000
EPISODE_COUNT = 30
STEP = 100_000
CONDITIONS = {
    "clean": (0.1, 0.0),
    "reset_02": (0.2, 0.0),
    "obs_005": (0.1, 0.05),
}
GROUPS = ("baseline", "smooth_0p3", "temporal_actor")


def model_path(reference, study, group, seed):
    if group == "temporal_actor":
        run = study / "results" / group / f"seed_{seed}" / "pilot-100k"
    else:
        run = reference / "results" / group / f"seed_{seed}" / f"main-rerun-seed-{seed}"
    return run / "checkpoints" / f"sac_step_{STEP:09d}.zip"


def evaluate(reference, study, group, seed):
    model_file = model_path(reference, study, group, seed)
    model = SAC.load(model_file, device="cpu")
    if model.num_timesteps != STEP or model._n_updates != STEP - 101:
        raise ValueError(f"Unexpected checkpoint timing: {model_file}, {model._n_updates} updates")
    destination = study / "evaluation"
    destination.mkdir(exist_ok=True)
    model_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
    for condition, (reset_noise, obs_noise) in CONDITIONS.items():
        episodes, steps = evaluate_policy_episodes(
            model,
            lambda: make_env(
                "HalfCheetah-v5", seed=EPISODE_START, reset_noise_scale=reset_noise,
                observation_noise_std=obs_noise,
            ),
            n_episodes=EPISODE_COUNT,
            seed_start=EPISODE_START,
            condition=condition,
            checkpoint_step=STEP,
        )
        pitch_by_episode = {
            seed_id: np.array([item["torso_pitch"] for item in rollout][100:])
            for seed_id, rollout in itertools.groupby(steps, key=lambda row: row["episode_seed"])
        }
        for row in episodes:
            assert row["episode_length"] == 1_000
            pitch = np.rad2deg((pitch_by_episode[row["episode_seed"]] + np.pi) % (2 * np.pi) - np.pi)
            row["pitch_abs_p90_deg"] = float(np.quantile(np.abs(pitch), 0.9))
            angular_rate = (np.diff(pitch) + 180) % 360 - 180
            row["pitch_abs_change_deg_s"] = float(np.mean(np.abs(angular_rate)) / 0.05)
            row["model_sha256"] = model_sha
        target = destination / f"{group}-seed{seed}-{condition}.csv"
        temporary = target.with_suffix(".tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(episodes[0]))
            writer.writeheader()
            writer.writerows(episodes)
        temporary.replace(target)
        print(f"Wrote {target.name}", flush=True)


def summarize(study):
    metrics = (
        "return", "forward_reward", "control_cost", "mean_x_velocity",
        "mean_action_change_l2", "pitch_abs_p90_deg", "pitch_abs_change_deg_s",
    )
    summaries = {}
    for group in GROUPS:
        summaries[group] = {}
        for condition in CONDITIONS:
            seed_rows = []
            for seed in range(3):
                path = study / "evaluation" / f"{group}-seed{seed}-{condition}.csv"
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                assert [int(r["episode_seed"]) for r in rows] == list(range(EPISODE_START, EPISODE_START + EPISODE_COUNT))
                seed_rows.append({
                    "training_seed": seed,
                    **{metric: mean(float(row[metric]) for row in rows) for metric in metrics},
                    "long_inversion_cases": sum(float(row["upside_down_fraction"]) > 0.1 for row in rows),
                })
            summaries[group][condition] = {
                "seeds": seed_rows,
                "mean": {metric: mean(row[metric] for row in seed_rows) for metric in metrics},
                "seed_sd": {metric: stdev(row[metric] for row in seed_rows) for metric in metrics},
                "long_inversion_cases": sum(row["long_inversion_cases"] for row in seed_rows),
            }
    path = study / "summary.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summaries, indent=2) + "\n")
    temporary.replace(path)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--seed", type=int, choices=range(3))
    args = parser.parse_args()
    if args.group is None and args.seed is None:
        summarize(args.study)
    elif args.group is not None and args.seed is not None:
        evaluate(args.reference, args.study, args.group, args.seed)
    else:
        parser.error("--group and --seed are required together")


if __name__ == "__main__":
    main()
