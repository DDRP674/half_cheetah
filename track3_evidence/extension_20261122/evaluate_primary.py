"""Regenerate the original-reward evaluation records for one course policy."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from time import monotonic

from stable_baselines3 import SAC

from baseline.baseline_core import evaluate_policy_episodes, make_env


CONDITIONS = {"clean": (.1, 0.), "reset_02": (.2, 0.), "obs_005": (.1, .05), "obs_010": (.1, .10)}


def write_csv(path, rows, *, compressed=False):
    temp = path.with_suffix(path.suffix + ".tmp")
    with (gzip.open(temp, "wt", newline="") if compressed else temp.open("w", newline="")) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("group", choices=("baseline", "smooth_0p3"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--episode-start", type=int, default=500_000)
    parser.add_argument("--run-name")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--steps", type=int, default=500_000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    run_name = args.run_name or f"main-rerun-seed-{args.seed}"
    model_path = args.run_root / "results" / args.group / f"seed_{args.seed}" / run_name / "models/final_model.zip"
    model = SAC.load(model_path, device="cpu")
    if model.num_timesteps != args.steps:
        raise ValueError(f"Unexpected training budget in {model_path}")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    ids = list(range(args.episode_start, args.episode_start + args.episodes))
    for condition, (reset, noise) in CONDITIONS.items():
        prefix = args.output / f"{args.group}-seed{args.seed}_{condition}"
        episodes_file = prefix.with_name(prefix.name + "_episodes.csv")
        steps_file = prefix.with_name(prefix.name + "_steps.csv.gz")
        receipt = prefix.with_name(prefix.name + "_receipt.json")
        if receipt.exists():
            raise FileExistsError(receipt)
        start = monotonic()
        episodes, steps = evaluate_policy_episodes(
            model, lambda: make_env("HalfCheetah-v5", seed=ids[0], reset_noise_scale=reset,
                                    observation_noise_std=noise),
            n_episodes=len(ids), seed_start=ids[0], condition=condition, checkpoint_step=args.steps,
        )
        assert [row["episode_seed"] for row in episodes] == ids
        write_csv(episodes_file, episodes)
        write_csv(steps_file, steps, compressed=True)
        temp = receipt.with_suffix(".tmp")
        temp.write_text(json.dumps({
            "group": args.group, "seed": args.seed, "condition": condition, "noise_std": noise,
            "reset_noise_scale": reset, "episode_seeds": [ids[0], ids[-1]], "episodes": len(ids),
            "model_sha256": digest, "seconds": monotonic() - start, "inference_device": "cpu",
        }, indent=2) + "\n")
        temp.replace(receipt)


if __name__ == "__main__":
    main()
