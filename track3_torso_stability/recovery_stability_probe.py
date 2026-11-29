"""Probe longer upright recovery plans on already observed intervention cases."""

import argparse
import json
from pathlib import Path

import numpy as np

from baseline.baseline_core import evaluate_policy_episodes, make_env
from continuation_curve import read_json
from height_observer_study import RATE, load_model
from recovery_assist_cross_eval import IMMEDIATE
from recovery_assist_study import RecoveryAssist, RecoveryEpisode
from recovery_probe import load_checkpoint


STABLE_UPRIGHT_STEPS = 20


def probe(source, cross, seed):
    report = read_json(source)
    path, sha256, step = load_model(report["protocol"], RATE, seed)
    primary = load_checkpoint(path, sha256, step)
    first_seed, last_seed = report["episode_seed_range"]
    cases = []
    for condition in ("obs_005", "obs_010"):
        reset, std = report["conditions"][condition]
        episode_data, tapes = {}, {}
        for group in (RATE, IMMEDIATE):
            base = cross / "evaluation" / f"{group}-seed{seed}-{condition}"
            episode_data[group] = read_json(base.with_suffix(".json"))["episodes"]
            with np.load(base.with_suffix(".npz")) as data:
                tapes[group] = data["traces"]
        physical_diff = np.any(tapes[RATE][:, :, :3] != tapes[IMMEDIATE][:, :, :3], axis=2)
        for index in np.flatnonzero(physical_diff.any(axis=1)):
            episode = first_seed + int(index)
            policy = RecoveryAssist(primary, 86_000 + seed, upright_steps=STABLE_UPRIGHT_STEPS)
            measurements, steps = evaluate_policy_episodes(
                policy,
                lambda: RecoveryEpisode(
                    make_env("HalfCheetah-v5", seed=episode, reset_noise_scale=reset, observation_noise_std=std),
                    policy,
                ),
                n_episodes=1, seed_start=episode, condition=condition, checkpoint_step=step,
            )
            trace = np.asarray([[row[key] for key in ("x_velocity", "x_position", "torso_pitch", "action_delta_l2")]
                                for row in steps])
            switch = int(np.argmax(physical_diff[index]))
            if not np.array_equal(tapes[RATE][index, :switch], trace[:switch], equal_nan=True):
                raise ValueError(f"The longer recovery changed the pre-intervention rollout: {episode}")
            cases.append({
                "condition": condition, "episode_seed": episode, "training_seed": seed,
                "first_immediate_action_index": switch,
                "groups": {
                    group: {key: row[key] for key in ("return", "mean_x_velocity", "upside_down_fraction")}
                    for group, row in ((RATE, episode_data[RATE][index]),
                                       (IMMEDIATE, episode_data[IMMEDIATE][index]),
                                       ("sustained_upright", measurements[0]))
                },
            })
    return {"source_range": [first_seed, last_seed], "upright_steps": STABLE_UPRIGHT_STEPS, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("cross", type=Path)
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    print(json.dumps(probe(args.source, args.cross, args.seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
