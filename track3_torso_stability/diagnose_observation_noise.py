"""Replay observed inversion cases while retaining selected components of the original noise."""

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from baseline.baseline_core import GaussianObservationNoise, evaluate_policy_episodes, make_env
from continuation_curve import digest, read_json
from inversion_audit import episode_audit
from trajectory_metrics import DT


MODES = ("full", "clean", "startup_only", "after_startup", "height_only", "except_height")
STARTUP_STEPS = round(5 / DT)


class MaskedGaussianObservationNoise(GaussianObservationNoise):
    def __init__(self, env, std, mode):
        super().__init__(env, std)
        self.mode = mode
        self.frame = 0
        model = env.unwrapped.model
        if env.observation_space.shape != (17,) or model.joint("rootz").qposadr[0] != 1:
            raise ValueError("Expected HalfCheetah-v5 observations with forward position excluded")

    def reset(self, *, seed=None, options=None):
        self.frame = 0
        return super().reset(seed=seed, options=options)

    def observation(self, observation):
        if self.frame == 0 and observation[0] != self.env.unwrapped.data.qpos[1]:
            raise ValueError("The first observation coordinate is not the vertical root position")
        # Always consume the complete noise vector to keep all later draws paired.
        noisy = super().observation(observation)
        frame = self.frame
        self.frame += 1
        if self.mode == "clean" or (self.mode == "startup_only" and frame >= STARTUP_STEPS) or (
            self.mode == "after_startup" and frame < STARTUP_STEPS
        ):
            return observation
        if self.mode == "height_only":
            noisy[1:] = observation[1:]
        elif self.mode == "except_height":
            noisy[0] = observation[0]
        return noisy


def diagnose(summary, audit, seed):
    report = read_json(summary)
    if audit["episode_seed_range"] != report["episode_seed_range"]:
        raise ValueError("The audit and paired evaluation must cover the same episodes")
    condition = audit["condition"]
    reset, std = report["conditions"][condition]
    cases_by_group = {}
    for case in audit["cases"]:
        if case["training_seed"] != seed:
            continue
        for group in case["prolonged_inversion"]:
            cases_by_group.setdefault(group, []).append(case["episode_seed"])

    cases = []
    for group, episodes in cases_by_group.items():
        model = report["protocol"]["groups"][group][seed]
        path = Path(model["path"])
        if digest(path) != model["sha256"]:
            raise ValueError(f"Checkpoint differs from the previous paired evaluation: {path}")
        source = read_json(summary.parent / "evaluation" / f"{group}-seed{seed}-{condition}.json")
        rows = {item["episode_seed"]: item for item in source["episodes"]}
        policy = SAC.load(path, device="cpu")
        for episode in episodes:
            outcomes = {}
            for mode in MODES:
                def env():
                    clean = make_env("HalfCheetah-v5", seed=episode, reset_noise_scale=reset)
                    return MaskedGaussianObservationNoise(clean, std, mode)

                records, steps = evaluate_policy_episodes(
                    policy, env, n_episodes=1, seed_start=episode,
                    condition=mode, checkpoint_step=model["step"],
                )
                record = records[0]
                if mode == "full" and any(record[key] != rows[episode][key] for key in (
                    "return", "upside_down_fraction", "mean_x_velocity",
                )):
                    raise ValueError(f"Full noise did not reproduce the original outcome: {group}, {seed}, {episode}")
                trace = np.array([[step[key] for key in ("x_velocity", "x_position", "torso_pitch", "action_delta_l2")]
                                  for step in steps])
                outcomes[mode] = {"return": record["return"], **episode_audit(trace)}
            cases.append({"training_seed": seed, "episode_seed": episode, "group": group,
                          "outcomes": outcomes})
    return {"summary": str(summary.absolute()), "condition": condition, "noise_std": std,
            "startup_frames": STARTUP_STEPS, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    print(json.dumps(diagnose(args.summary, read_json(args.audit), args.seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
