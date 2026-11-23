"""Test whether frozen policies can recover from reproduced 505k inversion cases."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from baseline.baseline_core import evaluate_policy_episodes, make_env
from continuation_curve import TRAINING_SEEDS, digest, read_json
from inversion_audit import SUSTAINED_STEPS, episode_audit
from train import PITCH_INDEX


class RecoverySwitch:
    def __init__(self, primary, recovery):
        self.primary = primary
        self.recovery = recovery
        self.inverted_steps = 0
        self.trigger_step = None
        self.step = 0

    def predict(self, observation, *, deterministic=True):
        if self.trigger_step is None:
            inverted = math.cos(float(observation[PITCH_INDEX])) < 0.
            self.inverted_steps = self.inverted_steps + 1 if inverted else 0
            if self.inverted_steps >= SUSTAINED_STEPS:
                self.trigger_step = self.step
        policy = self.primary if self.trigger_step is None else self.recovery
        self.step += 1
        return policy.predict(observation, deterministic=deterministic)


def load_checkpoint(path, sha256, expected_step):
    if digest(path) != sha256:
        raise ValueError(f"Checkpoint differs from its summary: {path}")
    policy = SAC.load(path, device="cpu")
    if policy.num_timesteps != expected_step:
        raise ValueError(f"Unexpected model step: {path}")
    return policy


def probe(summary, audit_file, ablation, seed):
    report, audit = read_json(summary), read_json(audit_file)
    if audit["episode_seed_range"] != report["episode_seed_range"]:
        raise ValueError("The audit must cover the source episode set")
    condition = audit["condition"]
    reset, noise = report["conditions"][condition]
    parent = report["protocol"]["groups"]["parent_500k"][seed]
    inversion = read_json(ablation / "summary.json")["groups"]["inversion_only"]["clean"]["seeds"][seed]
    recovery_models = {
        "parent_500k": load_checkpoint(Path(parent["path"]), parent["sha256"], parent["step"]),
        "inversion_only_525k": load_checkpoint(
            ablation / "training" / "inversion_only" / f"seed_{seed}" / "final_model.zip",
            inversion["model_sha256"], inversion["checkpoint_step"],
        ),
    }
    cases = []
    primary_models = {}
    for case in audit["cases"]:
        if case["training_seed"] != seed:
            continue
        episode = case["episode_seed"]
        for group in case["prolonged_inversion"]:
            if group not in primary_models:
                model = report["protocol"]["groups"][group][seed]
                primary_models[group] = load_checkpoint(Path(model["path"]), model["sha256"], model["step"])
            primary = primary_models[group]
            source = summary.parent / "evaluation" / f"{group}-seed{seed}-{condition}.npz"
            index = episode - report["episode_seed_range"][0]
            with np.load(source) as archive:
                original = archive["traces"][index]
            outcomes = {}
            for name, recovery in recovery_models.items():
                candidate = RecoverySwitch(primary, recovery)
                _, steps = evaluate_policy_episodes(
                    candidate, lambda: make_env(
                        "HalfCheetah-v5", seed=episode, reset_noise_scale=reset, observation_noise_std=noise,
                    ),
                    n_episodes=1, seed_start=episode, condition=condition, checkpoint_step=primary.num_timesteps,
                )
                trace = np.asarray([[step[key] for key in (
                    "x_velocity", "x_position", "torso_pitch", "action_delta_l2",
                )] for step in steps])
                before_switch = len(trace) if candidate.trigger_step is None else candidate.trigger_step
                if not np.array_equal(trace[:before_switch], original[:before_switch], equal_nan=True):
                    raise ValueError(f"Trajectory differs before recovery switch: {group}, seed {seed}, episode {episode}")
                outcomes[name] = {"trigger_action_index": candidate.trigger_step, **episode_audit(trace)}
            cases.append({"training_seed": seed, "episode_seed": episode, "primary": group,
                          "original": case["groups"][group], "outcomes": outcomes})
    return {"source_summary": str(summary.absolute()), "selection": "known prolonged inversion cases",
            "condition": condition, "trigger_consecutive_frames": SUSTAINED_STEPS, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("ablation", type=Path)
    parser.add_argument("seed", type=int, choices=TRAINING_SEEDS)
    args = parser.parse_args()
    print(json.dumps(probe(args.summary, args.audit, args.ablation, args.seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
