"""Reproduce assisted rollouts and inspect transitions back to the running actor."""

import argparse
import json
from pathlib import Path

import numpy as np

from baseline.baseline_core import evaluate_policy_episodes, make_env
from continuation_curve import read_json
from height_observer_study import RATE, load_model
from inversion_audit import SUSTAINED_STEPS, segments
from recovery_assist_study import ASSISTED, RecoveryAssist, RecoveryEpisode
from recovery_env import UPRIGHT_STEPS
from recovery_probe import load_checkpoint
from trajectory_metrics import DT


class AuditedAssist(RecoveryAssist):
    def reset(self, env, episode_seed):
        super().reset(env, episode_seed)
        self.events = []
        self.last_action = None

    def predict(self, observation, *, deterministic=True):
        was_active = self.planner is not None
        action, state = super().predict(observation, deterministic=deterministic)
        if was_active and self.planner is None:
            self.events.append({
                "action_index": self.episode_step - 1,
                "reason": "observed_upright_forward" if self.upright_steps >= UPRIGHT_STEPS else "time_limit",
                "action_jump_l2": float(np.linalg.norm(action - self.last_action)),
            })
        self.last_action = action.copy()
        return action, state


def audit(summary, seed):
    report = read_json(summary)
    start, end = report["episode_seed_range"]
    path, identity, step = load_model(report["protocol"], RATE, seed)
    primary = load_checkpoint(path, identity, step)
    deferred = report["protocol"]["recovery"].get("defer_self_recovery", False)
    cases = []
    for condition in ("obs_005", "obs_010"):
        row = report["trajectory_changes_vs_unassisted"][condition][seed]
        expected = summary.parent / "evaluation" / f"{ASSISTED}-seed{seed}-{condition}.npz"
        reset, noise = report["conditions"][condition]
        with np.load(expected) as archive:
            archived = archive["traces"]
        for episode in row["changed_episodes"]:
            policy = AuditedAssist(primary, 86_000 + seed, deferred)
            _, steps = evaluate_policy_episodes(
                policy,
                lambda: RecoveryEpisode(
                    make_env("HalfCheetah-v5", seed=episode, reset_noise_scale=reset, observation_noise_std=noise),
                    policy,
                ),
                n_episodes=1, seed_start=episode, condition=condition, checkpoint_step=step,
            )
            trace = np.asarray([[row[key] for key in ("x_velocity", "x_position", "torso_pitch", "action_delta_l2")]
                                for row in steps])
            if not np.array_equal(trace, archived[episode - start], equal_nan=True):
                raise ValueError(f"Assisted trajectory did not reproduce: {condition}, seed {seed}, episode {episode}")
            inverted = np.cos(trace[:, 2]) < 0
            for event in policy.events:
                switch = event["action_index"]
                onset = next((a for a, b in segments(inverted)
                              if a >= switch and b - a >= SUSTAINED_STEPS), None)
                event["sustained_inversion_after_s"] = float((onset - switch) * DT) if onset is not None else None
                event["mean_speed_during_next_s"] = float(trace[switch:switch + 20, 0].mean())
            cases.append({"condition": condition, "episode_seed": episode, "training_seed": seed,
                          "long_inversion": bool(inverted.mean() > .1), "handoffs": policy.events})
    return {"source_summary": str(summary.absolute()), "episode_seed_range": [start, end],
            "deferred": deferred, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    print(json.dumps(audit(args.summary, args.seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
