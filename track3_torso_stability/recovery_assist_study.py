"""Evaluate observation-only recovery assistance during full HalfCheetah rollouts."""

import argparse
import math
from pathlib import Path
from statistics import mean

import gymnasium as gym
import numpy as np

import height_observer_study
import recovery_action_search
import recovery_forecast
import recovery_replanning
from confirm import CLEAN_RETENTION_MIN
from continuation_curve import TRAINING_SEEDS, digest, environment, read_json, write_json
from evaluate import evaluate_checkpoint
from height_observer_study import CONDITIONS, CONTROL, PARENT, RATE, finish, load_model
from inversion_audit import SUSTAINED_STEPS
from recovery_env import MAX_STEPS, UPRIGHT_STEPS
from recovery_forecast import FORECAST_NOISE_LEVELS, self_recovery_forecast
from recovery_replanning import PLAN_UPDATES, REPLAN_INTERVAL, RecoveryPlanner
from train import PITCH_INDEX
from trajectory_metrics import DT


ASSISTED = "pitch_rate_505k_recovery_assist"
GROUPS = (PARENT, CONTROL, RATE, ASSISTED)
PHASES = {"screen": (511_000, 60), "holdout": (511_100, 60)}
DEFERRED_PHASES = {"screen": (512_000, 60), "holdout": (512_100, 60)}
SUSTAINED_PHASES = {"screen": (513_000, 80), "holdout": (513_100, 80)}
SUMMARY_NAME = "recovery_assist_summary.json"
FORWARD_VELOCITY_INDEX = 8
DEFER_STEPS = 20
SUSTAINED_UPRIGHT_STEPS = 20


class RecoveryAssist:
    def __init__(self, primary, seed, defer_self_recovery=False, upright_steps=UPRIGHT_STEPS):
        self.primary = primary
        self.seed = seed
        self.defer_self_recovery = defer_self_recovery
        self.required_upright_steps = upright_steps

    def reset(self, env, episode_seed):
        self.env = env
        self.planning_seed = self.seed + (episode_seed or 0)
        self.inverted_steps = 0
        self.upright_steps = 0
        self.recovery_steps = 0
        self.attempted = False
        self.planner = None
        self.episode_step = 0
        self.deferred_until = None

    def start_recovery(self, observation, step):
        if self.defer_self_recovery and self.deferred_until is None:
            expected = self_recovery_forecast(self.env, self.primary, observation, self.planning_seed)
            if any(frame is not None for frame in expected):
                self.deferred_until = step + DEFER_STEPS
                return
        self.planner = RecoveryPlanner(self.env, self.planning_seed, self.required_upright_steps)
        self.attempted = True

    def predict(self, observation, *, deterministic=True):
        step = self.episode_step
        self.episode_step += 1
        alignment = math.cos(float(observation[PITCH_INDEX]))
        if not self.attempted:
            self.inverted_steps = self.inverted_steps + 1 if alignment < 0. else 0
            if self.inverted_steps >= SUSTAINED_STEPS and step >= (self.deferred_until or 0):
                self.start_recovery(observation, step)
        if self.planner is not None:
            upright = alignment >= math.sqrt(.5) and observation[FORWARD_VELOCITY_INDEX] >= 1.
            self.upright_steps = self.upright_steps + 1 if upright else 0
            if self.upright_steps >= self.required_upright_steps or self.recovery_steps >= MAX_STEPS:
                self.planner = None
            else:
                action = self.planner.action(observation, self.recovery_steps)
                self.recovery_steps += 1
                return action, None
        return self.primary.predict(observation, deterministic=deterministic)


class RecoveryEpisode(gym.Wrapper):
    def __init__(self, env, policy):
        super().__init__(env)
        self.policy = policy

    def reset(self, *, seed=None, options=None):
        self.policy.reset(self.env, seed)
        return super().reset(seed=seed, options=options)


def runtime():
    info = environment()
    sources = (Path(__file__), Path(height_observer_study.__file__), Path(recovery_action_search.__file__),
               Path(recovery_forecast.__file__), Path(recovery_replanning.__file__),
               Path(recovery_replanning.__file__).with_name("recovery_env.py"),
               Path(recovery_replanning.__file__).with_name("inversion_audit.py"))
    for path in sources:
        info["source_sha256"][path.name] = digest(path)
    return info


def prepare(earlier, recovery_benchmark, output, defer_self_recovery=False, sustain_upright=False):
    previous = read_json(earlier)
    phases = DEFERRED_PHASES if defer_self_recovery else PHASES
    if sustain_upright:
        phases = SUSTAINED_PHASES
    upright_steps = SUSTAINED_UPRIGHT_STEPS if sustain_upright else UPRIGHT_STEPS
    if previous["episode_seed_range"][1] >= phases["screen"][0]:
        raise ValueError("Expected an earlier evaluation on disjoint episodes")
    results = read_json(recovery_benchmark)["success_count"]
    if results["replanning"] <= max(results["open_loop"], results["parent"], results["pitch_rate"]):
        raise ValueError("The short recovery benchmark did not improve on the available controls")
    models = previous["protocol"]["models"]
    protocol = {
        "runtime": runtime(), "models": {**{group: models[group] for group in (PARENT, CONTROL, RATE)},
                                         ASSISTED: models[RATE]},
        "episodes": {phase: {"episode_start": start, "episode_count": count, "conditions": CONDITIONS}
                     for phase, (start, count) in phases.items()},
        "recovery": {
            "consecutive_inverted_observations_to_start": SUSTAINED_STEPS,
            "consecutive_upright_forward_observations_to_resume": upright_steps,
            "maximum_recovery_steps": MAX_STEPS, "maximum_attempts": 1,
            "plan_updates": PLAN_UPDATES, "replan_interval_steps": REPLAN_INTERVAL,
            "recovery_benchmark_sha256": digest(recovery_benchmark),
            "defer_self_recovery": defer_self_recovery,
        },
        "selection_rule": {
            "clean_and_obs_005_return_and_speed_min_vs_unassisted": CLEAN_RETENTION_MIN,
            "both_clean_matched_speed_pitch_metrics_lower_vs_control_for_each_seed": True,
            "obs_005_long_inversions": "at most the parent and fewer than the unassisted 505k model",
            "obs_010_long_inversions": "no more than the unassisted 505k model",
        },
    }
    if defer_self_recovery:
        protocol["recovery"]["forecast"] = {
            "noise_std": list(FORECAST_NOISE_LEVELS), "defer_steps_if_any_forecast_recovers": DEFER_STEPS,
        }
    for group in GROUPS:
        for seed in TRAINING_SEEDS:
            load_model(protocol, group, seed)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError(f"Cannot change an existing protocol: {path}")
    write_json(path, protocol)


def evaluate(output, protocol, phase, group, seed):
    target = output / phase
    options = protocol["episodes"][phase]
    checkpoint = load_model(protocol, group, seed)
    if group != ASSISTED:
        evaluate_checkpoint(target, group, seed, checkpoint, **options)
        return
    policy = None

    def wrap_policy(primary):
        nonlocal policy
        config = protocol["recovery"]
        policy = RecoveryAssist(primary, 86_000 + seed, config["defer_self_recovery"],
                                config["consecutive_upright_forward_observations_to_resume"])
        return policy

    def wrap_env(env):
        return RecoveryEpisode(env, policy)

    evaluate_checkpoint(target, group, seed, checkpoint, wrap_env=wrap_env, wrap_policy=wrap_policy, **options)


def summarize(output, protocol, phase):
    finish(output, protocol, phase, candidate=ASSISTED, filename=SUMMARY_NAME,
           allow_stress_tie=True, require_primary_noise_gain=True)
    path = output / phase / SUMMARY_NAME
    report = read_json(path)
    folder = path.parent / "evaluation"
    report["mean_inverted_seconds"] = {
        group: {
            condition: mean(
                row["upside_down_fraction"] * row["episode_length"] * DT
                for seed in TRAINING_SEEDS
                for row in read_json(folder / f"{group}-seed{seed}-{condition}.json")["episodes"]
            ) for condition in CONDITIONS
        } for group in GROUPS
    }
    changed = {}
    for condition in CONDITIONS:
        changed[condition] = []
        for seed in TRAINING_SEEDS:
            traces = []
            for group in (RATE, ASSISTED):
                with np.load(folder / f"{group}-seed{seed}-{condition}.npz") as archive:
                    traces.append(archive["traces"][:, :, :3])
            episode_differences = (traces[0] != traces[1]).any(axis=2)
            altered = np.flatnonzero(episode_differences.any(axis=1))
            changed[condition].append({
                "training_seed": seed,
                "changed_episodes": [protocol["episodes"][phase]["episode_start"] + int(i) for i in altered],
                "first_changed_action_indices": [int(np.argmax(episode_differences[i])) for i in altered],
            })
    report["trajectory_changes_vs_unassisted"] = changed
    write_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("earlier", type=Path)
    setup.add_argument("recovery_benchmark", type=Path)
    setup.add_argument("output", type=Path)
    variant = setup.add_mutually_exclusive_group()
    variant.add_argument("--defer-self-recovery", action="store_true")
    variant.add_argument("--sustain-upright", action="store_true")
    for command in ("evaluate", "summarize"):
        worker = commands.add_parser(command)
        worker.add_argument("output", type=Path)
        worker.add_argument("--phase", choices=PHASES, default="screen")
        if command == "evaluate":
            worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
            worker.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.earlier, args.recovery_benchmark, args.output, args.defer_self_recovery, args.sustain_upright)
        return
    protocol = read_json(args.output / "protocol.json")
    if protocol["runtime"] != runtime():
        raise ValueError("Source or runtime differs from the frozen protocol")
    if args.phase == "holdout" and not read_json(args.output / "screen" / SUMMARY_NAME)["qualifies"]:
        raise ValueError("The screening result did not meet the holdout criteria")
    if args.command == "evaluate":
        evaluate(args.output, protocol, args.phase, args.group, args.seed)
    else:
        summarize(args.output, protocol, args.phase)


if __name__ == "__main__":
    main()
