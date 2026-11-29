"""Evaluate routing from a pitch-rate policy to its parent when observations become noisy."""

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import SAC

import height_observer_study
import root_height_observer
from continuation_curve import TRAINING_SEEDS, digest, environment, read_json, write_json
from evaluate import evaluate_checkpoint
from height_observer_study import CONDITIONS, CONTROL, PARENT, RATE, finish, load_model
from root_height_observer import HeightNoiseGate


ROUTED = "pitch_rate_505k_noise_routed"
GROUPS = (PARENT, CONTROL, RATE, ROUTED)
PHASES = {"screen": (510_000, 60), "holdout": (510_100, 60)}
SUMMARY_NAME = "noise_routing_summary.json"


class NoiseRoutedPolicy:
    def __init__(self, primary, fallback, threshold):
        self.primary = primary
        self.fallback = fallback
        self.gate = HeightNoiseGate(threshold)
        self.use_fallback = False

    def reset(self):
        self.use_fallback = False
        self.gate.reset()

    def predict(self, observation, *, deterministic=True):
        self.use_fallback = self.use_fallback or self.gate.observe(observation)
        active_policy = self.fallback if self.use_fallback else self.primary
        return active_policy.predict(observation, deterministic=deterministic)


class ResetPolicyOnEpisode(gym.Wrapper):
    def __init__(self, env, reset_policy):
        super().__init__(env)
        self.reset_policy = reset_policy

    def reset(self, *, seed=None, options=None):
        self.reset_policy()
        return super().reset(seed=seed, options=options)


def runtime():
    info = environment()
    for path in (Path(__file__), Path(height_observer_study.__file__), Path(root_height_observer.__file__)):
        info["source_sha256"][path.name] = digest(path)
    return info


def prepare(gated_summary, output):
    reference = read_json(gated_summary)
    if reference["episode_seed_range"][1] >= PHASES["screen"][0]:
        raise ValueError("Expected an earlier evaluation on disjoint episodes")
    old = reference["protocol"]
    protocol = {
        "runtime": runtime(),
        "models": {**{group: old["models"][group] for group in (PARENT, CONTROL, RATE)}, ROUTED: old["models"][RATE]},
        "routing": {"primary": RATE, "fallback": PARENT, "once_per_episode": True,
                    "gate": old["observer"]["gate"], "calibration_sha256": old["observer"]["calibration_sha256"]},
        "episodes": {phase: {"episode_start": start, "episode_count": count, "conditions": CONDITIONS}
                     for phase, (start, count) in PHASES.items()},
        "selection_rule": old["selection_rule"],
        "source_summary_sha256": digest(gated_summary),
    }
    for group in GROUPS:
        for seed in TRAINING_SEEDS:
            load_model(protocol, group, seed)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError(f"Cannot change an existing protocol: {path}")
    write_json(path, protocol)


def evaluate_group(output, protocol, phase, group, seed):
    target = output / phase
    checkpoint = load_model(protocol, group, seed)
    options = protocol["episodes"][phase]
    if group != ROUTED:
        evaluate_checkpoint(target, group, seed, checkpoint, **options)
        return
    routing = protocol["routing"]
    path, _, expected_step = load_model(protocol, routing["fallback"], seed)
    fallback = SAC.load(path, device="cpu")
    if fallback.num_timesteps != expected_step:
        raise ValueError(f"Unexpected step count for routing fallback: {path}")
    session = None

    def wrap_policy(primary):
        nonlocal session
        session = NoiseRoutedPolicy(primary, fallback, routing["gate"]["threshold"])
        return session

    def wrap_env(env):
        return ResetPolicyOnEpisode(env, session.reset)

    evaluate_checkpoint(target, group, seed, checkpoint, wrap_policy=wrap_policy, wrap_env=wrap_env, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("gated_summary", type=Path)
    setup.add_argument("output", type=Path)
    for command in ("evaluate", "summarize"):
        worker = commands.add_parser(command)
        worker.add_argument("output", type=Path)
        worker.add_argument("--phase", choices=PHASES, default="screen")
        if command == "evaluate":
            worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
            worker.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.gated_summary, args.output)
        return
    protocol = read_json(args.output / "protocol.json")
    if protocol["runtime"] != runtime():
        raise ValueError("Source or runtime differs from the frozen protocol")
    if args.phase == "holdout" and not read_json(args.output / "screen" / SUMMARY_NAME)["qualifies"]:
        raise ValueError("The screening result did not meet the holdout criteria")
    if args.command == "evaluate":
        evaluate_group(args.output, protocol, args.phase, args.group, args.seed)
    else:
        finish(args.output, protocol, args.phase, candidate=ROUTED, filename=SUMMARY_NAME, allow_stress_tie=True)


if __name__ == "__main__":
    main()
