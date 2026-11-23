"""Train a recovery policy on reproduced inversions and test on separate physical states."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from statistics import mean

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

import recovery_env
from baseline.baseline_core import GaussianObservationNoise, evaluate_policy_episodes, make_env
from continuation_curve import TRAINING_SEEDS, digest, environment, read_json, write_json
from height_observer_study import PARENT, RATE
from inversion_audit import SUSTAINED_STEPS, segments
from recovery_env import MAX_STEPS, RecoveryEnv
from recovery_probe import load_checkpoint


SNAPSHOT_OFFSETS = (9, 12, 20, 35, 55, 75, 115)
TRAINING_STEPS = 10_000
NOISE_STD = .05
TRAINING_SEED_START = 83_000
BENCHMARK_SEED_START = 84_000
MIN_RECOVERY_RATE = .7


class CapturePhysicalStates(gym.Wrapper):
    def __init__(self, env, positions, velocities):
        super().__init__(env)
        self.positions, self.velocities = positions, velocities

    def step(self, action):
        result = self.env.step(action)
        sim = self.unwrapped.data
        self.positions.append(sim.qpos.copy())
        self.velocities.append(sim.qvel.copy())
        return result


def source_models(report, group):
    return report["protocol"].get("models", report["protocol"].get("groups"))[group]


def capture(summary, audit_path, destination):
    report, audit = read_json(summary), read_json(audit_path)
    episode_start, episode_end = report["episode_seed_range"]
    if audit["episode_seed_range"] != [episode_start, episode_end]:
        raise ValueError("The inversion audit and source summary must have matching episode ranges")
    condition = audit["condition"]
    reset_std, noise_std = report["conditions"][condition]
    positions, velocities, rows = [], [], []
    models = {}
    for case in audit["cases"]:
        seed, episode = case["training_seed"], case["episode_seed"]
        for group in case["prolonged_inversion"]:
            if (seed, group) not in models:
                model = source_models(report, group)[seed]
                models[(seed, group)] = load_checkpoint(Path(model["path"]), model["sha256"], model["step"])
            policy = models[(seed, group)]
            qpos, qvel = [], []
            _, steps = evaluate_policy_episodes(
                policy,
                lambda: CapturePhysicalStates(
                    make_env("HalfCheetah-v5", seed=episode, reset_noise_scale=reset_std,
                             observation_noise_std=noise_std),
                    qpos, qvel,
                ),
                n_episodes=1, seed_start=episode, condition=condition, checkpoint_step=policy.num_timesteps,
            )
            trace_path = summary.parent / "evaluation" / f"{group}-seed{seed}-{condition}.npz"
            trace = np.asarray([[row[k] for k in ("x_velocity", "x_position", "torso_pitch", "action_delta_l2")]
                                for row in steps])
            with np.load(trace_path) as original:
                if not np.array_equal(trace, original["traces"][episode - episode_start], equal_nan=True):
                    raise ValueError(f"State capture failed to reproduce {group}, {seed}, {episode}")
            inverted = np.cos(trace[:, 2]) < 0
            local = []
            for start, end in segments(inverted):
                if end - start < SUSTAINED_STEPS:
                    continue
                local.extend(start + offset for offset in SNAPSHOT_OFFSETS if start + offset < end)
            for frame in local:
                row = {"source_training_seed": seed, "source_episode_seed": episode, "source_group": group,
                       "frame": int(frame)}
                rows.append(row)
                positions.append(qpos[frame])
                velocities.append(qvel[frame])
    if not rows:
        raise ValueError("The source audit did not contain recoverable training or benchmark inputs")
    archive = destination.with_suffix(".npz")
    np.savez_compressed(archive, positions=np.asarray(positions), velocities=np.asarray(velocities))
    write_json(destination, {
        "source_summary": str(summary.absolute()), "source_summary_sha256": digest(summary),
        "source_audit_sha256": digest(audit_path), "archive_sha256": digest(archive),
        "episode_seed_range": [episode_start, episode_end], "snapshots": rows,
    })
    print(f"Captured {len(rows)} inversion states in {destination}", flush=True)


def load_states(spec):
    manifest = read_json(spec)
    archive = spec.with_suffix(".npz")
    if digest(archive) != manifest["archive_sha256"]:
        raise ValueError(f"Recovery state manifest does not match its archive: {archive}")
    with np.load(archive) as data:
        return data["positions"], data["velocities"]


def runtime():
    report = environment()
    for path in (Path(__file__), Path(recovery_env.__file__)):
        report["source_sha256"][path.name] = digest(path)
    return report


def prepare(train_states, held_states, output):
    training, held = (read_json(path) for path in (train_states, held_states))
    if training["episode_seed_range"][1] >= held["episode_seed_range"][0]:
        raise ValueError("Training and held recovery cases must come from ordered, disjoint episodes")
    protocol = {
        "runtime": runtime(),
        "train_states": {"path": str(train_states.absolute()), "sha256": digest(train_states)},
        "held_states": {"path": str(held_states.absolute()), "sha256": digest(held_states)},
        "training_steps": TRAINING_STEPS, "noise_std": NOISE_STD, "max_recovery_steps": MAX_STEPS,
        "success": "10 consecutive frames at pitch within ±45 degrees and forward velocity at least 1 m/s",
        "screen_gate": {"minimum_success_rate": MIN_RECOVERY_RATE,
                        "more_successes_than_both_fixed_policies_in_each_seed": True},
    }
    output.mkdir(parents=True, exist_ok=True)
    target = output / "protocol.json"
    if target.exists() and read_json(target) != protocol:
        raise ValueError(f"Cannot change an existing protocol: {target}")
    write_json(target, protocol)


def state_file(protocol, key):
    ref = protocol[key]
    path = Path(ref["path"])
    if digest(path) != ref["sha256"]:
        raise ValueError(f"Recovery state manifest changed after freezing: {path}")
    return path


def recovery_env_for(states, seed):
    clean = make_env("HalfCheetah-v5", seed=seed, reset_noise_scale=.1)
    return GaussianObservationNoise(RecoveryEnv(clean, *states), NOISE_STD)


def train(output, protocol, seed):
    states = load_states(state_file(protocol, "train_states"))
    seed_value = TRAINING_SEED_START + seed
    destination = output / "models" / f"seed_{seed}"
    destination.mkdir(parents=True, exist_ok=False)
    with closing(Monitor(recovery_env_for(states, seed_value), str(destination / "train.csv"),
                         info_keywords=("recovery_success",))) as env:
        model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=20_000, learning_starts=500,
                    batch_size=128, ent_coef="auto_0.2", seed=seed_value, device="cpu", verbose=1)
        model.learn(TRAINING_STEPS, log_interval=10)
        model.save(destination / "final_model.zip")
        write_json(destination / "completion.json", {
            "training_seed": seed, "training_steps": model.num_timesteps,
            "training_states_sha256": protocol["train_states"]["sha256"],
            "model_sha256": digest(destination / "final_model.zip"),
        })
    print(f"Finished recovery training seed {seed}", flush=True)


def evaluate(output, protocol, seed):
    path = state_file(protocol, "held_states")
    state_manifest = read_json(path)
    source = Path(state_manifest["source_summary"])
    if digest(source) != state_manifest["source_summary_sha256"]:
        raise ValueError(f"Held source summary changed: {source}")
    parent, rate = (source_models(read_json(source), group)[seed] for group in (PARENT, RATE))
    trained = output / "models" / f"seed_{seed}"
    receipt = read_json(trained / "completion.json")
    if receipt["training_states_sha256"] != protocol["train_states"]["sha256"]:
        raise ValueError("Recovery checkpoint used a different training set")
    policies = {
        "parent": load_checkpoint(Path(parent["path"]), parent["sha256"], parent["step"]),
        "pitch_rate": load_checkpoint(Path(rate["path"]), rate["sha256"], rate["step"]),
        "recovery": load_checkpoint(trained / "final_model.zip", receipt["model_sha256"], TRAINING_STEPS),
    }
    rows = []
    with closing(recovery_env_for(load_states(path), BENCHMARK_SEED_START)) as env:
        for index, state in enumerate(state_manifest["snapshots"]):
            result = {}
            for group, policy in policies.items():
                obs, _ = env.reset(seed=BENCHMARK_SEED_START + index, options={"state_index": index})
                for step in range(1, MAX_STEPS + 1):
                    action, _ = policy.predict(obs, deterministic=True)
                    obs, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break
                result[group] = {"success": bool(info["recovery_success"]), "steps": step,
                                 "terminal_speed_m_s": info["recovery_forward_velocity"]}
            rows.append({"state_index": index, **state, "outcomes": result})
    write_json(output / f"held_seed{seed}.json", {"training_seed": seed, "cases": rows})


def finish(output, protocol):
    seeds = [read_json(output / f"held_seed{seed}.json") for seed in TRAINING_SEEDS]
    groups = ("parent", "pitch_rate", "recovery")
    for seed in seeds:
        seed["success"] = {group: sum(row["outcomes"][group]["success"] for row in seed["cases"])
                           for group in groups}
    totals = {group: sum(seed["success"][group] for seed in seeds) for group in groups}
    report = {
        "protocol": protocol, "total_states_evaluated": sum(len(seed["cases"]) for seed in seeds),
        "success_count": totals,
        "mean_per_seed_success_rate": {group: mean(seed["success"][group] / len(seed["cases"]) for seed in seeds)
                                       for group in groups},
        "training_seeds": seeds,
    }
    report["qualifies"] = (
        report["mean_per_seed_success_rate"]["recovery"] >= MIN_RECOVERY_RATE
        and all(seed["success"]["recovery"] > max(seed["success"]["parent"], seed["success"]["pitch_rate"])
                for seed in seeds)
    )
    write_json(output / "recovery_screen_summary.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("protocol", "training_seeds")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collector = commands.add_parser("capture")
    collector.add_argument("summary", type=Path)
    collector.add_argument("audit", type=Path)
    collector.add_argument("destination", type=Path)
    setup = commands.add_parser("prepare")
    setup.add_argument("train_states", type=Path)
    setup.add_argument("held_states", type=Path)
    setup.add_argument("output", type=Path)
    for command in ("train", "evaluate", "summarize"):
        worker = commands.add_parser(command)
        worker.add_argument("output", type=Path)
        if command != "summarize":
            worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
    args = parser.parse_args()
    if args.command == "capture":
        capture(args.summary, args.audit, args.destination)
    elif args.command == "prepare":
        prepare(args.train_states, args.held_states, args.output)
    else:
        protocol = read_json(args.output / "protocol.json")
        if protocol["runtime"] != runtime():
            raise ValueError("Source or runtime differs from the frozen protocol")
        if args.command == "train":
            train(args.output, protocol, args.seed)
        elif args.command == "evaluate":
            evaluate(args.output, protocol, args.seed)
        else:
            finish(args.output, protocol)


if __name__ == "__main__":
    main()
