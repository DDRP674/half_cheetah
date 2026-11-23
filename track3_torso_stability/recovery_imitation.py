"""Learn a recovery actor from successful action plans on training-only inversion states."""

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
import torch
from torch.nn.functional import mse_loss

import recovery_action_search
from baseline.baseline_core import make_env
from continuation_curve import TRAINING_SEEDS, digest, read_json, write_json
from recovery_action_search import RANDOM_SEED, search
from recovery_env import RecoveryEnv
from recovery_study import NOISE_STD, TRAINING_STEPS, evaluate, finish, load_states, runtime as recovery_runtime, state_file


WORKERS = 6
MIN_TRAJECTORIES, MIN_SOURCE_EPISODES = 24, 6
UPDATES, BATCH_SIZE, LEARNING_RATE = 2_500, 128, 3e-4


def runtime():
    info = recovery_runtime()
    for path in (Path(__file__), Path(recovery_action_search.__file__)):
        info["source_sha256"][path.name] = digest(path)
    return info


def demonstrate(states, output, worker):
    positions, velocities = load_states(states)
    state_hash = digest(states)
    output.mkdir(parents=True, exist_ok=True)
    raw = make_env("HalfCheetah-v5", seed=RANDOM_SEED + worker, reset_noise_scale=.1)
    with closing(RecoveryEnv(raw, positions, velocities)) as env:
        for index in range(worker, len(positions), WORKERS):
            _, planned, actions, iterations = search(env, positions, velocities, index)
            status = {"state_index": index, "state_manifest_sha256": state_hash,
                      "searched_iterations": iterations, "expert_frames": 0}
            if planned is not None:
                observations = []
                obs, _ = env.reset(seed=RANDOM_SEED + index, options={"state_index": index})
                for step, action in enumerate(actions, start=1):
                    observations.append(obs)
                    obs, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break
                if not info["recovery_success"] or step != planned:
                    raise ValueError(f"Planned action sequence did not reproduce exactly for training state {index}")
                path = output / f"state{index}.npz"
                np.savez_compressed(path, observations=np.asarray(observations), actions=actions[:step])
                status.update({"expert_frames": step, "expert_sha256": digest(path)})
            write_json(output / f"state{index}.json", status)
            print(f"Training state {index}: {status['expert_frames']} expert frames", flush=True)


def prepare(sac_study, demonstrations, output, additional=()):
    source = read_json(sac_study / "protocol.json")
    held = read_json(state_file(source, "held_states"))["episode_seed_range"]
    batches = [(state_file(source, "train_states"), demonstrations), *additional]
    observations, actions, cases, expert_rows = [], [], set(), []
    previous_end = -1
    manifests = []
    for state_path, directory in batches:
        state_hash = digest(state_path)
        manifest = read_json(state_path)
        low, high = manifest["episode_seed_range"]
        if low <= previous_end or high >= held[0]:
            raise ValueError("Expert source episodes must be ordered, disjoint, and earlier than held episodes")
        previous_end = high
        manifests.append({"path": str(state_path.absolute()), "sha256": state_hash})
        for index, snapshot in enumerate(manifest["snapshots"]):
            row = read_json(directory / f"state{index}.json")
            if row["state_index"] != index or row["state_manifest_sha256"] != state_hash:
                raise ValueError(f"Expert action plan used a different training state: {directory}, {index}")
            if row["expert_frames"] == 0:
                continue
            data = directory / f"state{index}.npz"
            if digest(data) != row["expert_sha256"]:
                raise ValueError(f"Expert trajectory differs from its receipt: {data}")
            with np.load(data) as demo:
                observed, applied = demo["observations"], demo["actions"]
                if observed.shape != (row["expert_frames"], 17) or applied.shape != (row["expert_frames"], 6):
                    raise ValueError(f"Unexpected expert observation or action shape: {data}")
                observations.append(observed)
                actions.append(applied)
            expert_rows.append(row)
            cases.add((snapshot["source_training_seed"], snapshot["source_episode_seed"]))
    if len(expert_rows) < MIN_TRAJECTORIES or len(cases) < MIN_SOURCE_EPISODES:
        raise ValueError(f"Expert coverage below the screen gate: {len(expert_rows)} trajectories from {len(cases)} episodes")
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "demonstrations.npz"
    np.savez_compressed(dataset, observations=np.concatenate(observations), actions=np.concatenate(actions))
    models = []
    for seed in TRAINING_SEEDS:
        folder = sac_study / "models" / f"seed_{seed}"
        receipt = read_json(folder / "completion.json")
        models.append({"path": str((folder / "final_model.zip").absolute()), "sha256": receipt["model_sha256"]})
    protocol = {
        **source, "runtime": runtime(),
        "imitation": {
            "initial_models": models, "dataset_sha256": digest(dataset), "expert_source_cases": len(cases),
            "expert_state_manifests": manifests,
            "expert_frames": sum(row["expert_frames"] for row in expert_rows), "trajectories": expert_rows,
            "updates": UPDATES, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
            "observation_noise_std": NOISE_STD, "noisy_fraction": .5,
        },
    }
    write_json(output / "protocol.json", protocol)


def train(output, protocol, seed):
    settings = protocol["imitation"]
    source = settings["initial_models"][seed]
    model_path = Path(source["path"])
    dataset = output / "demonstrations.npz"
    if digest(model_path) != source["sha256"] or digest(dataset) != settings["dataset_sha256"]:
        raise ValueError("The recovery model or demonstration dataset changed")
    model = SAC.load(model_path, device="cpu")
    if model.num_timesteps != TRAINING_STEPS:
        raise ValueError("Expected the frozen 10k recovery SAC model")
    with np.load(dataset) as demos:
        observations = torch.as_tensor(demos["observations"], dtype=torch.float32)
        actions = torch.as_tensor(demos["actions"], dtype=torch.float32)
    controller = model.actor.train()
    controller.optimizer = torch.optim.Adam(controller.parameters(), lr=LEARNING_RATE)
    random = torch.Generator().manual_seed(85_000 + seed)
    for _ in range(UPDATES):
        indexes = torch.randint(len(observations), (BATCH_SIZE,), generator=random)
        states = observations[indexes]
        noise = NOISE_STD * torch.randn((BATCH_SIZE // 2, states.shape[1]), generator=random)
        states[BATCH_SIZE // 2:] += noise
        loss = mse_loss(controller(states, deterministic=True), actions[indexes])
        controller.optimizer.zero_grad()
        loss.backward()
        controller.optimizer.step()
    destination = output / "models" / f"seed_{seed}"
    destination.mkdir(parents=True, exist_ok=False)
    target = destination / "final_model.zip"
    model.save(target)
    write_json(destination / "completion.json", {
        "training_seed": seed, "training_steps": TRAINING_STEPS, "offline_updates": UPDATES,
        "training_states_sha256": protocol["train_states"]["sha256"],
        "demonstrations_sha256": settings["dataset_sha256"], "model_sha256": digest(target),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demonstrate")
    demo.add_argument("states", type=Path)
    demo.add_argument("output", type=Path)
    demo.add_argument("worker", type=int, choices=range(WORKERS))
    setup = commands.add_parser("prepare")
    setup.add_argument("sac_study", type=Path)
    setup.add_argument("demonstrations", type=Path)
    setup.add_argument("output", type=Path)
    setup.add_argument("--additional", type=Path, action="append", nargs=2,
                       metavar=("STATES", "DEMONSTRATIONS"))
    for command in ("train", "evaluate", "summarize"):
        worker = commands.add_parser(command)
        worker.add_argument("output", type=Path)
        if command != "summarize":
            worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
    args = parser.parse_args()
    if args.command == "demonstrate":
        demonstrate(args.states, args.output, args.worker)
    elif args.command == "prepare":
        prepare(args.sac_study, args.demonstrations, args.output, args.additional or ())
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
