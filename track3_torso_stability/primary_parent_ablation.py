"""Run the four-arm torso diagnostic from the course's fixed λ=.3 policies."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import evaluate
import train
from continuation_curve import TRAINING_SEEDS, checkpoint, digest, environment, read_json, write_json
from verify_rollouts import verify


PARENT = "smooth_0p3"
PARENT_LABEL = "fixed_0p3"
ARMS = train.ABLATION_METHODS
GROUPS = (PARENT_LABEL, *ARMS)
OPTIONS = {
    "episode_start": 518_000,
    "episode_count": 60,
    "conditions": {name: list(levels) for name, levels in evaluate.CONDITIONS.items()},
}
STEPS = 25_000


def runtime():
    result = environment()
    for source in (Path(__file__), Path(__file__).with_name("verify_rollouts.py")):
        result["source_sha256"][source.name] = digest(source)
    return result


def prepare(reference, output):
    parents = []
    for seed in TRAINING_SEEDS:
        run = train.parent_run(reference, seed, PARENT)
        parent = checkpoint(run / "models" / "final_model.zip", seed, train.START_STEP, "parent")
        receipt = reference / "analysis" / "unified_final_noise_20261119" / f"{PARENT}-seed{seed}_clean_receipt.json"
        original = read_json(receipt)
        if original["model_sha256"] != parent["sha256"]:
            raise ValueError(f"Parent differs from the main table for seed {seed}")
        parents.append({
            **parent, "replay_sha256": digest(run / "models" / "final_replay_buffer.pkl"),
            "config_sha256": digest(run / "config.json"), "primary_evaluation_receipt_sha256": digest(receipt),
        })
    protocol = {
        "runtime": runtime(), "reference": str(reference.absolute()), "parent_group": PARENT,
        "parents": parents, "steps": STEPS, "evaluation": OPTIONS,
        "interaction_seeds": [61_000 + seed for seed in TRAINING_SEEDS],
        "learning_rate": train.LEARNING_RATE, "replay_history_steps": train.RETAINED_STEPS,
        "arm_cost_weights": {key: list(train.METHOD_COSTS[key]) for key in ARMS},
        "pitch_rate_cap_rad_s": train.MAX_ABS_RATE,
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError(f"Cannot change an existing protocol: {path}")
    write_json(path, protocol)


def train_arm(output, protocol, seed, group):
    parent = protocol["parents"][seed]
    model = Path(parent["path"])
    if (digest(model) != parent["sha256"]
            or digest(model.with_name("final_replay_buffer.pkl")) != parent["replay_sha256"]
            or digest(model.parent.parent / "config.json") != parent["config_sha256"]):
        raise ValueError(f"Parent artifact changed for seed {seed}")
    train.train(SimpleNamespace(reference=Path(protocol["reference"]), output=output,
                               method=group, seed=seed, steps=STEPS, device="cpu", parent_group=PARENT))


def model_for(output, protocol, seed, group):
    parent = protocol["parents"][seed]
    if group == PARENT_LABEL:
        path = Path(parent["path"])
        if digest(path) != parent["sha256"]:
            raise ValueError(f"Parent checkpoint changed for seed {seed}")
        return path, parent["sha256"], parent["step"]
    folder = output / "training" / group / f"seed_{seed}"
    receipt = read_json(folder / "completion.json")
    weights = protocol["arm_cost_weights"][group]
    expected = {
        "training_seed": seed, "interaction_seed": protocol["interaction_seeds"][seed],
        "parent_model_sha256": parent["sha256"], "parent_group": PARENT, "method": group,
        "parent_start_step": train.START_STEP, "fine_tune_steps": STEPS,
        "learning_rate": protocol["learning_rate"], "replay_history_steps": protocol["replay_history_steps"],
        "pitch_rate_cost": weights[0], "extra_inversion_cost": weights[1],
        "pitch_rate_cap_rad_s": protocol["pitch_rate_cap_rad_s"],
    }
    if any(receipt[key] != value for key, value in expected.items()):
        raise ValueError(f"Training receipt differs from protocol: {folder}")
    model = checkpoint(folder / "final_model.zip", seed, train.START_STEP + STEPS, "final")
    if model["sha256"] != receipt["model_sha256"]:
        raise ValueError(f"Checkpoint hash differs from receipt: {folder}")
    return Path(model["path"]), model["sha256"], model["step"]


def finish(output, protocol):
    manifests = {}
    for seed in TRAINING_SEEDS:
        for group in GROUPS:
            _, model_sha, step = model_for(output, protocol, seed, group)
            for condition, (reset, noise) in OPTIONS["conditions"].items():
                name = f"{group}-seed{seed}-{condition}"
                path = output / "evaluation" / f"{name}.json"
                record = read_json(path)
                trace_hash = digest(path.with_suffix(".npz"))
                spec = {"condition": condition, "checkpoint_step": step, "reset_noise_scale": reset,
                        "base_observation_noise_std": noise, "wraps_environment": False, "wraps_policy": False}
                if (record["model_sha256"] != model_sha or record["evaluation_spec"] != spec
                        or record["trace_sha256"] != trace_hash):
                    raise ValueError(f"Unexpected rollout provenance: {path}")
                manifests[name] = {"episodes_sha256": digest(path), "traces_sha256": trace_hash}
    pairs = (*evaluate.ABLATION_PAIRS, (PARENT_LABEL, "control"), (PARENT_LABEL, "pitch_rate_only"))
    report = evaluate.summarize(output, groups=GROUPS, pairs=pairs, **OPTIONS)
    path = output / "primary_parent_ablation.json"
    write_json(path, {**report, "protocol": protocol, "raw_evaluation_sha256": manifests})
    print(f"Verified {verify(path, output / 'evaluation')} episodes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("reference", type=Path)
    for command in ("prepare", "train", "evaluate", "summarize"):
        worker = setup if command == "prepare" else commands.add_parser(command)
        worker.add_argument("output", type=Path)
        if command in ("train", "evaluate"):
            worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
            worker.add_argument("group", choices=ARMS if command == "train" else GROUPS)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.reference, args.output)
        return
    protocol = read_json(args.output / "protocol.json")
    if runtime() != protocol["runtime"]:
        raise ValueError("Runtime does not match the frozen protocol")
    if args.command == "train":
        train_arm(args.output, protocol, args.seed, args.group)
    elif args.command == "evaluate":
        evaluate.evaluate_checkpoint(args.output, args.group, args.seed,
                                     model_for(args.output, protocol, args.seed, args.group), **OPTIONS)
    else:
        finish(args.output, protocol)


if __name__ == "__main__":
    main()
