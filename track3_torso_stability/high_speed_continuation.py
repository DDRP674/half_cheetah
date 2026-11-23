"""Continue the frozen high-speed SAC seed and audit active inversion costs."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import train
from continuation_curve import checkpoint, digest, environment, read_json, write_json


STEPS = 25_000
CLEAN = {f"clean_r{int(100 * weight):02d}": (weight, 0., 0.) for weight in (0., .02, .05, .10, .25, .50)}
NOISY = {
    "noisy_control": (0., 0., .05),
    "noisy_rate": (.10, 0., .05),
    "noisy_inversion": (0., 2., .05),
    "noisy_both": (.10, 2., .05),
}
METHODS = CLEAN | NOISY
SEED = 0


def runtime():
    data = environment()
    data["source_sha256"][Path(__file__).name] = digest(Path(__file__))
    return data


def prepare(reference, output):
    parent = train.parent_run(reference, SEED, "baseline")
    model = checkpoint(parent / "models/final_model.zip", SEED, train.START_STEP, "parent")
    receipt = reference / "analysis/unified_final_noise_20261119/baseline-seed0_obs_005_receipt.json"
    if model["sha256"] != read_json(receipt)["model_sha256"]:
        raise ValueError("Parent differs from the primary comparison")
    recipe = {
        "reference": str(reference.absolute()), "parent": model,
        "primary_receipt_sha256": digest(receipt), "parent_config_sha256": digest(parent / "config.json"),
        "parent_replay_sha256": digest(parent / "models/final_replay_buffer.pkl"),
        "runtime": runtime(), "steps": STEPS, "interaction_seed": 61_000, "learning_rate": train.LEARNING_RATE,
        "weights_rate_inversion_noise": {name: list(weights) for name, weights in METHODS.items()},
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists() and read_json(path) != recipe:
        raise ValueError("Cannot change the frozen continuation protocol")
    write_json(path, recipe)


def fit(output, group, recipe):
    path = Path(recipe["parent"]["path"])
    if digest(path) != recipe["parent"]["sha256"] or (
        digest(path.with_name("final_replay_buffer.pkl")) != recipe["parent_replay_sha256"]
        or digest(path.parent.parent / "config.json") != recipe["parent_config_sha256"]
    ):
        raise ValueError("Frozen parent artifacts changed")
    rate, inversion, noise = recipe["weights_rate_inversion_noise"][group]
    train.train(SimpleNamespace(
        reference=Path(recipe["reference"]), output=output / group, method="control", seed=SEED, steps=STEPS,
        device="cpu", parent_group="baseline", cost_weights=(rate, inversion),
        interaction_observation_noise_std=noise, track_inversion=True,
    ))


def trained_model(output, group, recipe):
    folder = output / group / "training/control/seed_0"
    rate, inversion, noise = recipe["weights_rate_inversion_noise"][group]
    receipt = read_json(folder / "completion.json")
    model = checkpoint(folder / "final_model.zip", SEED, train.START_STEP + STEPS, "final")
    expected = {
        "model_sha256": model["sha256"], "parent_model_sha256": recipe["parent"]["sha256"],
        "training_seed": SEED, "parent_group": "baseline", "interaction_seed": recipe["interaction_seed"],
        "fine_tune_steps": STEPS, "pitch_rate_cost": rate, "extra_inversion_cost": inversion,
    }
    if any(receipt[key] != value for key, value in expected.items()) or (
        receipt.get("interaction_observation_noise_std", 0.) != noise
    ):
        raise ValueError(f"Unexpected training receipt for {group}")
    monitor = folder / "train_monitor.csv"
    with monitor.open() as source:
        next(source)
        rows = list(csv.DictReader(source))
    inverted = [int(row["training_inverted_steps"]) for row in rows]
    if len(inverted) != STEPS // 1000 or any(int(row["l"]) != 1000 for row in rows) or (
        any(not 0 <= n <= 1000 for n in inverted)
    ):
        raise ValueError(f"Incomplete inversion counters for {group}")
    return model | {
        "training_receipt_sha256": digest(folder / "completion.json"), "monitor_sha256": digest(monitor),
        "inverted_steps_in_parent_replay": receipt["inverted_steps_in_parent_replay"],
        "inverted_steps_by_training_episode": inverted,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("reference", type=Path)
    setup.add_argument("output", type=Path)
    worker = commands.add_parser("train")
    worker.add_argument("output", type=Path)
    worker.add_argument("group", choices=METHODS)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.reference, args.output)
        return
    recipe = read_json(args.output / "protocol.json")
    if recipe["runtime"] != runtime():
        raise ValueError("Continuation sources or runtime differ from the frozen protocol")
    fit(args.output, args.group, recipe)
    trained_model(args.output, args.group, recipe)


if __name__ == "__main__":
    main()
