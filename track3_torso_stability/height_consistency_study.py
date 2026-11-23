"""Fine-tune the frozen SAC actor to preserve its actions under height measurement noise."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from stable_baselines3 import SAC
from torch.nn.functional import mse_loss

import height_observer_study
import root_height_observer
from confirm import CLEAN_RETENTION_MIN
from continuation_curve import TRAINING_SEEDS, digest, environment, read_json, write_json
from evaluate import evaluate_checkpoint
from height_observer_study import CONDITIONS, CONTROL, PARENT, RATE, finish, load_model
from root_height_observer import HEIGHT_INDEX
from train import RETAINED_STEPS, START_STEP


CANDIDATE = "pitch_rate_505k_height_consistency"
GROUPS = (PARENT, CONTROL, RATE, CANDIDATE)
PHASES = {"screen": (509_000, 60), "holdout": (509_100, 60)}
UPDATES, BATCH_SIZE, VALIDATION_SIZE = 1_200, 256, 5_000
LEARNING_RATE, NOISE_STD, NOISE_WEIGHT = 1e-5, .05, .25
SUMMARY_NAME = "height_consistency_summary.json"


def runtime():
    info = environment()
    for path in (Path(__file__), Path(height_observer_study.__file__), Path(root_height_observer.__file__)):
        info["source_sha256"][path.name] = digest(path)
    return info


def prepare(reference, replay_protocol, output):
    earlier = read_json(reference)
    if earlier["episode_seed_range"][1] >= PHASES["screen"][0]:
        raise ValueError("Expected an earlier evaluation on disjoint episodes")
    earlier_models = earlier["protocol"]["models"]
    anchors = read_json(replay_protocol)["anchors"]
    if [row["sha256"] for row in anchors] != [row["sha256"] for row in earlier_models[PARENT]]:
        raise ValueError("Replay buffers are not from the matched 500k parents")
    protocol = {
        "runtime": runtime(), "models": {group: earlier_models[group] for group in (PARENT, CONTROL, RATE)},
        "replay_buffers": [
            {"path": str(Path(row["path"]).with_name("final_replay_buffer.pkl")), "sha256": row["replay_sha256"]}
            for row in anchors
        ],
        "training": {"updates": UPDATES, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
                     "clean_loss_weight": 1. - NOISE_WEIGHT, "noisy_loss_weight": NOISE_WEIGHT,
                     "height_coordinate": HEIGHT_INDEX, "noise_std": NOISE_STD,
                     "retained_steps": RETAINED_STEPS, "reserved_diagnostics_steps": VALIDATION_SIZE},
        "episodes": {phase: {"episode_start": start, "episode_count": count, "conditions": CONDITIONS}
                     for phase, (start, count) in PHASES.items()},
        "selection_rule": {
            "clean_return_and_speed_min_vs_teacher": CLEAN_RETENTION_MIN,
            "both_clean_speed_matched_pitch_metrics_lower_than_continuation_control_for_every_seed": True,
            "obs_005_long_inversions": "no more than both the teacher and the 500k parent",
            "obs_010_long_inversions": "no more than the teacher",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    target = output / "protocol.json"
    if target.exists() and read_json(target) != protocol:
        raise ValueError(f"Cannot change an existing protocol: {target}")
    write_json(target, protocol)


def perturb(observations, random):
    noisy = observations.clone()
    noisy[:, HEIGHT_INDEX] += NOISE_STD * torch.randn(len(observations), generator=random)
    return noisy


def checkpoint_dir(output, seed):
    return output / "models" / f"seed_{seed}"


def train_actor(output, protocol, seed):
    path, source_sha256, step = load_model(protocol, RATE, seed)
    replay = protocol["replay_buffers"][seed]
    replay_path = Path(replay["path"])
    if replay["sha256"] != digest(replay_path):
        raise ValueError(f"Replay buffer changed after the protocol was frozen: {replay_path}")
    model = SAC.load(path, device="cpu")
    model.load_replay_buffer(replay_path)
    buffer = model.replay_buffer
    if buffer.pos != START_STEP or buffer.full or buffer.n_envs != 1 or buffer.obs_shape != (17,):
        raise ValueError(f"Unexpected HalfCheetah replay layout: {replay_path}")
    observations = torch.as_tensor(buffer.observations[buffer.pos - RETAINED_STEPS:buffer.pos, 0],
                                   dtype=torch.float32)
    del buffer
    model.replay_buffer = None
    training, validation = observations[:-VALIDATION_SIZE], observations[-VALIDATION_SIZE:]
    actor = model.actor
    teacher = deepcopy(actor).eval().requires_grad_(False)
    actor.train()
    actor.optimizer = torch.optim.Adam(actor.parameters(), lr=LEARNING_RATE)
    random = torch.Generator().manual_seed(81_000 + seed)
    noisy_validation = perturb(validation, torch.Generator().manual_seed(82_000 + seed))
    with torch.no_grad():
        target = teacher(validation, deterministic=True)
        baseline_error = mse_loss(teacher(noisy_validation, deterministic=True), target).item()
    for _ in range(UPDATES):
        raw = training[torch.randint(len(training), (BATCH_SIZE,), generator=random)]
        noisy = perturb(raw, random)
        with torch.no_grad():
            labels = teacher(raw, deterministic=True)
        clean_error = mse_loss(actor(raw, deterministic=True), labels)
        noisy_error = mse_loss(actor(noisy, deterministic=True), labels)
        loss = (1. - NOISE_WEIGHT) * clean_error + NOISE_WEIGHT * noisy_error
        actor.optimizer.zero_grad()
        loss.backward()
        actor.optimizer.step()
    actor.eval()
    with torch.no_grad():
        clean = actor(validation, deterministic=True)
        noisy = actor(noisy_validation, deterministic=True)
        stats = {
            "teacher_noisy_action_mse_vs_teacher_clean": baseline_error,
            "student_clean_action_mse_vs_teacher_clean": mse_loss(clean, target).item(),
            "student_noisy_action_mse_vs_teacher_clean": mse_loss(noisy, target).item(),
            "student_noisy_action_mse_vs_student_clean": mse_loss(noisy, clean).item(),
        }
    destination = checkpoint_dir(output, seed)
    destination.mkdir(parents=True, exist_ok=False)
    checkpoint = destination / "final_model.zip"
    model.save(checkpoint)
    write_json(destination / "completion.json", {
        "seed": seed, "path": str(checkpoint.absolute()), "sha256": digest(checkpoint),
        "step": step, "optimizer_updates": model._n_updates,
        "teacher_model_sha256": source_sha256, "replay_sha256": replay["sha256"],
        "distillation_updates": UPDATES, "validation": stats,
    })
    print(f"Finished teacher consistency updates for seed {seed}", flush=True)


def seal(output, protocol):
    candidates = []
    for seed in TRAINING_SEEDS:
        row = read_json(checkpoint_dir(output, seed) / "completion.json")
        teacher = protocol["models"][RATE][seed]
        if (row["teacher_model_sha256"] != teacher["sha256"] or row["step"] != teacher["step"]
                or row["optimizer_updates"] != teacher["optimizer_updates"]
                or row["replay_sha256"] != protocol["replay_buffers"][seed]["sha256"]
                or row["distillation_updates"] != UPDATES or digest(Path(row["path"])) != row["sha256"]):
            raise ValueError(f"Invalid distillation receipt for seed {seed}")
        candidates.append(row)
    protocol["models"][CANDIDATE] = candidates
    path = output / "evaluation_protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError(f"Cannot change an existing evaluation protocol: {path}")
    write_json(path, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("reference", type=Path)
    setup.add_argument("replay_protocol", type=Path)
    setup.add_argument("output", type=Path)
    for command in ("train", "seal", "evaluate", "summarize"):
        worker = commands.add_parser(command)
        worker.add_argument("output", type=Path)
        if command in ("train", "evaluate"):
            worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
        if command == "evaluate":
            worker.add_argument("group", choices=GROUPS)
        if command in ("evaluate", "summarize"):
            worker.add_argument("--phase", choices=PHASES, default="screen")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.reference, args.replay_protocol, args.output)
        return
    evaluating = args.command in ("evaluate", "summarize")
    protocol = read_json(args.output / ("evaluation_protocol.json" if evaluating else "protocol.json"))
    if protocol["runtime"] != runtime():
        raise ValueError("Source or runtime differs from the frozen protocol")
    if args.command == "train":
        train_actor(args.output, protocol, args.seed)
    elif args.command == "seal":
        seal(args.output, protocol)
    else:
        if args.phase == "holdout" and not read_json(args.output / "screen" / SUMMARY_NAME)["qualifies"]:
            raise ValueError("The screening result did not meet the holdout criteria")
        if args.command == "evaluate":
            evaluate_checkpoint(args.output / args.phase, args.group, args.seed,
                                load_model(protocol, args.group, args.seed), **protocol["episodes"][args.phase])
        else:
            finish(args.output, protocol, args.phase, candidate=CANDIDATE,
                   filename=SUMMARY_NAME, allow_stress_tie=True)


if __name__ == "__main__":
    main()
