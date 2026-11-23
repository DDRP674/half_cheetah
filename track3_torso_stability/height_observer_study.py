"""Evaluate a root-height observer with frozen HalfCheetah policies on fresh episodes."""

import argparse
from pathlib import Path
from statistics import mean

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC

import root_height_observer
from baseline.baseline_core import evaluate_policy_episodes, make_env
from confirm import CLEAN_RETENTION_MIN, paired_inversions
from continuation_curve import TRAINING_SEEDS, digest, environment, read_json, write_json
from evaluate import evaluate_checkpoint, summarize
from root_height_observer import (
    DETECTION_WINDOW, HEIGHT_INDEX, MEASUREMENT_GAIN, OUTLIERS_TO_ACTIVATE, QUIET_STEPS_TO_DEACTIVATE,
    VERTICAL_VELOCITY_INDEX, GatedRootHeightObserver, RootHeightObserver, height_change,
)


PARENT = "parent_500k"
CONTROL = "control_505k"
RATE = "pitch_rate_505k"
OBSERVER = "pitch_rate_505k_height_observer"
GROUPS = (PARENT, CONTROL, RATE, OBSERVER)
CONDITIONS = {"clean": [.1, 0.], "obs_005": [.1, .05], "obs_010": [.1, .10]}
PHASES = {"screen": (507_000, 60), "holdout": (507_100, 60)}
GATED_PHASES = {"screen": (508_000, 60), "holdout": (508_100, 60)}
CALIBRATION_START, CALIBRATION_COUNT = 61_200, 8
CALIBRATION_QUANTILE = 0.999
MIN_INNOVATION_THRESHOLD = 0.01
PITCH_METRICS = ("pitch_abs_p90_deg", "pitch_abs_change_deg_s")
RETENTION_METRICS = ("return", "mean_x_velocity")


def runtime():
    info = environment()
    for path in (Path(__file__), Path(root_height_observer.__file__)):
        info["source_sha256"][path.name] = digest(path)
    return info


def load_model(protocol, group, seed):
    model = protocol["models"][group][seed]
    path = Path(model["path"])
    if digest(path) != model["sha256"]:
        raise ValueError(f"Model differs from the frozen protocol: {path}")
    return path, model["sha256"], model["step"]


class RecordHeightInnovations(gym.ObservationWrapper):
    def __init__(self, env, residuals):
        super().__init__(env)
        self.residuals = residuals
        self.previous = None

    def reset(self, *, seed=None, options=None):
        self.previous = None
        return super().reset(seed=seed, options=options)

    def observation(self, observation):
        height, velocity = (float(observation[i]) for i in (HEIGHT_INDEX, VERTICAL_VELOCITY_INDEX))
        if self.previous is not None:
            old_height, old_velocity = self.previous
            self.residuals.append(abs(height - old_height - height_change(old_velocity, velocity)))
        self.previous = height, velocity
        return observation


def calibrate(previous, destination):
    report = read_json(previous)
    (point,) = report["protocol"]["comparisons"]
    models = report["protocol"]["groups"][point["pitch_rate_only"]]
    quantiles = []
    for model in models:
        path = Path(model["path"])
        if digest(path) != model["sha256"]:
            raise ValueError(f"Model differs from the prior evaluation: {path}")
        policy = SAC.load(path, device="cpu")
        residuals = []
        evaluate_policy_episodes(
            policy, lambda: RecordHeightInnovations(
                make_env("HalfCheetah-v5", seed=CALIBRATION_START, reset_noise_scale=.1), residuals,
            ),
            n_episodes=CALIBRATION_COUNT, seed_start=CALIBRATION_START, condition="clean",
            checkpoint_step=model["step"],
        )
        quantiles.append({"training_seed": model["seed"], "sample_count": len(residuals),
                          "quantile_value": float(np.quantile(residuals, CALIBRATION_QUANTILE)),
                          "maximum": max(residuals)})
    write_json(destination, {
        "source_summary_sha256": digest(previous),
        "episode_seed_range": [CALIBRATION_START, CALIBRATION_START + CALIBRATION_COUNT - 1],
        "innovation_quantile": CALIBRATION_QUANTILE, "minimum_threshold": MIN_INNOVATION_THRESHOLD,
        "per_seed": quantiles, "threshold": max(MIN_INNOVATION_THRESHOLD, *(r["quantile_value"] for r in quantiles)),
        "runtime": runtime(),
    })


def prepare(previous, diagnostics, output, calibration=None):
    reference = read_json(previous)
    diagnosis = read_json(diagnostics)
    if diagnosis["summary"] != str(previous.absolute()) or len(diagnosis["cases"]) == 0:
        raise ValueError("Expected the diagnostic replay of this previous evaluation")
    if reference["episode_seed_range"][1] >= PHASES["screen"][0]:
        raise ValueError("Expected the previous evaluation to precede the new episode set")
    (point,) = reference["protocol"]["comparisons"]
    if point["step"] != 505_000:
        raise ValueError("Expected the confirmed 505k posture-checkpoint comparison")
    previous_models = reference["protocol"]["groups"]
    observer = {"height_coordinate": HEIGHT_INDEX, "height_velocity_coordinate": VERTICAL_VELOCITY_INDEX,
                "measurement_gain": MEASUREMENT_GAIN}
    phases = PHASES
    if calibration is not None:
        calibrated = read_json(calibration)
        if calibrated["source_summary_sha256"] != digest(previous) or calibrated["runtime"] != runtime():
            raise ValueError("Calibration does not match the frozen models, source and runtime")
        observer.update({
            "gate": {"threshold": calibrated["threshold"], "window": DETECTION_WINDOW,
                     "activation_outliers": OUTLIERS_TO_ACTIVATE, "quiet_steps_to_disable": QUIET_STEPS_TO_DEACTIVATE},
            "calibration_sha256": digest(calibration),
        })
        phases = GATED_PHASES
    protocol = {
        "runtime": runtime(),
        "models": {
            PARENT: previous_models["parent_500k"], CONTROL: previous_models[point["control"]],
            RATE: previous_models[point["pitch_rate_only"]], OBSERVER: previous_models[point["pitch_rate_only"]],
        },
        "episodes": {phase: {"episode_start": start, "episode_count": count, "conditions": CONDITIONS}
                     for phase, (start, count) in phases.items()},
        "observer": observer,
        "selection_rule": {
            "clean_return_and_speed_min_vs_unfiltered": CLEAN_RETENTION_MIN,
            "clean_matched_speed_pitch_metrics_lower_vs_original_reward_control_for_each_seed": list(PITCH_METRICS),
            "obs_005_long_inversions": "no more than both the unfiltered 505k model and the 500k parent",
            "obs_010_long_inversions": (
                "no more than the unfiltered 505k model" if calibration is not None
                else "fewer than the unfiltered 505k model"
            ),
        },
        "diagnostic_sha256": digest(diagnostics),
    }
    for group in GROUPS:
        for seed in TRAINING_SEEDS:
            load_model(protocol, group, seed)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "protocol.json"
    if target.exists() and read_json(target) != protocol:
        raise ValueError(f"Cannot change an existing protocol: {target}")
    write_json(target, protocol)


def finish(output, protocol, phase, *, candidate=OBSERVER, filename="height_observer_summary.json",
           allow_stress_tie=False, require_primary_noise_gain=False):
    target = output / phase
    options = protocol["episodes"][phase]
    group_names = (PARENT, CONTROL, RATE, candidate)
    pairs = ((CONTROL, RATE), *((group, candidate) for group in (CONTROL, RATE, PARENT)))
    raw = {}
    for group in group_names:
        for seed in TRAINING_SEEDS:
            _, sha256, _ = load_model(protocol, group, seed)
            for condition in options["conditions"]:
                name = f"{group}-seed{seed}-{condition}"
                path = target / "evaluation" / f"{name}.json"
                if read_json(path)["model_sha256"] != sha256:
                    raise ValueError(f"Evaluation differs from the frozen model hash: {path}")
                raw[name] = {"episodes_sha256": digest(path), "traces_sha256": digest(path.with_suffix(".npz"))}
    report = summarize(target, groups=group_names, pairs=pairs, **options)
    groups = report["groups"]
    retained = {key: groups[candidate]["clean"]["mean"][key] / groups[RATE]["clean"]["mean"][key]
                for key in RETENTION_METRICS}
    pitch = [row[f"{candidate}_vs_{CONTROL}"] for row in report["matched_speed"]["clean"]]
    noise_counts = {
        condition: {group: groups[group][condition]["long_inversions"] for group in group_names}
        for condition in ("obs_005", "obs_010")
    }
    checks = {
        "clean_return_and_speed_retained": min(retained.values()) >= CLEAN_RETENTION_MIN,
        "clean_pitch_metrics_lower_than_control_for_every_seed": all(
            row["paired_episodes"] > 0 and all(row["candidate"][key] < row["reference"][key] for key in PITCH_METRICS)
            for row in pitch
        ),
        "obs_005_no_more_inversions_than_parent_or_unfiltered": noise_counts["obs_005"][candidate]
        <= min(noise_counts["obs_005"][PARENT], noise_counts["obs_005"][RATE]),
    }
    if allow_stress_tie:
        checks["obs_010_no_more_inversions_than_unfiltered"] = (
            noise_counts["obs_010"][candidate] <= noise_counts["obs_010"][RATE]
        )
    else:
        checks["obs_010_fewer_inversions_than_unfiltered"] = (
            noise_counts["obs_010"][candidate] < noise_counts["obs_010"][RATE]
        )
    if require_primary_noise_gain:
        noisy_retention = {key: groups[candidate]["obs_005"]["mean"][key] / groups[RATE]["obs_005"]["mean"][key]
                           for key in RETENTION_METRICS}
        checks["obs_005_return_and_speed_retained"] = min(noisy_retention.values()) >= CLEAN_RETENTION_MIN
        checks["obs_005_fewer_inversions_than_unfiltered"] = noise_counts["obs_005"][candidate] < noise_counts["obs_005"][RATE]
        report["obs_005_retention_vs_unfiltered"] = noisy_retention
    report["checks"], report["qualifies"] = checks, all(checks.values())
    report["clean_retention_vs_unfiltered"] = retained
    report["clean_matched_speed_means_vs_control"] = {
        key: {side: mean(row[side][key] for row in pitch) for side in ("reference", "candidate")}
        for key in (*PITCH_METRICS, "mean_speed_m_s")
    } if all(row["paired_episodes"] > 0 for row in pitch) else None
    report["noise_inversion_counts"] = noise_counts
    report["paired_prolonged_inversions"] = {
        condition: {
            f"{candidate}_vs_{reference}": paired_inversions(
                target, reference, candidate, episode_start=options["episode_start"],
                episode_count=options["episode_count"], condition=condition,
            ) for reference in (PARENT, RATE)
        } for condition in noise_counts
    }
    report["protocol"], report["raw_evaluation_sha256"] = protocol, raw
    path = target / filename
    write_json(path, report)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("previous", type=Path)
    setup.add_argument("diagnostics", type=Path)
    setup.add_argument("output", type=Path)
    setup.add_argument("--calibration", type=Path)
    calibration = commands.add_parser("calibrate-gated")
    calibration.add_argument("previous", type=Path)
    calibration.add_argument("destination", type=Path)
    for command in ("evaluate", "summarize"):
        worker = commands.add_parser(command)
        worker.add_argument("output", type=Path)
        worker.add_argument("--phase", choices=PHASES, default="screen")
        if command == "evaluate":
            worker.add_argument("seed", type=int, choices=TRAINING_SEEDS)
            worker.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.previous, args.diagnostics, args.output, args.calibration)
        return
    if args.command == "calibrate-gated":
        calibrate(args.previous, args.destination)
        return
    protocol = read_json(args.output / "protocol.json")
    if protocol["runtime"] != runtime():
        raise ValueError("Information about the source or runtime differs from the frozen protocol")
    if args.phase == "holdout" and not read_json(args.output / "screen" / "height_observer_summary.json")["qualifies"]:
        raise ValueError("The screening result did not meet the holdout criteria")
    if args.command == "summarize":
        finish(args.output, protocol, args.phase, allow_stress_tie="gate" in protocol["observer"])
        return
    wrap = None
    if args.group == OBSERVER:
        gate = protocol["observer"].get("gate")
        wrap = RootHeightObserver if gate is None else lambda env: GatedRootHeightObserver(env, gate["threshold"])
    evaluate_checkpoint(args.output / args.phase, args.group, args.seed,
                        load_model(protocol, args.group, args.seed), wrap_env=wrap, **protocol["episodes"][args.phase])


if __name__ == "__main__":
    main()
