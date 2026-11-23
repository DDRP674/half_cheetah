"""Evaluate matched fine-tuning branches on the original HalfCheetah task."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from stable_baselines3 import SAC

from baseline.baseline_core import evaluate_policy_episodes, make_env
from train import ABLATION_METHODS, METHOD_COSTS, PILOT_METHODS, PARENT, START_STEP, parent_run
from trajectory_metrics import match_speed, match_speed_groups, upright_samples, wrapped_pitch


EPISODE_START = 503_000
EPISODE_COUNT = 30
CONDITIONS = {"clean": (.1, 0.), "reset_02": (.2, 0.), "obs_005": (.1, .05)}
GROUPS = ("fixed_0p3", "parent", *PILOT_METHODS)
ABLATION_PAIRS = (
    ("control", "pitch_rate_only"),
    ("control", "inversion_only"),
    ("control", "torso_cost"),
    ("pitch_rate_only", "torso_cost"),
    ("inversion_only", "torso_cost"),
)
METRICS = (
    "return", "forward_reward", "control_cost", "mean_x_velocity", "mean_action_change_l2",
    "pitch_abs_p90_deg", "pitch_abs_change_deg_s", "upright_forward_fraction",
)


def models(reference, output, method, seed):
    if method in METHOD_COSTS:
        folder = output / "training" / method / f"seed_{seed}"
        receipt = json.loads((folder / "completion.json").read_text())
        target = folder / "final_model.zip"
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == receipt["model_sha256"]
        return target, digest, START_STEP + receipt["fine_tune_steps"]
    folder = parent_run(reference, seed, "smooth_0p3" if method == "fixed_0p3" else PARENT)
    target = folder / "models" / "final_model.zip"
    return target, hashlib.sha256(target.read_bytes()).hexdigest(), START_STEP


def evaluate(
    args, *, episode_start=EPISODE_START, episode_count=EPISODE_COUNT,
    conditions=CONDITIONS, model_root=None,
):
    checkpoint = models(
        args.reference, model_root if model_root is not None else args.output, args.method, args.seed,
    )
    evaluate_checkpoint(args.output, args.method, args.seed, checkpoint,
                        episode_start=episode_start, episode_count=episode_count, conditions=conditions)


def evaluate_checkpoint(
    output, group, seed, checkpoint, *, episode_start, episode_count, conditions, wrap_env=None, wrap_policy=None,
):
    model_file, digest, step_budget = checkpoint
    model = SAC.load(model_file, device="cpu")
    assert model.num_timesteps == step_budget
    if wrap_policy is not None:
        model = wrap_policy(model)
    destination = output / "evaluation"
    destination.mkdir(parents=True, exist_ok=True)
    episode_ids = list(range(episode_start, episode_start + episode_count))
    for condition, (reset_noise, obs_noise) in conditions.items():
        name = f"{group}-seed{seed}-{condition}"
        target = destination / f"{name}.json"
        trace_path = target.with_suffix(".npz")
        spec = {"condition": condition, "checkpoint_step": step_budget,
                "reset_noise_scale": reset_noise, "base_observation_noise_std": obs_noise,
                "wraps_environment": wrap_env is not None, "wraps_policy": wrap_policy is not None}
        if target.exists():
            previous = json.loads(target.read_text())
            if (previous["model_sha256"] != digest
                    or [row["episode_seed"] for row in previous["episodes"]] != episode_ids
                    or previous.get("evaluation_spec", spec) != spec):
                raise ValueError(f"Existing evaluation has a different checkpoint, episode set or condition: {target}")
            if trace_path.is_file():
                expected_trace_hash = previous.get("trace_sha256")
                if expected_trace_hash is None:
                    continue
                with trace_path.open("rb") as trace:
                    if hashlib.file_digest(trace, "sha256").hexdigest() == expected_trace_hash:
                        continue
        def env_factory():
            env = make_env(
                "HalfCheetah-v5", seed=episode_start, reset_noise_scale=reset_noise,
                observation_noise_std=obs_noise,
            )
            return wrap_env(env) if wrap_env is not None else env

        episodes, steps = evaluate_policy_episodes(
            model, env_factory,
            n_episodes=episode_count, seed_start=episode_start,
            condition=condition, checkpoint_step=step_budget,
        )
        traces = np.asarray([
            [[row[key] for key in ("x_velocity", "x_position", "torso_pitch", "action_delta_l2")]
             for row in entries]
            for _, entries in itertools.groupby(steps, key=lambda row: row["episode_seed"])
        ])
        assert traces.shape == (episode_count, 1000, 4)
        pitch = wrapped_pitch(traces)[:, 100:]
        angular_change = (np.diff(pitch, axis=1) + 180) % 360 - 180
        normal = (np.abs(pitch) <= 45) & (traces[:, 100:, 0] >= 1)
        for index, row in enumerate(episodes):
            assert row["episode_seed"] == episode_ids[index] and row["episode_length"] == 1000
            row["pitch_abs_p90_deg"] = float(np.quantile(np.abs(pitch[index]), .9))
            row["pitch_abs_change_deg_s"] = float(np.mean(np.abs(angular_change[index])) / .05)
            row["upright_forward_fraction"] = float(np.mean(normal[index]))
        staged_trace = trace_path.with_suffix(".npz.tmp")
        with staged_trace.open("wb") as trace:
            np.savez_compressed(trace, traces=traces)
        with staged_trace.open("rb") as trace:
            trace_hash = hashlib.file_digest(trace, "sha256").hexdigest()
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "model_sha256": digest, "evaluation_spec": spec, "trace_sha256": trace_hash, "episodes": episodes,
        }, allow_nan=False) + "\n")
        staged_trace.replace(trace_path)
        tmp.replace(target)
        print(f"Evaluated {name}", flush=True)


def summarize(
    output, ablation=False, *, episode_start=EPISODE_START, episode_count=EPISODE_COUNT,
    conditions=CONDITIONS, groups=None, pairs=None,
):
    destination = output / "evaluation"
    if groups is None:
        groups = ABLATION_METHODS if ablation else GROUPS
    if pairs is None:
        pairs = ABLATION_PAIRS if ablation else tuple(
            (method, "torso_cost") for method in GROUPS if method != "torso_cost"
        )
    episode_ids = list(range(episode_start, episode_start + episode_count))
    report = {"episode_seed_range": [episode_ids[0], episode_ids[-1]],
              "conditions": conditions, "groups": {}, "matched_speed": {}}
    for method in groups:
        report["groups"][method] = {}
        for condition in conditions:
            seeds = []
            for seed in range(3):
                study = json.loads((destination / f"{method}-seed{seed}-{condition}.json").read_text())
                episodes = study["episodes"]
                assert [r["episode_seed"] for r in episodes] == episode_ids
                seeds.append({"training_seed": seed, "checkpoint_step": episodes[0]["checkpoint_step"],
                              "model_sha256": study["model_sha256"],
                              **{m: mean(r[m] for r in episodes) for m in METRICS},
                              "long_inversions": sum(r["upside_down_fraction"] > .1 for r in episodes)})
            report["groups"][method][condition] = {
                "seeds": seeds, "mean": {m: mean(r[m] for r in seeds) for m in METRICS},
                "seed_sd": {m: stdev(r[m] for r in seeds) for m in METRICS},
                "long_inversions": sum(r["long_inversions"] for r in seeds),
            }
    for condition in conditions:
        cells = []
        for seed in range(3):
            samples = {}
            for method in groups:
                with np.load(destination / f"{method}-seed{seed}-{condition}.npz") as array:
                    trace = array["traces"]
                samples[method] = upright_samples(trace, wrapped_pitch(trace), 45, 1, 100)
            cell = {"training_seed": seed, **{
                f"{candidate}_vs_{reference}": match_speed(samples[reference], samples[candidate])
                for reference, candidate in pairs
            }}
            if ablation:
                cell["four_group_comparison"] = match_speed_groups(samples)
            cells.append(cell)
        report["matched_speed"][condition] = cells
    temporary = output / "summary.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "summary.json")
    print(f"Wrote {output / 'summary.json'}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=("fixed_0p3", "parent", *METHOD_COSTS))
    parser.add_argument("--seed", type=int, choices=range(3))
    parser.add_argument("--ablation", action="store_true", help="Summarize the four ablation groups.")
    args = parser.parse_args()
    if args.method is None and args.seed is None:
        summarize(args.output, args.ablation)
    elif args.method is not None and args.seed is not None:
        evaluate(args)
    else:
        parser.error("--method and --seed are required together")
