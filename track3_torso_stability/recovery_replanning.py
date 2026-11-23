"""Replan short recovery actions using only noisy HalfCheetah observations."""

import argparse
from contextlib import closing
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from continuation_curve import digest, read_json, write_json
from height_observer_study import PARENT, RATE
from recovery_action_search import RANDOM_SEED, case_indices, search_once
from recovery_env import UPRIGHT_STEPS
from recovery_probe import load_checkpoint
from recovery_study import BENCHMARK_SEED_START, MAX_STEPS, load_states, recovery_env_for, source_models


REPLAN_INTERVAL = 10
PLAN_UPDATES = 4
NOISE_TRIALS = 3
GROUPS = ("parent", "pitch_rate", "replanning")


class RecoveryPlanner:
    def __init__(self, env, seed, upright_steps=UPRIGHT_STEPS, threads=1):
        self.env = env
        self.seed = seed
        self.upright_steps = upright_steps
        self.threads = threads
        self.actions = None
        self.compute_seconds = 0.

    def action(self, observation, step):
        if step % REPLAN_INTERVAL == 0 and step // REPLAN_INTERVAL < PLAN_UPDATES:
            start = perf_counter()
            position, velocity = np.r_[0., observation[:8]], observation[8:]
            _, _, self.actions, _ = search_once(
                self.env, position, velocity, self.seed + step, horizon=MAX_STEPS - step, warm=self.actions,
                upright_steps=self.upright_steps, threads=self.threads,
            )
            self.compute_seconds += perf_counter() - start
        action = self.actions[0]
        self.actions = self.actions[1:]
        return action


def run_episode(env, index, noise_seed, choose_action):
    observation, _ = env.reset(seed=noise_seed, options={"state_index": index})
    for step in range(MAX_STEPS):
        action = choose_action(observation, step)
        observation, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return {"success": bool(info["recovery_success"]), "steps": step + 1,
            "terminal_speed_m_s": info["recovery_forward_velocity"]}


def evaluate_case(states, output, case, threads=1):
    manifest = read_json(states)
    index = case_indices(manifest)[case]
    source = Path(manifest["source_summary"])
    if digest(source) != manifest["source_summary_sha256"]:
        raise ValueError(f"Source rollouts differ from the held manifest: {source}")
    seed = manifest["snapshots"][index]["source_training_seed"]
    report = read_json(source)
    parents = {}
    for group, label in ((PARENT, "parent"), (RATE, "pitch_rate")):
        ref = source_models(report, group)[seed]
        parents[label] = load_checkpoint(Path(ref["path"]), ref["sha256"], ref["step"])
    trials = []
    with closing(recovery_env_for(load_states(states), BENCHMARK_SEED_START)) as env:
        for trial in range(NOISE_TRIALS):
            noise_seed = BENCHMARK_SEED_START + index + 100 * trial
            outcomes = {}
            for label, policy in parents.items():
                outcomes[label] = run_episode(
                    env, index, noise_seed, lambda obs, _step: policy.predict(obs, deterministic=True)[0],
                )
            planner = RecoveryPlanner(env, RANDOM_SEED + index, threads=threads)
            outcomes["replanning"] = run_episode(env, index, noise_seed, planner.action)
            outcomes["replanning"]["planning_seconds"] = planner.compute_seconds
            trials.append({"trial": trial, "noise_seed": noise_seed, "outcomes": outcomes})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"case{case}.json", {
        "case": case, "state_index": index, "states_sha256": digest(states), "threads": threads,
        **manifest["snapshots"][index], "trials": trials,
    })


def finish(states, output, open_loop):
    count = len(case_indices(read_json(states)))
    reports = [read_json(output / f"case{case}.json") for case in range(count)]
    if any(report["states_sha256"] != digest(states) for report in reports):
        raise ValueError("Recovery trials used different state manifests")
    (threads,) = {report.get("threads", 1) for report in reports}
    reference = read_json(open_loop)
    for trial in reference["noisy_observation_trials"]:
        if [row["state_index"] for row in trial["cases"]] != [row["state_index"] for row in reports]:
            raise ValueError("Open-loop and feedback trials must use the same initial states")
    all_trials = [trial for report in reports for trial in report["trials"]]
    results = {group: sum(trial["outcomes"][group]["success"] for trial in all_trials) for group in GROUPS}
    results["open_loop"] = reference["noisy_recoveries"]
    path = output / "recovery_replanning_summary.json"
    write_json(path, {
        "total_trials": len(all_trials), "success_count": results,
        "max_plan_updates": PLAN_UPDATES, "replan_interval_steps": REPLAN_INTERVAL, "threads": threads,
        "mean_planning_seconds": mean(trial["outcomes"]["replanning"]["planning_seconds"] for trial in all_trials),
        "open_loop_summary_sha256": digest(open_loop), "cases": reports,
    })
    print(results)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("states", type=Path)
    parser.add_argument("output", type=Path)
    sub = parser.add_mutually_exclusive_group(required=True)
    sub.add_argument("--case", type=int)
    sub.add_argument("--open-loop", type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=1)
    args = parser.parse_args()
    if args.case is not None:
        evaluate_case(args.states, args.output, args.case, args.threads)
    else:
        finish(args.states, args.output, args.open_loop)


if __name__ == "__main__":
    main()
