"""Short MuJoCo action search from recorded inversion states."""

import argparse
from contextlib import closing, contextmanager
from functools import partial
import math
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout as native_rollout

from baseline.baseline_core import GaussianObservationNoise, make_env
from continuation_curve import digest, read_json, write_json
from recovery_env import MAX_STEPS, UPRIGHT_STEPS, RecoveryEnv
from recovery_study import BENCHMARK_SEED_START, NOISE_STD, load_states
from trajectory_metrics import DT


STEPS_PER_BLOCK = 5
POPULATION = 96
ELITES = 12
ITERATIONS = 6
RANDOM_SEED = 84_900


def case_indices(manifest):
    first = {}
    for index, state in enumerate(manifest["snapshots"]):
        source = (state["source_training_seed"], state["source_episode_seed"], state["source_group"])
        first.setdefault(source, index)
    return tuple(first.values())


def rollout(sim, data, initial, velocity, actions, pitch_index, upright_steps=UPRIGHT_STEPS):
    mujoco.mj_resetData(sim.model, data)
    data.qpos[:] = initial
    data.qvel[:] = velocity
    mujoco.mj_forward(sim.model, data)
    maximum_alignment, alignment_sum, energy = -1., 0., 0.
    upright, longest = 0, 0
    for step, action in enumerate(actions, start=1):
        previous = data.qpos[0]
        data.ctrl[:] = action
        mujoco.mj_step(sim.model, data, nstep=sim.frame_skip)
        alignment = math.cos(data.qpos[pitch_index])
        speed = (data.qpos[0] - previous) / DT
        upright = upright + 1 if alignment >= math.sqrt(.5) and speed >= 1. else 0
        longest = max(longest, upright)
        if upright >= upright_steps:
            return 10. + (MAX_STEPS - step) / MAX_STEPS, step
        maximum_alignment = max(maximum_alignment, alignment)
        alignment_sum += alignment
        energy += float(np.dot(action, action))
    return maximum_alignment + .25 * alignment_sum / len(actions) + .05 * longest - .003 * energy / len(actions), None


def score_native(sim, data, initial, velocity, actions, pitch_index, upright_steps=UPRIGHT_STEPS, *, advance=None):
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    mujoco.mj_resetData(sim.model, data)
    data.qpos[:] = initial
    data.qvel[:] = velocity
    mujoco.mj_forward(sim.model, data)
    state = np.empty(mujoco.mj_stateSize(sim.model, spec))
    mujoco.mj_getState(sim.model, data, state, spec)
    controls = np.repeat(actions, sim.frame_skip, axis=1)
    if advance is None:
        advance = partial(native_rollout.rollout, sim.model, data)
    frames, _ = advance(state, controls, initial_warmstart=data.qacc_warmstart.copy())
    # The full physics vector starts with time, then qpos and qvel.
    positions = frames[:, sim.frame_skip - 1::sim.frame_skip, 1:1 + sim.model.nq]
    speed = np.diff(positions[:, :, 0], prepend=initial[0], axis=1) / DT
    alignment = np.cos(positions[:, :, pitch_index])
    upright = (alignment >= math.sqrt(.5)) & (speed >= 1.)
    steps = np.arange(1, alignment.shape[1] + 1)
    consecutive = steps - np.maximum.accumulate(np.where(upright, 0, steps), axis=1)
    successful = consecutive >= upright_steps
    first_success = np.where(successful.any(axis=1), np.argmax(successful, axis=1) + 1, 0)
    score = (
        alignment.max(axis=1) + .25 * alignment.mean(axis=1) + .05 * consecutive.max(axis=1)
        - .003 * np.square(actions).sum(axis=2).mean(axis=1)
    )
    score = np.where(first_success > 0, 10. + (MAX_STEPS - first_success) / MAX_STEPS, score)
    return score, first_success


def search(env, positions, velocities, index):
    return search_once(env, positions[index], velocities[index], RANDOM_SEED + index)


@contextmanager
def batch_simulator(model, threads):
    if threads == 1:
        yield None
        return
    with native_rollout.Rollout(nthread=threads) as pool:
        copies = [mujoco.MjData(model) for _ in range(threads)]
        yield partial(pool.rollout, model, copies)


def search_once(
    env, position, velocity, seed, *, horizon=MAX_STEPS, warm=None, probe_early_success=True,
    upright_steps=UPRIGHT_STEPS, threads=1,
):
    sim = env.unwrapped
    if sim.dt != DT or sim.action_space.shape != (6,) or not 0 < horizon <= MAX_STEPS or horizon % STEPS_PER_BLOCK:
        raise ValueError("Expected the frozen HalfCheetah control interval and action space")
    pitch_index = int(sim.model.joint("rooty").qposadr[0])
    initial = position.copy()
    initial[0] = 0.
    data = mujoco.MjData(sim.model)
    rng = np.random.default_rng(seed)
    best_score, best_step, best_actions = -np.inf, None, None
    if warm is None:
        average = np.zeros((horizon // STEPS_PER_BLOCK, sim.model.nu))
    else:
        if warm.shape != (horizon, sim.model.nu):
            raise ValueError("Warm start must span the remaining planning horizon")
        best_score, best_step = rollout(sim, data, initial, velocity, warm, pitch_index, upright_steps)
        if best_step is not None:
            return best_score, best_step, warm, 0
        best_actions = warm
        average = warm[::STEPS_PER_BLOCK].copy()
    spread = np.full_like(average, .9)
    with batch_simulator(sim.model, threads) as advance:
        for iteration in range(1, ITERATIONS + 1):
            samples = np.clip(rng.normal(average, spread, size=(POPULATION, *average.shape)), -1., 1.)
            expanded = np.repeat(samples, STEPS_PER_BLOCK, axis=1)
            if probe_early_success and iteration == 1 and horizon >= 2 * upright_steps:
                prefix = horizon // 2
                scores, steps = score_native(
                    sim, data, initial, velocity, expanded[:, :prefix], pitch_index, upright_steps, advance=advance,
                )
                # Earlier success outranks any candidate that only succeeds after the prefix.
                if not np.any(steps):
                    scores, steps = score_native(
                        sim, data, initial, velocity, expanded, pitch_index, upright_steps, advance=advance,
                    )
            else:
                scores, steps = score_native(
                    sim, data, initial, velocity, expanded, pitch_index, upright_steps, advance=advance,
                )
            best_index = int(np.argmax(scores))
            if scores[best_index] > best_score:
                best_score = float(scores[best_index])
                best_step = int(steps[best_index]) or None
                best_actions = expanded[best_index].copy()
            if best_step is not None:
                break
            elite = samples[np.argsort(scores)[-ELITES:]]
            average = .25 * average + .75 * elite.mean(axis=0)
            spread = np.maximum(.12, .25 * spread + .75 * elite.std(axis=0))
    return best_score, best_step, best_actions, iteration


def replay(env, index, actions):
    env.reset(seed=RANDOM_SEED + index, options={"state_index": index})
    for step, action in enumerate(actions, start=1):
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return step if info["recovery_success"] else None


def evaluate_case(states, output, case, noise_trial=None):
    manifest = read_json(states)
    positions, velocities = load_states(states)
    indices = case_indices(manifest)
    index = indices[case]
    raw = make_env("HalfCheetah-v5", seed=RANDOM_SEED + index, reset_noise_scale=.1)
    with closing(RecoveryEnv(raw, positions, velocities)) as env:
        if noise_trial is None:
            score, searched, actions, iterations = search(env, positions, velocities, index)
        else:
            measured = GaussianObservationNoise(env, NOISE_STD)
            observation, _ = measured.reset(
                seed=BENCHMARK_SEED_START + index + 100 * noise_trial, options={"state_index": index},
            )
            if observation.shape != (17,):
                raise ValueError("Expected the HalfCheetah policy observation layout")
            position = np.r_[0., observation[:8]]
            velocity = observation[8:]
            score, searched, actions, iterations = search_once(env, position, velocity, RANDOM_SEED + index)
        reproduced = replay(env, index, actions)
    if reproduced is not None:
        np.savez_compressed(output / f"case{case}_actions.npz", actions=actions[:reproduced])
    write_json(output / f"case{case}.json", {
        "case": case, "state_manifest_sha256": digest(states), "state_index": index,
        "noise_trial": noise_trial,
        **manifest["snapshots"][index], "best_score": score, "iterations": iterations,
        "simulated_recovery_steps": searched, "gym_replay_recovery_steps": reproduced,
    })
    print(f"Case {case} recovered in {reproduced} steps" if reproduced is not None
          else f"Case {case} did not recover within the search budget")


def finish(states, output, noise_trial=None):
    count = len(case_indices(read_json(states)))
    reports = [read_json(output / f"case{case}.json") for case in range(count)]
    if any(report["state_manifest_sha256"] != digest(states) or report.get("noise_trial") != noise_trial
           for report in reports):
        raise ValueError("Action search workers used different physical states or observation draws")
    path = output / "recovery_action_search_summary.json"
    write_json(path, {
        "cases_tested": count, "cases_with_replayed_recovery": sum(
            report["gym_replay_recovery_steps"] is not None for report in reports
        ),
        "noise_trial": noise_trial, "planning_observation_std": NOISE_STD if noise_trial is not None else 0.,
        "search": {"iterations": ITERATIONS, "population_per_iteration": POPULATION,
                   "steps_per_action_block": STEPS_PER_BLOCK, "max_episode_steps": MAX_STEPS},
        "cases": reports,
    })
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("states", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", type=int)
    group.add_argument("--count", action="store_true")
    parser.add_argument("--noise-trial", type=int, choices=range(3))
    args = parser.parse_args()
    if args.count:
        print(len(case_indices(read_json(args.states))))
    elif args.case is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        evaluate_case(args.states, args.output, args.case, args.noise_trial)
    else:
        finish(args.states, args.output, args.noise_trial)


if __name__ == "__main__":
    main()
