"""Paired HalfCheetah checkpoint, observation-mask and torque-pulse rollouts."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

import high_speed_continuation as continuation
from baseline.baseline_core import GaussianObservationNoise, make_env
from continuation_curve import checkpoint, digest, read_json, write_json
from train import parent_run
from trajectory_metrics import DT


HISTORY = ("sac_250k", "sac_300k", "sac_500k", "smooth_500k")
IMPULSE_GROUPS = ("sac_500k", "smooth_500k", "clean_r00", "clean_r10", "course_control", "course_rate")
PULSE_AT = 200
TORQUES = (-160, -80, -40, 0, 40, 80, 160)
STEPS = 1000
EPISODES = {"history": (500_000, 30), "mask": (500_000, 30),
            "continuation": (519_000, 60), "impulse": (519_200, 40)}
CHANNELS = {
    "root_pose": (0, 1), "joint_angles": tuple(range(2, 8)),
    "root_velocity": (8, 9, 10), "joint_velocity": tuple(range(11, 17)),
    "height": (0,), "pitch_rate": (10,),
}
MASKS = ("full", "clean", *(f"{op}_{group}" for group in CHANNELS for op in ("only", "drop")),
         *(f"preflip_drop_{group}" for group in ("root_pose", "joint_angles", "root_velocity", "joint_velocity")))
PRE_FLIP_EPISODE = 500_029
PRE_FLIP_START, PRE_FLIP_STOP = 270, 310
COLUMNS = ("speed", "x_position", "pitch_rad", "action_change_l2", "return", "forward_reward", "control_cost",
           "pitch_rate_rad_s", "action0", "action1", "action2", "action3", "action4", "action5")


class NoiseMask(GaussianObservationNoise):
    def __init__(self, env, mode):
        super().__init__(env, .05)
        self.mode = mode
        self.frame = 0

    def reset(self, *, seed=None, options=None):
        self.frame = 0
        return super().reset(seed=seed, options=options)

    def observation(self, observation):
        if self.frame == 0:
            data = self.env.unwrapped.data
            np.testing.assert_array_equal(observation, np.r_[data.qpos[1:], data.qvel])
        noisy = super().observation(observation)
        frame = self.frame
        self.frame += 1
        if self.mode == "full":
            return noisy
        if self.mode == "clean":
            return observation
        mode = self.mode
        if mode.startswith("preflip_"):
            if not PRE_FLIP_START <= frame < PRE_FLIP_STOP:
                return noisy
            mode = mode.removeprefix("preflip_")
        operation, name = mode.split("_", 1)
        indices = list(CHANNELS[name])
        if operation == "only":
            result = observation.copy()
            result[indices] = noisy[indices]
            return result
        noisy[indices] = observation[indices]
        return noisy


def model_info(reference, continuation_root, prior, group):
    if group in continuation.METHODS:
        return continuation.trained_model(continuation_root, group, read_json(continuation_root / "protocol.json"))
    if group in ("course_control", "course_rate"):
        arm = "control" if group == "course_control" else "pitch_rate_only"
        path = prior / "training" / arm / "seed_0" / "final_model.zip"
        info = checkpoint(path, 0, 525_000, "final")
        expected = read_json(prior / "primary_parent_ablation.json")["groups"][arm]["clean"]["seeds"][0]["model_sha256"]
        if info["sha256"] != expected:
            raise ValueError("Existing 525k checkpoint changed")
        return info
    group_name = "smooth_0p3" if group == "smooth_500k" else "baseline"
    folder = parent_run(reference, 0, group_name)
    if group in ("sac_250k", "sac_300k"):
        step = int(group[4:-1]) * 1000
        return checkpoint(folder / "checkpoints" / f"sac_step_{step:09}.zip", 0, step, "periodic")
    model = checkpoint(folder / "models/final_model.zip", 0, 500_000, "final")
    receipt = reference / "analysis/unified_final_noise_20261119" / f"{group_name}-seed0_clean_receipt.json"
    if model["sha256"] != read_json(receipt)["model_sha256"]:
        raise ValueError("Course 500k checkpoint changed")
    return model


def make_study_env(mode, render=False):
    env = make_env("HalfCheetah-v5", seed=0, reset_noise_scale=.1,
                   render_mode="rgb_array" if render else None, camera_name="track" if render else None)
    return env if mode == "clean" else NoiseMask(env, mode)


def run_episode(policy, env, seed, torque=0., capture=None):
    obs, _ = env.reset(seed=seed)
    sim = env.unwrapped
    axis = sim.model.joint("rooty").dofadr[0]
    assert axis == 2 and sim.model.joint("rooty").qposadr[0] == 2 and np.isclose(sim.dt, DT)
    assert sim.data.qfrc_applied[axis] == 0.
    raw = np.empty((STEPS, len(COLUMNS)))
    previous = None
    for step in range(STEPS):
        action, _ = policy.predict(obs, deterministic=True)
        if step == PULSE_AT and torque:
            sim.data.qfrc_applied[axis] = torque
            try:
                obs, reward, done, truncated, info = env.step(action)
            finally:
                sim.data.qfrc_applied[axis] = 0.
        else:
            obs, reward, done, truncated, info = env.step(action)
        assert (done or truncated) == (step == STEPS - 1)
        values = action.astype(np.float64)
        change = np.linalg.norm(values - previous) if previous is not None else float("nan")
        raw[step] = (info["x_velocity"], info["x_position"], sim.data.qpos[2], change, reward,
                     info["reward_forward"], -info["reward_ctrl"], sim.data.qvel[2], *values)
        previous = values
        if capture is not None:
            capture(step, raw[step])
    np.testing.assert_allclose(raw[:, 4], raw[:, 5] - raw[:, 6], atol=1e-12, rtol=0)
    return raw


def verify_archive(reference, tapes, ids, mode):
    prefix = "baseline-seed0_clean" if mode == "clean" else "baseline-seed0_obs_005"
    source = reference / "analysis/unified_final_noise_20261119" / f"{prefix}_steps.csv.gz"
    cols = ("x_velocity", "x_position", "torso_pitch", "action_delta_l2", "reward", "forward_reward", "control_cost")
    with gzip.open(source, "rt") as archive:
        rows = [tuple(float(row[key]) for key in cols) for row in csv.DictReader(archive)
                if int(row["episode_seed"]) in ids]
    np.testing.assert_allclose(tapes[:, :, :7], np.asarray(rows).reshape(len(ids), STEPS, 7), atol=1e-10, rtol=0)
    return digest(source)


def save_rollouts(args):
    if args.study == "history" and (args.group not in HISTORY or args.condition not in ("clean", "full")):
        raise ValueError("Invalid checkpoint study parameters")
    if args.study == "mask" and (args.group != "sac_500k" or args.condition not in MASKS):
        raise ValueError("Invalid observation-mask parameters")
    if args.study == "continuation" and (args.group not in continuation.METHODS and args.group != "sac_500k"
                                         or args.condition not in ("clean", "full")):
        raise ValueError("Invalid continuation evaluation parameters")
    if args.study == "impulse" and (args.group not in IMPULSE_GROUPS or int(args.condition) not in TORQUES):
        raise ValueError("Invalid pulse parameters")
    start, count = EPISODES[args.study]
    mode = args.condition if args.study != "impulse" else "clean"
    torque = int(args.condition) if args.study == "impulse" else 0.
    ids = [PRE_FLIP_EPISODE] if mode.startswith("preflip_") else list(range(start, start + count))
    model = model_info(args.reference, args.output / "continuations", args.prior, args.group)
    folder = args.output / args.study
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{args.group}_{args.condition}"
    env = make_study_env(mode)
    policy = SAC.load(model["path"], device="cpu")
    try:
        data = np.asarray([run_episode(policy, env, episode, torque) for episode in ids])
    finally:
        env.close()
    verified = None
    if args.group == "sac_500k" and args.study in ("history", "mask") and mode in ("clean", "full"):
        verified = verify_archive(args.reference, data, ids, mode)
    temp = target.with_suffix(".npz.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, traces=data, episode_ids=ids)
    temp.replace(target.with_suffix(".npz"))
    write_json(target.with_suffix(".json"), {
        "model": model, "trace_sha256": digest(target.with_suffix(".npz")), "episode_ids": ids,
        "original_trace_archive_sha256": verified, "columns": COLUMNS, "dt": DT, "torque_nm": torque,
        "mode": mode, "pulse_start_step": PULSE_AT, "script_sha256": digest(Path(__file__)),
    })
    print(f"Evaluated {args.study} {args.group} {args.condition} on {len(ids)} paired episodes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("study", choices=EPISODES)
    parser.add_argument("group")
    parser.add_argument("condition")
    save_rollouts(parser.parse_args())


if __name__ == "__main__":
    main()
