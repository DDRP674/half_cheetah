"""Audit the change penalty and actuator spectrum on the primary comparison."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from baseline.baseline_core import make_env


GROUPS = ("baseline", "smooth_0p3")
EPISODES = range(500_000, 500_030)
DT = .05
SETTLE = 100
SPEED_BIN_WIDTH = .5
BANDS = (0, 2, 4, 7, 10)
ACTUATORS = ("back thigh", "back shin", "back foot", "front thigh", "front shin", "front foot")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay(reference, group, seed):
    run = reference / "results" / group / f"seed_{seed}" / f"main-rerun-seed-{seed}"
    archive = reference / "analysis" / "unified_final_noise_20261119" / f"{group}-seed{seed}_clean"
    receipt = json.loads(archive.with_name(archive.name + "_receipt.json").read_text())
    model_path = run / "models" / "final_model.zip"
    if digest(model_path) != receipt["model_sha256"]:
        raise ValueError(f"Frozen model changed: {model_path}")
    step_path = archive.with_name(archive.name + "_steps.csv.gz")
    with gzip.open(step_path, "rt") as stream:
        keys = ("episode_seed", "step_index", "reward", "x_velocity", "torso_pitch", "action_l2", "action_delta_l2")
        archived = np.asarray([tuple(float(row[k]) for k in keys) for row in csv.DictReader(stream)])
    assert len(archived) == len(EPISODES) * 1000
    archived = archived.reshape(len(EPISODES), 1000, -1)
    np.testing.assert_array_equal(archived[:, 0, 0], EPISODES)
    np.testing.assert_array_equal(archived[..., 1], np.broadcast_to(np.arange(1, 1001), (len(EPISODES), 1000)))
    env = make_env("HalfCheetah-v5", seed=EPISODES.start, reset_noise_scale=.1)
    model = SAC.load(model_path, device="cpu")
    assert model.num_timesteps == 500_000
    actions, data = [], []
    try:
        assert abs(env.unwrapped.dt - DT) < 1e-12
        names = tuple(env.unwrapped.model.actuator(i).name for i in range(6))
        assert names == ("bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot")
        for episode in EPISODES:
            obs, _ = env.reset(seed=episode)
            trajectory, commands = [], []
            for step in range(1000):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                trajectory.append((reward, info["x_velocity"], env.unwrapped.data.qpos[2]))
                commands.append(action.astype(float))
                assert (terminated or truncated) == (step == 999)
            data.append(trajectory)
            actions.append(commands)
    finally:
        env.close()
    data, actions = np.asarray(data), np.asarray(actions)
    deltas = np.linalg.norm(np.diff(actions, axis=1), axis=-1)
    np.testing.assert_allclose(data, archived[..., 2:5], rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(actions, axis=-1), archived[..., 5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(deltas, archived[:, 1:, 6], rtol=0, atol=1e-12)
    checkpoints = run / "evaluations" / "checkpoints.csv"
    with checkpoints.open() as stream:
        curve = [[int(row["checkpoint_step"]), float(row["mean_action_change_l2"])]
                 for row in csv.DictReader(stream) if row["condition"] == "default"]
    assert [i[0] for i in curve] == list(range(50_000, 500_001, 50_000))
    return actions, data, {"model_sha256": receipt["model_sha256"], "archived_steps_sha256": digest(step_path),
                           "training_curve_sha256": digest(checkpoints), "training_curve": curve}


def action_metrics(actions):
    difference = np.diff(actions[:, SETTLE:], axis=1)
    amplitude = np.linalg.norm(actions[:, SETTLE:], axis=-1)
    squared_l2 = np.square(difference).sum(axis=-1)
    radial = np.square(np.diff(amplitude, axis=1)).mean()
    bins = np.fft.rfftfreq(difference.shape[1], DT)
    power = np.square(np.abs(np.fft.rfft(difference, axis=1))) / difference.shape[1] ** 2
    power[:, 1:] *= 2  # 899 samples, so there is no Nyquist bin to exclude.
    per_band = [power[:, (bins >= lo) & (bins < hi)].sum(axis=(1, 2)).mean()
                for lo, hi in zip(BANDS[:-1], BANDS[1:], strict=True)]
    np.testing.assert_allclose(sum(per_band), squared_l2.mean(), atol=1e-12)
    all_deltas = np.diff(actions, axis=1)
    return {
        "mean_l2": float(np.linalg.norm(all_deltas, axis=-1).mean()),
        "mean_penalty_statistic": float(np.square(all_deltas).mean()),
        "mean_action_norm_after_5s": float(amplitude.mean()),
        "mean_squared_l2_after_5s": float(squared_l2.mean()),
        "radial_energy_after_5s": float(radial),
        "direction_energy_after_5s": float(squared_l2.mean() - radial),
        "difference_energy_per_frequency_band": per_band,
        "mean_squared_change_by_actuator": np.square(difference).mean(axis=(0, 1)).tolist(),
    }


def matched_change(data, actions):
    differences = [np.diff(a[:, SETTLE:], axis=1) for a in actions]
    a2 = [np.square(d).sum(axis=-1) for d in differences]
    bins, masks = [], []
    for trace in data:
        samples = trace[:, SETTLE:, :]
        angle = (samples[..., 2] + np.pi) % (2 * np.pi) - np.pi
        upright = (np.abs(angle) <= np.pi / 4) & (samples[..., 1] >= 1.)
        bins.append(np.floor(samples[:, 1:, 1] / SPEED_BIN_WIDTH).astype(int))
        masks.append(upright[:, 1:] & upright[:, :-1])
    totals = np.zeros((2, 2))
    mass = 0
    for episode in range(len(EPISODES)):
        candidates = [bin_ids[episode, keep[episode]] for bin_ids, keep in zip(bins, masks, strict=True)]
        for speed_bin in np.intersect1d(*candidates):
            chosen = [d[episode, keep[episode] & (bin_ids[episode] == speed_bin)]
                      for d, keep, bin_ids in zip(a2, masks, bins, strict=True)]
            count = min(map(len, chosen))
            totals += count * np.asarray([(np.sqrt(x).mean(), x.mean()) for x in chosen])
            mass += count
    if not mass:
        raise ValueError("No speed-matched samples")
    return {"step_mass": mass, "mean_l2_by_policy": (totals[:, 0] / mass).tolist(),
            "mean_squared_l2_by_policy": (totals[:, 1] / mass).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    recordings = [replay(args.reference, group, args.seed) for group in GROUPS]
    actions, traces, receipts = zip(*recordings, strict=True)
    result = {
        "training_seed": args.seed, "episode_seed_range": [EPISODES.start, EPISODES.stop - 1],
        "dt": DT, "frequency_band_edges_hz": BANDS, "actuators": ACTUATORS,
        "groups": {name: {**action_metrics(tape), **receipt}
                   for name, tape, receipt in zip(GROUPS, actions, receipts, strict=True)},
        "matched_upright_change": matched_change(traces, actions),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"action-seed{args.seed}.json"
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


if __name__ == "__main__":
    main()
