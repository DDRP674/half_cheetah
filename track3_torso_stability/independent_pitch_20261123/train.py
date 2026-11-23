"""Fine-tune paired HalfCheetah policies with a bounded torso-motion cost."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import FloatSchedule

from baseline.baseline_core import GaussianObservationNoise, make_env


PARENT = "upright_0p5_smooth_0p3"
PARENT_UPRIGHT_WEIGHTS = {PARENT: .5, "smooth_0p3": 0., "baseline": 0.}
START_STEP = 500_000
RETAINED_STEPS = 75_000
LEARNING_RATE = 1e-4
PITCH_INDEX = 1
PITCH_RATE_INDEX = 10
RATE_COST = 0.10
MAX_ABS_RATE = 4.0
INVERSION_COST = 2.0
PITCH_MARGIN_START_DEG = 30.
PITCH_MARGIN_CAP_DEG = 90.
ACTOR_NOISE_FRACTION = 0.5
PILOT_METHODS = ("control", "torso_cost")
ABLATION_METHODS = ("control", "pitch_rate_only", "inversion_only", "torso_cost")
METHOD_COSTS = {
    "control": (0.0, 0.0),
    "pitch_rate_only": (RATE_COST, 0.0),
    "inversion_only": (0.0, INVERSION_COST),
    "torso_cost": (RATE_COST, INVERSION_COST),
}


def torso_cost(observations, rate_weight=RATE_COST, inversion_weight=INVERSION_COST):
    pitch = observations[..., PITCH_INDEX]
    rate = observations[..., PITCH_RATE_INDEX]
    angular_cost = rate_weight * np.square(np.minimum(np.abs(rate), MAX_ABS_RATE))
    inversion_cost = inversion_weight * np.maximum(-np.cos(pitch), 0.0)
    return angular_cost + inversion_cost


def pitch_margin_cost(observations, weight):
    angle = np.abs((observations[..., PITCH_INDEX] + np.pi) % (2 * np.pi) - np.pi)
    lower, cap = np.deg2rad([PITCH_MARGIN_START_DEG, PITCH_MARGIN_CAP_DEG])
    return weight * np.clip((angle - lower) / (cap - lower), 0., 1.)


class TorsoCost(gym.Wrapper):
    def __init__(self, env, cost_weights, *, pitch_margin_weight=0.0, track_inversion=False):
        super().__init__(env)
        self.cost_weights = cost_weights
        self.pitch_margin_weight = pitch_margin_weight
        self.margin_sum = 0.
        self.margin_steps = 0
        self.track_inversion = track_inversion
        self.inverted_steps = 0

    def reset(self, *, seed=None, options=None):
        self.margin_sum = 0.
        self.margin_steps = 0
        self.inverted_steps = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        cost = float(torso_cost(obs, *self.cost_weights))
        if self.track_inversion:
            self.inverted_steps += bool(np.cos(obs[PITCH_INDEX]) < 0)
            info = {**info, "training_inverted_steps": self.inverted_steps}
        if self.pitch_margin_weight:
            margin = float(pitch_margin_cost(obs, self.pitch_margin_weight))
            cost += margin
            self.margin_sum += margin
            self.margin_steps += margin > 0
            info = {**info, "episode_pitch_margin_cost": self.margin_sum,
                    "episode_pitch_margin_active_steps": self.margin_steps}
        return obs, reward - cost, terminated, truncated, {**info, "torso_motion_cost": cost}


class AlternatingObservationNoise(GaussianObservationNoise):
    """Alternate clean and noisy interaction episodes with a paired seed."""

    def __init__(self, env, std, *, cycle=()):
        super().__init__(env, std)
        self.cycle = tuple(cycle) or (self.std,)
        if cycle and any(not math.isfinite(level) or level <= 0 for level in self.cycle):
            raise ValueError("Alternating observation noise levels must be finite and positive")
        self.episode_index = 0
        self.active = False

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.episode_index = 0
        self.active = self.episode_index % 2 == 1
        self.std = self.cycle[(self.episode_index // 2) % len(self.cycle)]
        self.episode_index += 1
        return super().reset(seed=seed, options=options)

    def observation(self, observation):
        return super().observation(observation) if self.active else observation

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return obs, reward, terminated, truncated, {
            **info, "training_observation_noise_active": self.active,
            "training_observation_noise_std": self.std if self.active else 0.0,
        }


def parent_run(reference, seed, method=PARENT):
    return reference / "results" / method / f"seed_{seed}" / f"main-rerun-seed-{seed}"


def retain_recent_replay(buffer, cost_weights, *, pitch_margin_weight=0.0):
    assert buffer.n_envs == 1 and not buffer.full and not buffer.optimize_memory_usage
    assert buffer.pos == START_STEP and buffer.buffer_size > RETAINED_STEPS
    assert buffer.next_observations.shape[1:] == (1, 17)
    start = buffer.pos - RETAINED_STEPS
    # The parent ended at an episode boundary. New interaction starts at reset.
    assert buffer.dones[buffer.pos - 1, 0] == 1
    for name in ("observations", "next_observations", "actions", "rewards", "dones", "timeouts"):
        field = getattr(buffer, name)
        field[:RETAINED_STEPS] = field[start:buffer.pos]
    buffer.pos = RETAINED_STEPS
    if not any(cost_weights) and not pitch_margin_weight:
        return 0.0
    penalty = torso_cost(buffer.next_observations[:RETAINED_STEPS], *cost_weights)
    if pitch_margin_weight:
        penalty += pitch_margin_cost(buffer.next_observations[:RETAINED_STEPS], pitch_margin_weight)
    buffer.rewards[:RETAINED_STEPS] -= penalty
    return float(penalty.mean())


def train(args):
    alternating_std = getattr(args, "alternate_observation_noise_std", 0.0)
    alternating_cycle = tuple(getattr(args, "alternate_observation_noise_cycle", ()) or ())
    noise_std = getattr(args, "interaction_observation_noise_std", 0.)
    track_inversion = getattr(args, "track_inversion", False)
    margin_weight = getattr(args, "pitch_margin_cost", 0.0)
    if not math.isfinite(margin_weight) or margin_weight < 0:
        raise ValueError("Pitch margin cost must be finite and non-negative")
    if sum(map(bool, (alternating_std, alternating_cycle, noise_std))) > 1:
        raise ValueError("Choose one interaction noise schedule")
    if not math.isfinite(alternating_std) or alternating_std < 0 or any(
        not math.isfinite(level) or level <= 0 for level in alternating_cycle
    ) or not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("Invalid alternating observation noise level")
    parent_group = getattr(args, "parent_group", PARENT)
    upright_weight = PARENT_UPRIGHT_WEIGHTS[parent_group]
    smoothness_weight = 0. if parent_group == "baseline" else .3
    run = parent_run(args.reference, args.seed, parent_group)
    parent_config = json.loads((run / "config.json").read_text())
    assert parent_config["action_smoothness_lambda"] == smoothness_weight
    assert parent_config["torso_upright_lambda"] == upright_weight
    assert parent_config["coordination_lambda"] == 0
    assert parent_config["observation_noise_std"] == 0
    assert parent_config["reset_noise_scale"] == .1
    destination = args.output / "training" / args.method / f"seed_{args.seed}"
    destination.mkdir(parents=True, exist_ok=False)
    default_weights = METHOD_COSTS[args.method]
    cost_weights = getattr(args, "cost_weights", default_weights)
    if len(cost_weights) != 2 or any(not math.isfinite(weight) or weight < 0 for weight in cost_weights):
        raise ValueError("Posture costs require two finite non-negative weights")
    rate_weight, inversion_weight = cost_weights
    interaction_seed = 61_000 + args.seed
    env = make_env("HalfCheetah-v5", seed=interaction_seed, reset_noise_scale=.1,
                   action_smoothness_lambda=smoothness_weight, torso_upright_lambda=upright_weight)
    try:
        obs, _ = env.reset(seed=interaction_seed)
        sim = env.unwrapped
        assert sim.model.joint("rooty").qposadr[0] == sim.model.joint("rooty").dofadr[0] == 2
        assert obs.shape == (17,) and obs[PITCH_INDEX] == sim.data.qpos[2]
        assert obs[PITCH_RATE_INDEX] == sim.data.qvel[2]
        if any(cost_weights) or margin_weight or track_inversion:
            env = TorsoCost(env, cost_weights, pitch_margin_weight=margin_weight, track_inversion=track_inversion)
        monitor_keys = ()
        if noise_std:
            env = GaussianObservationNoise(env, noise_std)
        if alternating_std or alternating_cycle:
            first_level = alternating_cycle[0] if alternating_cycle else alternating_std
            env = AlternatingObservationNoise(env, first_level, cycle=alternating_cycle)
            monitor_keys = ("training_observation_noise_active",)
            if alternating_cycle:
                monitor_keys += ("training_observation_noise_std",)
        if margin_weight:
            monitor_keys += ("episode_pitch_margin_cost", "episode_pitch_margin_active_steps")
        if track_inversion:
            monitor_keys += ("training_inverted_steps",)
        env = Monitor(env, filename=str(destination / "train_monitor.csv"), info_keywords=monitor_keys)
        model_path = run / "models" / "final_model.zip"
        model = SAC.load(model_path, env=env, device=args.device, verbose=1,
                         tensorboard_log=str(destination / "tensorboard"))
        assert model.num_timesteps == START_STEP and model._n_updates == START_STEP - 100
        model.load_replay_buffer(run / "models" / "final_replay_buffer.pkl")
        mean_relabel_cost = retain_recent_replay(model.replay_buffer, cost_weights, pitch_margin_weight=margin_weight)
        model.learning_rate = LEARNING_RATE
        model.lr_schedule = FloatSchedule(LEARNING_RATE)
        model.set_random_seed(interaction_seed)
        actor_noise_std = getattr(args, "actor_observation_noise_std", 0.0)
        receipt = {
            "training_seed": args.seed, "interaction_seed": interaction_seed,
            "method": args.method, "parent_group": parent_group,
            "parent_start_step": START_STEP, "fine_tune_steps": args.steps,
            "replay_history_steps": RETAINED_STEPS, "learning_rate": LEARNING_RATE,
            "parent_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "mean_cost_on_parent_replay": mean_relabel_cost,
            "pitch_rate_cost": rate_weight,
            "pitch_rate_cap_rad_s": MAX_ABS_RATE,
            "extra_inversion_cost": inversion_weight,
        }
        if actor_noise_std:
            receipt["actor_observation_noise"] = {
                "std": actor_noise_std, "fraction": ACTOR_NOISE_FRACTION, "seed": 71_000 + args.seed,
            }
        if noise_std:
            receipt["interaction_observation_noise_std"] = noise_std
        if track_inversion:
            receipt["inverted_steps_in_parent_replay"] = int(np.count_nonzero(
                np.cos(model.replay_buffer.next_observations[:RETAINED_STEPS, :, PITCH_INDEX]) < 0
            ))
        if alternating_cycle:
            receipt["alternating_observation_noise"] = {
                "std_cycle": list(alternating_cycle), "schedule": "clean_then_noisy",
            }
        elif alternating_std:
            receipt["alternating_observation_noise"] = {"std": alternating_std, "schedule": "clean_then_noisy"}
        if margin_weight:
            margins = pitch_margin_cost(model.replay_buffer.next_observations[:RETAINED_STEPS], margin_weight)
            receipt["pitch_margin"] = {
                "starts_deg": PITCH_MARGIN_START_DEG, "caps_deg": PITCH_MARGIN_CAP_DEG,
                "max_cost": margin_weight, "active_replay_steps": int(np.count_nonzero(margins)),
                "mean_replay_cost": float(margins.mean()),
            }
        (destination / "config.json").write_text(json.dumps(receipt, indent=2) + "\n")
        callback = CheckpointCallback(save_freq=5_000, save_path=str(destination / "checkpoints"))
        augmentation = None
        if actor_noise_std:
            from actor_observation_noise import register_actor_observation_noise

            augmentation = register_actor_observation_noise(model, **receipt["actor_observation_noise"])
        try:
            model.learn(args.steps, reset_num_timesteps=False, callback=callback, log_interval=1)
        finally:
            if augmentation is not None:
                augmentation.remove()
        assert model.num_timesteps == START_STEP + args.steps
        assert model._n_updates == START_STEP - 100 + args.steps
        assert model.replay_buffer.pos == RETAINED_STEPS + args.steps
        target = destination / "final_model.zip"
        model.save(target)
        receipt["model_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        (destination / "completion.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"Finished {args.method} seed {args.seed} at {model.num_timesteps} steps", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", required=True, choices=METHOD_COSTS)
    parser.add_argument("--parent-group", choices=PARENT_UPRIGHT_WEIGHTS, default=PARENT)
    parser.add_argument("--seed", required=True, type=int, choices=range(5))
    parser.add_argument("--steps", type=int, default=25_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--actor-observation-noise-std", type=float, default=0.0)
    parser.add_argument("--pitch-margin-cost", type=float, default=0.0)
    alternating = parser.add_mutually_exclusive_group()
    alternating.add_argument("--alternate-observation-noise-std", type=float, default=0.0)
    alternating.add_argument("--alternate-observation-noise-cycle", type=float, nargs="+")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not math.isfinite(args.actor_observation_noise_std) or args.actor_observation_noise_std < 0:
        parser.error("--actor-observation-noise-std must be finite and non-negative")
    if not math.isfinite(args.alternate_observation_noise_std) or args.alternate_observation_noise_std < 0:
        parser.error("--alternate-observation-noise-std must be finite and non-negative")
    if args.alternate_observation_noise_cycle and any(
        not math.isfinite(level) or level <= 0 for level in args.alternate_observation_noise_cycle
    ):
        parser.error("--alternate-observation-noise-cycle levels must be finite and positive")
    train(args)
