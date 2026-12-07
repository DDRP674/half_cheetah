"""Core experiment and evidence utilities for the Track 3 MuJoCo baseline."""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import gymnasium as gym
import numpy as np


@dataclass(frozen=True)
class RunPaths:
    root: Path
    models: Path
    checkpoints: Path
    tensorboard: Path
    evaluations: Path
    videos: Path
    logs: Path


class PeriodicCoordinationTracker:
    """Measure speed-gated periodic coordination from six joint velocities."""

    METRIC_KEYS = (
        "coordination_score",
        "coordination_frequency_score",
        "coordination_phase_score",
        "coordination_speed_gate",
        "coordination_motion_gate",
    )

    def __init__(
        self,
        *,
        window_size: int = 64,
        segment_size: int = 32,
        dt: float = 0.05,
        min_frequency_hz: float = 0.5,
        max_frequency_hz: float = 5.0,
        speed_min: float = 2.0,
        speed_full: float = 8.0,
        motion_rms_min: float = 0.05,
        motion_rms_full: float = 1.0,
        speed_ema_alpha: float = 0.2,
    ) -> None:
        self.window_size = int(window_size)
        self.segment_size = int(segment_size)
        self.dt = float(dt)
        self.min_frequency_hz = float(min_frequency_hz)
        self.max_frequency_hz = float(max_frequency_hz)
        self.speed_min = float(speed_min)
        self.speed_full = float(speed_full)
        self.motion_rms_min = float(motion_rms_min)
        self.motion_rms_full = float(motion_rms_full)
        self.speed_ema_alpha = float(speed_ema_alpha)
        if self.window_size < 4 or self.segment_size < 4:
            raise ValueError("window_size and segment_size must be at least four")
        if self.segment_size > self.window_size:
            raise ValueError("segment_size cannot exceed window_size")
        numeric_values = (
            self.dt,
            self.min_frequency_hz,
            self.max_frequency_hz,
            self.speed_min,
            self.speed_full,
            self.motion_rms_min,
            self.motion_rms_full,
            self.speed_ema_alpha,
        )
        if not all(math.isfinite(value) for value in numeric_values):
            raise ValueError("coordination tracker parameters must be finite")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if not 0 <= self.min_frequency_hz < self.max_frequency_hz:
            raise ValueError("frequency bounds must be ordered and non-negative")
        if self.max_frequency_hz > 0.5 / self.dt:
            raise ValueError("max_frequency_hz cannot exceed Nyquist frequency")
        if self.speed_full <= self.speed_min:
            raise ValueError("speed_full must exceed speed_min")
        if not 0 <= self.motion_rms_min < self.motion_rms_full:
            raise ValueError(
                "motion_rms_min must be non-negative and below motion_rms_full"
            )
        if not 0 < self.speed_ema_alpha <= 1:
            raise ValueError("speed_ema_alpha must be in (0, 1]")
        self._history: list[np.ndarray] = []
        self._speed_ema: float | None = None

    @staticmethod
    def _zeros(*, speed_gate: float = 0.0, motion_gate: float = 0.0) -> dict[str, float]:
        return {
            "coordination_score": 0.0,
            "coordination_frequency_score": 0.0,
            "coordination_phase_score": 0.0,
            "coordination_speed_gate": float(speed_gate),
            "coordination_motion_gate": float(motion_gate),
        }

    def reset(self) -> None:
        self._history.clear()
        self._speed_ema = None

    def update(
        self, joint_velocities: Any, x_velocity: float
    ) -> dict[str, float]:
        values = np.asarray(joint_velocities, dtype=np.float64).reshape(-1)
        if values.shape != (6,):
            raise ValueError("joint_velocities must contain exactly six values")
        if not np.all(np.isfinite(values)):
            raise ValueError("joint_velocities must be finite")
        speed = float(x_velocity)
        if not math.isfinite(speed):
            speed = 0.0
        self._speed_ema = (
            speed
            if self._speed_ema is None
            else self.speed_ema_alpha * speed
            + (1.0 - self.speed_ema_alpha) * self._speed_ema
        )
        speed_gate = float(
            np.clip(
                (self._speed_ema - self.speed_min)
                / (self.speed_full - self.speed_min),
                0.0,
                1.0,
            )
        )

        self._history.append(values.copy())
        if len(self._history) > self.window_size:
            del self._history[0]
        history = np.asarray(self._history, dtype=np.float64)
        centered_history = history - np.mean(history, axis=0, keepdims=True)
        motion_rms = float(np.sqrt(np.mean(np.square(centered_history))))
        motion_gate = float(
            np.clip(
                (motion_rms - self.motion_rms_min)
                / (self.motion_rms_full - self.motion_rms_min),
                0.0,
                1.0,
            )
        )
        if len(self._history) < self.window_size or motion_gate == 0.0:
            return self._zeros(speed_gate=speed_gate, motion_gate=motion_gate)

        starts = np.unique(
            np.linspace(
                0,
                self.window_size - self.segment_size,
                num=4,
                dtype=int,
            )
        )
        hann = np.hanning(self.segment_size)[:, None]
        spectra = []
        for start in starts:
            segment = history[start : start + self.segment_size]
            segment = (segment - np.mean(segment, axis=0, keepdims=True)) * hann
            spectra.append(np.fft.rfft(segment, axis=0).T)
        spectrum = np.asarray(spectra)
        frequencies = np.fft.rfftfreq(self.segment_size, d=self.dt)
        band = (frequencies >= self.min_frequency_hz) & (
            frequencies <= self.max_frequency_hz
        )
        spectrum = spectrum[:, :, band]
        if spectrum.shape[-1] == 0:
            return self._zeros(speed_gate=speed_gate, motion_gate=motion_gate)

        power = np.square(np.abs(spectrum))
        back_power = np.sum(power[:, :3, :], axis=(0, 1))
        front_power = np.sum(power[:, 3:, :], axis=(0, 1))
        epsilon = np.finfo(np.float64).eps
        if float(np.sum(back_power)) <= epsilon or float(np.sum(front_power)) <= epsilon:
            return self._zeros(speed_gate=speed_gate, motion_gate=motion_gate)
        back_distribution = back_power / np.sum(back_power)
        front_distribution = front_power / np.sum(front_power)
        shared = np.sqrt(back_distribution * front_distribution)
        overlap = float(np.sum(shared))
        if overlap <= epsilon:
            return self._zeros(speed_gate=speed_gate, motion_gate=motion_gate)
        shared_distribution = shared / overlap
        top_count = min(3, shared_distribution.size)
        top_power = float(np.sum(np.sort(shared_distribution)[-top_count:]))
        uniform_top_power = top_count / shared_distribution.size
        concentration = (
            1.0
            if uniform_top_power >= 1.0
            else float(
                np.clip(
                    (top_power - uniform_top_power) / (1.0 - uniform_top_power),
                    0.0,
                    1.0,
                )
            )
        )
        frequency_score = float(np.clip(overlap * concentration, 0.0, 1.0))
        dominant_index = int(np.argmax(shared_distribution))

        pair_scores: list[float] = []
        pair_weights: list[float] = []
        for back_index, front_index in zip(range(3), range(3, 6)):
            back_values = spectrum[:, back_index, dominant_index]
            front_values = spectrum[:, front_index, dominant_index]
            cross = front_values * np.conjugate(back_values)
            weight = np.abs(cross)
            total_weight = float(np.sum(weight))
            if total_weight > epsilon:
                pair_scores.append(float(np.abs(np.sum(cross)) / total_weight))
                pair_weights.append(total_weight)
        phase_score = (
            float(np.average(pair_scores, weights=pair_weights))
            if pair_scores
            else 0.0
        )
        phase_score = float(np.clip(phase_score, 0.0, 1.0))
        score = float(
            np.clip(
                frequency_score * phase_score * speed_gate * motion_gate,
                0.0,
                1.0,
            )
        )
        return {
            "coordination_score": score,
            "coordination_frequency_score": frequency_score,
            "coordination_phase_score": phase_score,
            "coordination_speed_gate": speed_gate,
            "coordination_motion_gate": motion_gate,
        }


class ActionSmoothnessRewardWrapper(gym.Wrapper):
    """Apply optional smoothness, upright, and coordination reward shaping."""

    def __init__(
        self,
        env: gym.Env,
        coefficient: float,
        torso_upright_coefficient: float = 0.0,
        coordination_coefficient: float = 0.0,
    ):
        super().__init__(env)
        coefficient = float(coefficient)
        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("coefficient must be finite and non-negative")
        torso_upright_coefficient = float(torso_upright_coefficient)
        if (
            not math.isfinite(torso_upright_coefficient)
            or torso_upright_coefficient < 0
        ):
            raise ValueError(
                "torso_upright_coefficient must be finite and non-negative"
            )
        self.coefficient = coefficient
        self.torso_upright_coefficient = torso_upright_coefficient
        coordination_coefficient = float(coordination_coefficient)
        if not math.isfinite(coordination_coefficient) or coordination_coefficient < 0:
            raise ValueError(
                "coordination_coefficient must be finite and non-negative"
            )
        self.coordination_coefficient = coordination_coefficient
        self._coordination_tracker = (
            PeriodicCoordinationTracker() if coordination_coefficient > 0 else None
        )
        self._previous_action: np.ndarray | None = None

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        self._previous_action = None
        if self._coordination_tracker is not None:
            self._coordination_tracker.reset()
        return self.env.reset(**kwargs)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        observation, task_reward, terminated, truncated, info = self.env.step(action)
        action_array = np.asarray(action, dtype=np.float64).reshape(-1)
        smoothness_cost = (
            0.0
            if self._previous_action is None
            else float(np.mean(np.square(action_array - self._previous_action)))
        )
        smoothness_penalty = self.coefficient * smoothness_cost
        if self.torso_upright_coefficient > 0:
            torso_pitch = float(self.env.unwrapped.data.qpos[2])
            torso_upright_cost = 1.0 - math.cos(torso_pitch)
            torso_upright_penalty = (
                self.torso_upright_coefficient * torso_upright_cost
            )
        else:
            torso_pitch = math.nan
            torso_upright_cost = 0.0
            torso_upright_penalty = 0.0
        if self._coordination_tracker is not None:
            joint_velocities = np.asarray(
                self.env.unwrapped.data.qvel[3:9], dtype=np.float64
            )
            coordination = self._coordination_tracker.update(
                joint_velocities,
                float(info.get("x_velocity", 0.0)),
            )
        else:
            coordination = PeriodicCoordinationTracker._zeros()
        coordination_bonus = (
            self.coordination_coefficient * coordination["coordination_score"]
        )
        training_reward = (
            float(task_reward)
            - smoothness_penalty
            - torso_upright_penalty
            + coordination_bonus
        )
        self._previous_action = action_array.copy()

        wrapped_info = dict(info)
        wrapped_info.update(
            {
                "task_reward": float(task_reward),
                "action_smoothness_cost": smoothness_cost,
                "action_smoothness_penalty": smoothness_penalty,
                "torso_pitch": torso_pitch,
                "torso_upright_cost": torso_upright_cost,
                "torso_upright_penalty": torso_upright_penalty,
                **coordination,
                "coordination_bonus": coordination_bonus,
                "training_reward": training_reward,
            }
        )
        return observation, training_reward, terminated, truncated, wrapped_info


def create_run_paths(
    output_root: str | Path,
    experiment: str,
    seed: int,
    run_name: str | None = None,
) -> RunPaths:
    """Create a new run directory without ever replacing an earlier run."""
    parent = Path(output_root).expanduser().resolve() / experiment / f"seed_{seed}"
    parent.mkdir(parents=True, exist_ok=True)
    base_name = run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    root = parent / base_name
    suffix = 0
    while root.exists():
        suffix += 1
        root = parent / f"{base_name}-{suffix:02d}"
    root.mkdir(parents=True)

    children = {
        name: root / name
        for name in (
            "models",
            "checkpoints",
            "tensorboard",
            "evaluations",
            "videos",
            "logs",
        )
    }
    for path in children.values():
        path.mkdir()
    return RunPaths(root=root, **children)


def evaluation_seeds(seed_start: int, n_episodes: int) -> list[int]:
    if n_episodes < 1:
        raise ValueError("n_episodes must be positive")
    return list(range(seed_start, seed_start + n_episodes))


def make_env(
    env_id: str,
    *,
    seed: int,
    reset_noise_scale: float,
    render_mode: str | None = None,
    camera_name: str | None = None,
    monitor_path: str | Path | None = None,
    action_smoothness_lambda: float = 0.0,
    torso_upright_lambda: float = 0.0,
    coordination_lambda: float = 0.0,
) -> gym.Env:
    """Create the unmodified course environment with an explicit noise scale."""
    action_smoothness_lambda = float(action_smoothness_lambda)
    if not math.isfinite(action_smoothness_lambda) or action_smoothness_lambda < 0:
        raise ValueError("action_smoothness_lambda must be finite and non-negative")
    torso_upright_lambda = float(torso_upright_lambda)
    if not math.isfinite(torso_upright_lambda) or torso_upright_lambda < 0:
        raise ValueError("torso_upright_lambda must be finite and non-negative")
    coordination_lambda = float(coordination_lambda)
    if not math.isfinite(coordination_lambda) or coordination_lambda < 0:
        raise ValueError("coordination_lambda must be finite and non-negative")
    env = gym.make(
        env_id,
        reset_noise_scale=reset_noise_scale,
        render_mode=render_mode,
        camera_name=camera_name,
    )
    env.action_space.seed(seed)
    if (
        action_smoothness_lambda > 0
        or torso_upright_lambda > 0
        or coordination_lambda > 0
    ):
        env = ActionSmoothnessRewardWrapper(
            env,
            action_smoothness_lambda,
            torso_upright_coefficient=torso_upright_lambda,
            coordination_coefficient=coordination_lambda,
        )
    if monitor_path is not None:
        from stable_baselines3.common.monitor import Monitor

        env = Monitor(env, filename=str(monitor_path))
    return env


def _as_float(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _first_float(info: Mapping[str, Any], keys: Sequence[str]) -> float:
    for key in keys:
        if key in info:
            return _as_float(info[key])
    return math.nan


def _nan_sum(values: Sequence[float]) -> float:
    finite = [value for value in values if not math.isnan(value)]
    return float(sum(finite)) if finite else math.nan


def _nan_mean(values: Sequence[float]) -> float:
    finite = [value for value in values if not math.isnan(value)]
    return float(np.mean(finite)) if finite else math.nan


def _torso_pose(env: gym.Env) -> tuple[float, float, float]:
    """Return pitch, orientation cost, and height when MuJoCo state is available."""
    try:
        data = env.unwrapped.data
        pitch = float(data.qpos[2])
        height = float(data.body("torso").xpos[2])
        return pitch, 1.0 - math.cos(pitch), height
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return math.nan, math.nan, math.nan


def _joint_velocities(env: gym.Env) -> np.ndarray | None:
    """Return the six actuated joint velocities when MuJoCo state is available."""
    try:
        values = np.asarray(env.unwrapped.data.qvel[3:9], dtype=np.float64)
        return values.copy() if values.shape == (6,) and np.all(np.isfinite(values)) else None
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None


def evaluate_policy_episodes(
    model: Any,
    env_factory: Callable[[], gym.Env],
    *,
    n_episodes: int,
    seed_start: int,
    condition: str,
    checkpoint_step: int,
    max_episode_steps: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate deterministic episodes and return auditable episode/step rows."""
    episode_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    env = env_factory()
    try:
        for episode_index, episode_seed in enumerate(
            evaluation_seeds(seed_start, n_episodes)
        ):
            observation, _ = env.reset(seed=episode_seed)
            episode_rewards: list[float] = []
            forward_rewards: list[float] = []
            control_rewards: list[float] = []
            x_velocities: list[float] = []
            action_changes: list[float] = []
            torso_pitches: list[float] = []
            torso_upright_costs: list[float] = []
            torso_heights: list[float] = []
            upside_down: list[float] = []
            coordination_values = {
                key: [] for key in PeriodicCoordinationTracker.METRIC_KEYS
            }
            coordination_tracker = PeriodicCoordinationTracker()
            previous_action: np.ndarray | None = None
            final_x_position = math.nan
            step_index = 0

            while True:
                action, _ = model.predict(observation, deterministic=True)
                action_array = np.asarray(action, dtype=np.float64).reshape(-1)
                observation, reward, terminated, truncated, info = env.step(action)
                step_index += 1
                forward_reward = _first_float(info, ("reward_forward", "reward_run"))
                control_reward = _first_float(info, ("reward_ctrl",))
                explicit_cost = _first_float(info, ("control_cost", "reward_control_cost"))
                control_cost = (
                    explicit_cost
                    if not math.isnan(explicit_cost)
                    else (-control_reward if not math.isnan(control_reward) else math.nan)
                )
                x_position = _first_float(info, ("x_position",))
                x_velocity = _first_float(info, ("x_velocity",))
                action_delta = (
                    math.nan
                    if previous_action is None
                    else float(np.linalg.norm(action_array - previous_action))
                )
                torso_pitch, torso_upright_cost, torso_height = _torso_pose(env)
                joint_velocities = _joint_velocities(env)
                coordination = (
                    coordination_tracker.update(joint_velocities, x_velocity)
                    if joint_velocities is not None
                    else PeriodicCoordinationTracker._zeros()
                )
                row = {
                    "condition": condition,
                    "checkpoint_step": int(checkpoint_step),
                    "episode_index": episode_index,
                    "episode_seed": episode_seed,
                    "step_index": step_index,
                    "reward": float(reward),
                    "forward_reward": forward_reward,
                    "control_reward": control_reward,
                    "control_cost": control_cost,
                    "x_position": x_position,
                    "x_velocity": x_velocity,
                    "action_l2": float(np.linalg.norm(action_array)),
                    "action_delta_l2": action_delta,
                    "torso_pitch": torso_pitch,
                    "torso_upright_cost": torso_upright_cost,
                    "torso_height": torso_height,
                    **coordination,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
                step_rows.append(row)
                episode_rewards.append(float(reward))
                forward_rewards.append(forward_reward)
                control_rewards.append(control_reward)
                x_velocities.append(x_velocity)
                if not math.isnan(action_delta):
                    action_changes.append(action_delta)
                if not math.isnan(torso_pitch):
                    torso_pitches.append(torso_pitch)
                    torso_upright_costs.append(torso_upright_cost)
                    torso_heights.append(torso_height)
                    upside_down.append(float(math.cos(torso_pitch) < 0.0))
                for key, value in coordination.items():
                    coordination_values[key].append(value)
                final_x_position = x_position
                previous_action = action_array.copy()

                forced_stop = max_episode_steps is not None and step_index >= max_episode_steps
                if terminated or truncated or forced_stop:
                    episode_rows.append(
                        {
                            "condition": condition,
                            "checkpoint_step": int(checkpoint_step),
                            "episode_index": episode_index,
                            "episode_seed": episode_seed,
                            "return": float(sum(episode_rewards)),
                            "episode_length": step_index,
                            "forward_reward": _nan_sum(forward_rewards),
                            "control_reward": _nan_sum(control_rewards),
                            "control_cost": (
                                -_nan_sum(control_rewards)
                                if not math.isnan(_nan_sum(control_rewards))
                                else math.nan
                            ),
                            "mean_x_velocity": _nan_mean(x_velocities),
                            "final_x_position": final_x_position,
                            "mean_action_change_l2": _nan_mean(action_changes),
                            "mean_abs_torso_pitch": _nan_mean(
                                [abs(value) for value in torso_pitches]
                            ),
                            "mean_torso_upright_cost": _nan_mean(
                                torso_upright_costs
                            ),
                            "upside_down_fraction": _nan_mean(upside_down),
                            "mean_torso_height": _nan_mean(torso_heights),
                            "mean_coordination_score": _nan_mean(
                                coordination_values["coordination_score"]
                            ),
                            "mean_coordination_frequency_score": _nan_mean(
                                coordination_values[
                                    "coordination_frequency_score"
                                ]
                            ),
                            "mean_coordination_phase_score": _nan_mean(
                                coordination_values["coordination_phase_score"]
                            ),
                            "mean_coordination_speed_gate": _nan_mean(
                                coordination_values["coordination_speed_gate"]
                            ),
                            "mean_coordination_motion_gate": _nan_mean(
                                coordination_values["coordination_motion_gate"]
                            ),
                            "terminated": bool(terminated),
                            "truncated": bool(truncated),
                            "forced_stop": bool(forced_stop and not (terminated or truncated)),
                        }
                    )
                    break
    finally:
        env.close()
    return episode_rows, step_rows


def append_csv_rows(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    exists = target.exists() and target.stat().st_size > 0
    fieldnames = list(rows[0].keys())
    with target.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _package_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _git_metadata() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "status_porcelain": run("status", "--porcelain"),
    }


def capture_manifest(
    path: str | Path,
    *,
    config: Mapping[str, Any],
    command: Sequence[str],
) -> dict[str, Any]:
    """Capture software, hardware, command, Git, and configuration metadata."""
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    except ImportError:
        cuda_available = False
        gpu_name = None

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": list(command),
        "config": dict(config),
        "software": {
            "python": platform.python_version(),
            "gymnasium": _package_version("gymnasium"),
            "mujoco": _package_version("mujoco"),
            "stable_baselines3": _package_version("stable-baselines3"),
            "torch": _package_version("torch"),
            "numpy": _package_version("numpy"),
        },
        "hardware": {
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
        },
        "git": _git_metadata(),
    }
    write_json(path, manifest)
    return manifest
