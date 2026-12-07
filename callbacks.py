"""Stable-Baselines3 callbacks that preserve Track 3 experiment evidence."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

try:
    from .baseline_core import append_csv_rows, evaluate_policy_episodes
except ImportError:  # Direct execution from baseline/train_mujoco.py
    from baseline_core import append_csv_rows, evaluate_policy_episodes


METRIC_KEYS = (
    "train/actor_loss",
    "train/critic_loss",
    "train/ent_coef",
    "train/ent_coef_loss",
    "train/learning_rate",
    "train/n_updates",
    "rollout/ep_rew_mean",
    "rollout/ep_len_mean",
    "time/fps",
)


def metric_row(
    logger_values: dict[str, Any], *, timestep: int, wall_time_seconds: float
) -> dict[str, float | int]:
    """Normalize sparse SB3 logger values into a stable CSV schema."""
    row: dict[str, float | int] = {
        "timestep": int(timestep),
        "wall_time_seconds": float(wall_time_seconds),
    }
    for key in METRIC_KEYS:
        value = logger_values.get(key, math.nan)
        row[key.replace("/", "_")] = (
            float(value) if isinstance(value, (int, float, np.number)) else math.nan
        )
    return row


class EvidenceCallback(BaseCallback):
    """Save checkpoints, loss snapshots, and deterministic evaluation evidence."""

    def __init__(
        self,
        *,
        checkpoints_dir: Path,
        evaluations_dir: Path,
        training_metrics_path: Path,
        env_factory: Callable[[], Any],
        eval_freq: int,
        eval_episodes: int,
        eval_seed: int,
        metric_freq: int,
        max_episode_steps: int | None,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.checkpoints_dir = checkpoints_dir
        self.evaluations_dir = evaluations_dir
        self.training_metrics_path = training_metrics_path
        self.env_factory = env_factory
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.eval_seed = eval_seed
        self.metric_freq = metric_freq
        self.max_episode_steps = max_episode_steps
        self.started_at = 0.0
        self.last_eval_step = -1
        self.last_metric_step = -1

    def _on_training_start(self) -> None:
        self.started_at = time.perf_counter()

    def _capture_training_metrics(self) -> None:
        if self.num_timesteps == self.last_metric_step:
            return
        logger_values = getattr(self.logger, "name_to_value", {})
        row = metric_row(
            logger_values,
            timestep=self.num_timesteps,
            wall_time_seconds=time.perf_counter() - self.started_at,
        )
        append_csv_rows(self.training_metrics_path, [row])
        self.last_metric_step = int(self.num_timesteps)

    def _evaluate_and_checkpoint(self) -> None:
        step = int(self.num_timesteps)
        if step == self.last_eval_step:
            return
        checkpoint_path = self.checkpoints_dir / f"sac_step_{step:09d}"
        self.model.save(checkpoint_path)
        episodes, steps = evaluate_policy_episodes(
            self.model,
            self.env_factory,
            n_episodes=self.eval_episodes,
            seed_start=self.eval_seed,
            condition="default",
            checkpoint_step=step,
            max_episode_steps=self.max_episode_steps,
        )
        append_csv_rows(self.evaluations_dir / "episodes.csv", episodes)
        append_csv_rows(self.evaluations_dir / "steps.csv", steps)
        returns = np.asarray([row["return"] for row in episodes], dtype=np.float64)
        append_csv_rows(
            self.evaluations_dir / "checkpoints.csv",
            [
                {
                    "condition": "default",
                    "checkpoint_step": step,
                    "n_episodes": len(episodes),
                    "mean_return": float(np.mean(returns)),
                    "std_return": (
                        float(np.std(returns, ddof=1)) if len(returns) > 1 else math.nan
                    ),
                    "mean_forward_reward": float(
                        np.nanmean([row["forward_reward"] for row in episodes])
                    ),
                    "mean_control_cost": float(
                        np.nanmean([row["control_cost"] for row in episodes])
                    ),
                    "mean_x_velocity": float(
                        np.nanmean([row["mean_x_velocity"] for row in episodes])
                    ),
                    "mean_action_change_l2": float(
                        np.nanmean(
                            [row["mean_action_change_l2"] for row in episodes]
                        )
                    ),
                    "mean_abs_torso_pitch": float(
                        np.nanmean(
                            [row["mean_abs_torso_pitch"] for row in episodes]
                        )
                    ),
                    "mean_torso_upright_cost": float(
                        np.nanmean(
                            [row["mean_torso_upright_cost"] for row in episodes]
                        )
                    ),
                    "mean_upside_down_fraction": float(
                        np.nanmean(
                            [row["upside_down_fraction"] for row in episodes]
                        )
                    ),
                    "mean_torso_height": float(
                        np.nanmean([row["mean_torso_height"] for row in episodes])
                    ),
                    "mean_coordination_score": float(
                        np.nanmean([row["mean_coordination_score"] for row in episodes])
                    ),
                    "mean_coordination_frequency_score": float(
                        np.nanmean(
                            [row["mean_coordination_frequency_score"] for row in episodes]
                        )
                    ),
                    "mean_coordination_phase_score": float(
                        np.nanmean(
                            [row["mean_coordination_phase_score"] for row in episodes]
                        )
                    ),
                    "mean_coordination_speed_gate": float(
                        np.nanmean(
                            [row["mean_coordination_speed_gate"] for row in episodes]
                        )
                    ),
                    "mean_coordination_motion_gate": float(
                        np.nanmean(
                            [row["mean_coordination_motion_gate"] for row in episodes]
                        )
                    ),
                    "wall_time_seconds": time.perf_counter() - self.started_at,
                    "checkpoint_path": str(checkpoint_path.with_suffix(".zip")),
                }
            ],
        )
        self.last_eval_step = step

    def _on_step(self) -> bool:
        if self.metric_freq > 0 and self.num_timesteps % self.metric_freq == 0:
            self._capture_training_metrics()
        if self.num_timesteps % self.eval_freq == 0:
            self._evaluate_and_checkpoint()
        return True

    def _on_training_end(self) -> None:
        self._capture_training_metrics()
        self._evaluate_and_checkpoint()
