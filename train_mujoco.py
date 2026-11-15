"""Train and evaluate the AIAA 4220 Track 3 HalfCheetah SAC baseline."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed

try:
    from .baseline_core import (
        append_csv_rows,
        capture_manifest,
        create_run_paths,
        evaluate_policy_episodes,
        make_env,
        write_json,
    )
    from .callbacks import EvidenceCallback
except ImportError:  # Support: python baseline/train_mujoco.py
    from baseline_core import (
        append_csv_rows,
        capture_manifest,
        create_run_paths,
        evaluate_policy_episodes,
        make_env,
        write_json,
    )
    from callbacks import EvidenceCallback


BASELINE_DIR = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproduce the Track 3 Stable-Baselines3 SAC baseline."
    )
    parser.add_argument("--env-id", default="HalfCheetah-v5")
    parser.add_argument("--algo", choices=("sac",), default="sac")
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-freq", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--eval-seed", type=int, default=100_000)
    parser.add_argument("--reset-noise-scale", type=float, default=0.1)
    parser.add_argument("--robust-reset-noise-scale", type=float, default=0.2)
    parser.add_argument("--output-root", type=Path, default=BASELINE_DIR / "results")
    parser.add_argument("--experiment", default="baseline")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--metric-freq", type=int, default=1_000)
    parser.add_argument("--video-episodes", type=int, default=1)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument(
        "--video-camera",
        default="track",
        help="MuJoCo XML camera used for videos; HalfCheetah's 'track' follows the torso.",
    )
    parser.add_argument(
        "--save-replay-buffer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save the final SAC replay buffer (recommended for archival runs).",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=None,
        help="Testing-only episode cap; omit for official runs.",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--learning-starts", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--train-freq", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--ent-coef", default="auto")
    parser.add_argument(
        "--action-smoothness-lambda",
        type=float,
        default=0.0,
        help=(
            "Training-only coefficient for mean squared consecutive-action "
            "changes; zero preserves the unmodified baseline."
        ),
    )
    parser.add_argument(
        "--torso-upright-lambda",
        type=float,
        default=0.0,
        help=(
            "Training-only coefficient for 1-cos(torso_pitch); zero preserves "
            "the existing reward objective."
        ),
    )
    parser.add_argument(
        "--coordination-lambda",
        type=float,
        default=0.0,
        help=(
            "Training-only coefficient for the bounded periodic coordination "
            "bonus; zero preserves the existing reward objective."
        ),
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    positive = (
        "total_steps",
        "eval_freq",
        "eval_episodes",
        "metric_freq",
        "buffer_size",
        "batch_size",
        "train_freq",
        "gradient_steps",
    )
    for name in positive:
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.learning_starts < 0:
        raise ValueError("learning_starts must be non-negative")
    if args.video_episodes < 0:
        raise ValueError("video_episodes must be non-negative")
    if args.reset_noise_scale < 0:
        raise ValueError("reset_noise_scale must be non-negative")
    if args.robust_reset_noise_scale < 0:
        raise ValueError("robust_reset_noise_scale must be non-negative")
    if args.max_episode_steps is not None and args.max_episode_steps < 1:
        raise ValueError("max_episode_steps must be positive when provided")
    if (
        not math.isfinite(args.action_smoothness_lambda)
        or args.action_smoothness_lambda < 0
    ):
        raise ValueError("action_smoothness_lambda must be finite and non-negative")
    if not math.isfinite(args.torso_upright_lambda) or args.torso_upright_lambda < 0:
        raise ValueError("torso_upright_lambda must be finite and non-negative")
    if not math.isfinite(args.coordination_lambda) or args.coordination_lambda < 0:
        raise ValueError("coordination_lambda must be finite and non-negative")


def resolved_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "env_id": args.env_id,
        "algo": args.algo,
        "policy": "MlpPolicy",
        "total_steps": args.total_steps,
        "seed": args.seed,
        "eval_freq": args.eval_freq,
        "eval_episodes": args.eval_episodes,
        "eval_seed": args.eval_seed,
        "reset_noise_scale": args.reset_noise_scale,
        "robust_reset_noise_scale": args.robust_reset_noise_scale,
        "deterministic_eval": True,
        "observation_normalization": False,
        "action_smoothness_lambda": args.action_smoothness_lambda,
        "torso_upright_lambda": args.torso_upright_lambda,
        "coordination_lambda": args.coordination_lambda,
        "output_root": str(args.output_root),
        "experiment": args.experiment,
        "run_name": args.run_name,
        "device": args.device,
        "metric_freq": args.metric_freq,
        "video_episodes": args.video_episodes,
        "video_fps": args.video_fps,
        "video_camera": args.video_camera,
        "save_replay_buffer": args.save_replay_buffer,
        "max_episode_steps": args.max_episode_steps,
        "sac": {
            "learning_rate": args.learning_rate,
            "buffer_size": args.buffer_size,
            "learning_starts": args.learning_starts,
            "batch_size": args.batch_size,
            "tau": args.tau,
            "gamma": args.gamma,
            "train_freq": args.train_freq,
            "gradient_steps": args.gradient_steps,
            "ent_coef": args.ent_coef,
            "policy_kwargs": {"net_arch": [256, 256]},
        },
    }


def _append_evaluation_summary(
    path: Path,
    episodes: list[dict[str, Any]],
    *,
    condition: str,
    checkpoint_step: int,
    checkpoint_path: Path,
    wall_time_seconds: float,
) -> None:
    returns = np.asarray([row["return"] for row in episodes], dtype=np.float64)
    append_csv_rows(
        path,
        [
            {
                "condition": condition,
                "checkpoint_step": checkpoint_step,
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
                    np.nanmean([row["mean_action_change_l2"] for row in episodes])
                ),
                "mean_abs_torso_pitch": float(
                    np.nanmean([row["mean_abs_torso_pitch"] for row in episodes])
                ),
                "mean_torso_upright_cost": float(
                    np.nanmean([row["mean_torso_upright_cost"] for row in episodes])
                ),
                "mean_upside_down_fraction": float(
                    np.nanmean([row["upside_down_fraction"] for row in episodes])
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
                "wall_time_seconds": wall_time_seconds,
                "checkpoint_path": str(checkpoint_path),
            }
        ],
    )


def record_videos(
    model: SAC,
    *,
    env_id: str,
    reset_noise_scale: float,
    condition: str,
    output_dir: Path,
    n_episodes: int,
    seed_start: int,
    video_fps: int,
    video_camera: str,
    max_episode_steps: int | None,
) -> None:
    if n_episodes == 0:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(
        env_id,
        seed=seed_start,
        reset_noise_scale=reset_noise_scale,
        render_mode="rgb_array",
        camera_name=video_camera,
    )
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=str(output_dir),
        episode_trigger=lambda episode_id: episode_id < n_episodes,
        name_prefix=condition,
        fps=video_fps,
        disable_logger=False,
    )
    try:
        for episode in range(n_episodes):
            observation, _ = env.reset(seed=seed_start + episode)
            steps = 0
            while True:
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, _ = env.step(action)
                steps += 1
                forced_stop = max_episode_steps is not None and steps >= max_episode_steps
                if terminated or truncated or forced_stop:
                    break
    finally:
        env.close()


def run_training(args: argparse.Namespace) -> Path:
    validate_args(args)
    config = resolved_config(args)
    paths = create_run_paths(
        args.output_root,
        args.experiment,
        args.seed,
        run_name=args.run_name,
    )
    write_json(paths.root / "config.json", config)
    capture_manifest(
        paths.root / "manifest.json",
        config=config,
        command=[sys.executable, *sys.argv],
    )
    set_random_seed(args.seed, using_cuda=args.device != "cpu")

    training_env = make_env(
        args.env_id,
        seed=args.seed,
        reset_noise_scale=args.reset_noise_scale,
        monitor_path=paths.root / "train_monitor.csv",
        action_smoothness_lambda=args.action_smoothness_lambda,
        torso_upright_lambda=args.torso_upright_lambda,
        coordination_lambda=args.coordination_lambda,
    )
    eval_factory = lambda: make_env(
        args.env_id,
        seed=args.eval_seed,
        reset_noise_scale=args.reset_noise_scale,
    )
    callback = EvidenceCallback(
        checkpoints_dir=paths.checkpoints,
        evaluations_dir=paths.evaluations,
        training_metrics_path=paths.root / "training_metrics.csv",
        env_factory=eval_factory,
        eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes,
        eval_seed=args.eval_seed,
        metric_freq=args.metric_freq,
        max_episode_steps=args.max_episode_steps,
        verbose=1,
    )

    sac_config = config["sac"]
    model = SAC(
        "MlpPolicy",
        training_env,
        learning_rate=sac_config["learning_rate"],
        buffer_size=sac_config["buffer_size"],
        learning_starts=sac_config["learning_starts"],
        batch_size=sac_config["batch_size"],
        tau=sac_config["tau"],
        gamma=sac_config["gamma"],
        train_freq=sac_config["train_freq"],
        gradient_steps=sac_config["gradient_steps"],
        ent_coef=sac_config["ent_coef"],
        policy_kwargs=sac_config["policy_kwargs"],
        tensorboard_log=str(paths.tensorboard),
        seed=args.seed,
        device=args.device,
        verbose=1,
    )
    logger = configure(str(paths.tensorboard), ["stdout", "csv", "tensorboard"])
    model.set_logger(logger)
    started_at = time.perf_counter()
    try:
        model.learn(
            total_timesteps=args.total_steps,
            callback=callback,
            log_interval=1,
            progress_bar=False,
        )
        final_model_path = paths.models / "final_model"
        model.save(final_model_path)
        if args.save_replay_buffer:
            model.save_replay_buffer(paths.models / "final_replay_buffer.pkl")

        robust_episodes, robust_steps = evaluate_policy_episodes(
            model,
            lambda: make_env(
                args.env_id,
                seed=args.eval_seed,
                reset_noise_scale=args.robust_reset_noise_scale,
            ),
            n_episodes=args.eval_episodes,
            seed_start=args.eval_seed,
            condition="robust_noise_0.2",
            checkpoint_step=args.total_steps,
            max_episode_steps=args.max_episode_steps,
        )
        append_csv_rows(paths.evaluations / "episodes.csv", robust_episodes)
        append_csv_rows(paths.evaluations / "steps.csv", robust_steps)
        _append_evaluation_summary(
            paths.evaluations / "checkpoints.csv",
            robust_episodes,
            condition="robust_noise_0.2",
            checkpoint_step=args.total_steps,
            checkpoint_path=final_model_path.with_suffix(".zip"),
            wall_time_seconds=time.perf_counter() - started_at,
        )

        for condition, noise in (
            ("default", args.reset_noise_scale),
            ("robust_noise_0.2", args.robust_reset_noise_scale),
        ):
            record_videos(
                model,
                env_id=args.env_id,
                reset_noise_scale=noise,
                condition=condition,
                output_dir=paths.videos / condition,
                n_episodes=args.video_episodes,
                seed_start=args.eval_seed,
                video_fps=args.video_fps,
                video_camera=args.video_camera,
                max_episode_steps=args.max_episode_steps,
            )
    finally:
        training_env.close()

    write_json(
        paths.root / "completion.json",
        {
            "completed": True,
            "total_steps": args.total_steps,
            "wall_time_seconds": time.perf_counter() - started_at,
            "final_model": str((paths.models / "final_model.zip").resolve()),
        },
    )
    print(f"Run complete: {paths.root}")
    return paths.root


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_training(args)
    except ValueError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
