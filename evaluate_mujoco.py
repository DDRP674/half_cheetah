"""Re-evaluate a saved Track 3 SAC checkpoint without retraining."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

from stable_baselines3 import SAC

try:
    from .baseline_core import (
        append_csv_rows,
        capture_manifest,
        evaluate_policy_episodes,
        make_env,
        write_json,
    )
    from .train_mujoco import _append_evaluation_summary, record_videos
except ImportError:  # Support: python baseline/evaluate_mujoco.py
    from baseline_core import (
        append_csv_rows,
        capture_manifest,
        evaluate_policy_episodes,
        make_env,
        write_json,
    )
    from train_mujoco import _append_evaluation_summary, record_videos


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-id", default="HalfCheetah-v5")
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--eval-seed", type=int, default=100_000)
    parser.add_argument("--reset-noise-scale", type=float, default=0.1)
    parser.add_argument("--robust-reset-noise-scale", type=float, default=0.2)
    parser.add_argument("--checkpoint-step", type=int, default=None)
    parser.add_argument("--video-episodes", type=int, default=1)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--video-camera", default="track")
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--device", default="auto")
    return parser


def run_evaluation(args: argparse.Namespace) -> Path:
    if args.eval_episodes < 1:
        raise ValueError("eval_episodes must be positive")
    if args.video_episodes < 0:
        raise ValueError("video_episodes must be non-negative")
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output_dir is not empty: {output}")
    evaluations = output / "evaluations"
    videos = output / "videos"
    evaluations.mkdir(parents=True, exist_ok=True)
    videos.mkdir(parents=True, exist_ok=True)

    model_path = args.model_path.expanduser().resolve()
    model = SAC.load(model_path, device=args.device)
    checkpoint_step = (
        int(args.checkpoint_step)
        if args.checkpoint_step is not None
        else int(getattr(model, "num_timesteps", 0))
    )
    config = {
        "model_path": str(model_path),
        "env_id": args.env_id,
        "eval_episodes": args.eval_episodes,
        "eval_seed": args.eval_seed,
        "reset_noise_scale": args.reset_noise_scale,
        "robust_reset_noise_scale": args.robust_reset_noise_scale,
        "checkpoint_step": checkpoint_step,
        "deterministic_eval": True,
        "video_episodes": args.video_episodes,
        "video_camera": args.video_camera,
        "device": args.device,
    }
    write_json(output / "config.json", config)
    capture_manifest(
        output / "manifest.json", config=config, command=[sys.executable, *sys.argv]
    )
    started_at = time.perf_counter()
    for condition, noise in (
        ("default", args.reset_noise_scale),
        ("robust_noise_0.2", args.robust_reset_noise_scale),
    ):
        episodes, steps = evaluate_policy_episodes(
            model,
            lambda noise=noise: make_env(
                args.env_id,
                seed=args.eval_seed,
                reset_noise_scale=noise,
            ),
            n_episodes=args.eval_episodes,
            seed_start=args.eval_seed,
            condition=condition,
            checkpoint_step=checkpoint_step,
            max_episode_steps=args.max_episode_steps,
        )
        append_csv_rows(evaluations / "episodes.csv", episodes)
        append_csv_rows(evaluations / "steps.csv", steps)
        _append_evaluation_summary(
            evaluations / "checkpoints.csv",
            episodes,
            condition=condition,
            checkpoint_step=checkpoint_step,
            checkpoint_path=model_path,
            wall_time_seconds=time.perf_counter() - started_at,
        )
        record_videos(
            model,
            env_id=args.env_id,
            reset_noise_scale=noise,
            condition=condition,
            output_dir=videos / condition,
            n_episodes=args.video_episodes,
            seed_start=args.eval_seed,
            video_fps=args.video_fps,
            video_camera=args.video_camera,
            max_episode_steps=args.max_episode_steps,
        )
    write_json(
        output / "completion.json",
        {
            "completed": True,
            "wall_time_seconds": time.perf_counter() - started_at,
            "model_path": str(model_path),
        },
    )
    print(f"Evaluation complete: {output}")
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_evaluation(args)
    except ValueError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
