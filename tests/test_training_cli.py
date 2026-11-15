import numpy as np
import pytest

from baseline.callbacks import metric_row
from baseline.evaluate_mujoco import build_parser as build_evaluation_parser
from baseline.train_mujoco import build_parser, resolved_config, validate_args


def test_official_defaults_match_track_three_budget():
    args = build_parser().parse_args([])
    config = resolved_config(args)

    assert config["env_id"] == "HalfCheetah-v5"
    assert config["algo"] == "sac"
    assert config["total_steps"] == 500_000
    assert config["eval_freq"] == 50_000
    assert config["eval_episodes"] == 30
    assert config["reset_noise_scale"] == 0.1
    assert config["robust_reset_noise_scale"] == 0.2
    assert config["deterministic_eval"] is True
    assert config["observation_normalization"] is False
    assert config["save_replay_buffer"] is True
    assert config["video_camera"] == "track"
    assert config["policy"] == "MlpPolicy"
    assert config["action_smoothness_lambda"] == 0.0
    assert config["torso_upright_lambda"] == 0.0
    assert config["coordination_lambda"] == 0.0


def test_seed_and_smoke_overrides_are_reflected_in_resolved_config():
    args = build_parser().parse_args(
        [
            "--seed",
            "2",
            "--total-steps",
            "20",
            "--eval-freq",
            "10",
            "--eval-episodes",
            "1",
            "--max-episode-steps",
            "4",
            "--video-episodes",
            "0",
            "--action-smoothness-lambda",
            "0.1",
            "--torso-upright-lambda",
            "0.5",
            "--coordination-lambda",
            "0.1",
        ]
    )
    validate_args(args)
    config = resolved_config(args)

    assert config["seed"] == 2
    assert config["total_steps"] == 20
    assert config["eval_freq"] == 10
    assert config["max_episode_steps"] == 4
    assert config["video_episodes"] == 0
    assert config["action_smoothness_lambda"] == 0.1
    assert config["torso_upright_lambda"] == 0.5
    assert config["coordination_lambda"] == 0.1


@pytest.mark.parametrize(
    "argv,message",
    [
        (["--total-steps", "0"], "total_steps"),
        (["--eval-freq", "0"], "eval_freq"),
        (["--eval-episodes", "0"], "eval_episodes"),
        (["--reset-noise-scale", "-0.1"], "reset_noise_scale"),
        (["--action-smoothness-lambda", "-0.1"], "action_smoothness_lambda"),
        (["--action-smoothness-lambda", "nan"], "action_smoothness_lambda"),
        (["--action-smoothness-lambda", "inf"], "action_smoothness_lambda"),
        (["--torso-upright-lambda", "-0.1"], "torso_upright_lambda"),
        (["--torso-upright-lambda", "nan"], "torso_upright_lambda"),
        (["--torso-upright-lambda", "inf"], "torso_upright_lambda"),
        (["--coordination-lambda", "-0.1"], "coordination_lambda"),
        (["--coordination-lambda", "nan"], "coordination_lambda"),
        (["--coordination-lambda", "inf"], "coordination_lambda"),
    ],
)
def test_invalid_budget_arguments_are_rejected(argv, message):
    args = build_parser().parse_args(argv)
    with pytest.raises(ValueError, match=message):
        validate_args(args)


def test_metric_row_has_stable_loss_columns_before_and_after_learning_starts():
    empty = metric_row({}, timestep=10, wall_time_seconds=1.5)
    populated = metric_row(
        {"train/actor_loss": -2.0, "train/critic_loss": 4.0},
        timestep=1_000,
        wall_time_seconds=8.0,
    )

    assert list(empty) == list(populated)
    assert np.isnan(empty["train_actor_loss"])
    assert populated["train_actor_loss"] == -2.0
    assert populated["train_critic_loss"] == 4.0


def test_standalone_evaluation_defaults_match_handbook():
    args = build_evaluation_parser().parse_args(
        ["--model-path", "model.zip", "--output-dir", "evaluation"]
    )
    assert args.env_id == "HalfCheetah-v5"
    assert args.eval_episodes == 30
    assert args.eval_seed == 100_000
    assert args.reset_noise_scale == 0.1
    assert args.robust_reset_noise_scale == 0.2
    assert args.video_episodes == 1
    assert args.video_camera == "track"
