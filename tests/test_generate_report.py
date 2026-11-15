import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from baseline.visualization.generate_report import (
    build_per_seed_summary,
    generate_report,
    mean_ci95,
    normalized_auc,
)


def _make_run(root: Path, seed: int, offset: float) -> Path:
    run = root / f"seed_{seed}"
    (run / "evaluations").mkdir(parents=True)
    (run / "config.json").write_text(
        json.dumps({"seed": seed, "total_steps": 20}), encoding="utf-8"
    )
    (run / "manifest.json").write_text(
        json.dumps({"software": {"gymnasium": "1.4.0"}}), encoding="utf-8"
    )
    pd.DataFrame(
        [
            {
                "condition": "default",
                "checkpoint_step": 10,
                "n_episodes": 2,
                "mean_return": 1.0 + offset,
                "mean_forward_reward": 3.0,
                "mean_control_cost": 2.0,
                "mean_x_velocity": 0.5,
                "mean_action_change_l2": 0.4,
                "mean_abs_torso_pitch": 0.2,
                "mean_torso_upright_cost": 0.03,
                "mean_upside_down_fraction": 0.0,
                "mean_torso_height": 0.65,
                "mean_coordination_score": 0.2,
                "mean_coordination_frequency_score": 0.4,
                "mean_coordination_phase_score": 0.5,
                "mean_coordination_speed_gate": 0.6,
                "mean_coordination_motion_gate": 0.7,
                "wall_time_seconds": 5.0,
            },
            {
                "condition": "default",
                "checkpoint_step": 20,
                "n_episodes": 2,
                "mean_return": 3.0 + offset,
                "mean_forward_reward": 5.0,
                "mean_control_cost": 2.0,
                "mean_x_velocity": 1.0,
                "mean_action_change_l2": 0.3,
                "mean_abs_torso_pitch": 0.1,
                "mean_torso_upright_cost": 0.01,
                "mean_upside_down_fraction": 0.0,
                "mean_torso_height": 0.67,
                "mean_coordination_score": 0.3,
                "mean_coordination_frequency_score": 0.5,
                "mean_coordination_phase_score": 0.6,
                "mean_coordination_speed_gate": 0.7,
                "mean_coordination_motion_gate": 0.8,
                "wall_time_seconds": 10.0,
            },
            {
                "condition": "robust_noise_0.2",
                "checkpoint_step": 20,
                "n_episodes": 2,
                "mean_return": 2.0 + offset,
                "mean_forward_reward": 4.0,
                "mean_control_cost": 2.0,
                "mean_x_velocity": 0.8,
                "mean_action_change_l2": 0.35,
                "mean_abs_torso_pitch": 0.12,
                "mean_torso_upright_cost": 0.02,
                "mean_upside_down_fraction": 0.0,
                "mean_torso_height": 0.66,
                "mean_coordination_score": 0.25,
                "mean_coordination_frequency_score": 0.45,
                "mean_coordination_phase_score": 0.55,
                "mean_coordination_speed_gate": 0.65,
                "mean_coordination_motion_gate": 0.75,
                "wall_time_seconds": 11.0,
            },
        ]
    ).to_csv(run / "evaluations" / "checkpoints.csv", index=False)
    pd.DataFrame(
        [
            {
                "condition": "default",
                "checkpoint_step": 20,
                "episode_index": 0,
                "episode_seed": 100_000,
                "return": 2.0 + offset,
                "episode_length": 1000,
            },
            {
                "condition": "default",
                "checkpoint_step": 20,
                "episode_index": 1,
                "episode_seed": 100_001,
                "return": 4.0 + offset,
                "episode_length": 1000,
            },
        ]
    ).to_csv(run / "evaluations" / "episodes.csv", index=False)
    pd.DataFrame(
        [
            {
                "timestep": 10,
                "wall_time_seconds": 5.0,
                "train_actor_loss": -1.0,
                "train_critic_loss": 4.0,
            },
            {
                "timestep": 20,
                "wall_time_seconds": 10.0,
                "train_actor_loss": -2.0,
                "train_critic_loss": 2.0,
            },
        ]
    ).to_csv(run / "training_metrics.csv", index=False)
    return run


def test_normalized_auc_uses_trapezoids_over_observed_training_range():
    raw, normalized = normalized_auc([0, 10, 20], [0.0, 2.0, 4.0])
    assert raw == 40.0
    assert normalized == 2.0


def test_mean_ci95_reports_sample_uncertainty():
    summary = mean_ci95([1.0, 2.0, 3.0])
    assert summary["mean"] == 2.0
    assert summary["std"] == 1.0
    assert summary["sem"] == pytest.approx(1.0 / np.sqrt(3))
    assert summary["ci95_low"] < 0.0
    assert summary["ci95_high"] > 4.0


def test_per_seed_summary_selects_final_conditions_and_computes_auc(tmp_path):
    run0 = _make_run(tmp_path, 0, 0.0)
    run1 = _make_run(tmp_path, 1, 1.0)
    table = build_per_seed_summary([run0, run1])

    assert list(table["seed"]) == [0, 1]
    assert list(table["final_default_return"]) == [3.0, 4.0]
    assert list(table["final_robust_return"]) == [2.0, 3.0]
    assert list(table["normalized_training_auc"]) == [2.0, 3.0]
    assert list(table["final_mean_action_change_l2"]) == [0.3, 0.3]
    assert list(table["final_mean_abs_torso_pitch"]) == [0.1, 0.1]
    assert list(table["final_mean_torso_upright_cost"]) == [0.01, 0.01]
    assert list(table["final_mean_torso_height"]) == [0.67, 0.67]
    assert list(table["final_mean_coordination_score"]) == [0.3, 0.3]
    assert list(table["final_mean_coordination_frequency_score"]) == [0.5, 0.5]
    assert list(table["final_mean_coordination_phase_score"]) == [0.6, 0.6]
    assert list(table["final_mean_coordination_speed_gate"]) == [0.7, 0.7]
    assert list(table["final_mean_coordination_motion_gate"]) == [0.8, 0.8]


def test_per_seed_summary_accepts_old_checkpoint_csv_without_coordination(tmp_path):
    run = _make_run(tmp_path, 0, 0.0)
    checkpoint_path = run / "evaluations" / "checkpoints.csv"
    checkpoints = pd.read_csv(checkpoint_path)
    checkpoints = checkpoints.drop(
        columns=[column for column in checkpoints if "coordination" in column]
    )
    checkpoints.to_csv(checkpoint_path, index=False)

    table = build_per_seed_summary([run])

    assert np.isnan(table.loc[0, "final_mean_coordination_score"])
    assert np.isnan(table.loc[0, "final_mean_coordination_phase_score"])


def test_generate_report_writes_tables_and_figures(tmp_path):
    run0 = _make_run(tmp_path / "runs", 0, 0.0)
    run1 = _make_run(tmp_path / "runs", 1, 1.0)
    output = tmp_path / "report"

    generate_report([run0, run1], output)

    assert (output / "tables" / "per_seed_summary.csv").is_file()
    assert (output / "tables" / "cross_seed_summary.csv").is_file()
    assert (output / "tables" / "baseline_summary.tex").is_file()
    candidates = pd.read_csv(output / "tables" / "trajectory_candidates.csv")
    assert set(candidates["candidate_type"]) == {"success_candidate", "failure_candidate"}
    assert set(candidates["episode_seed"]) == {100_000, 100_001}
    assert (output / "figures" / "learning_curve.png").is_file()
    assert (output / "figures" / "training_losses.png").is_file()
    assert (output / "figures" / "final_components.png").is_file()
