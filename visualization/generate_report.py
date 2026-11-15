"""Generate Track 3 tables and figures from immutable run artifacts."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


T_CRITICAL_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def normalized_auc(
    steps: Sequence[float], returns: Sequence[float]
) -> tuple[float, float]:
    x = np.asarray(steps, dtype=np.float64)
    y = np.asarray(returns, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 2:
        return math.nan, math.nan
    order = np.argsort(x)
    x, y = x[order], y[order]
    span = float(x[-1] - x[0])
    if span <= 0:
        return math.nan, math.nan
    raw = float(np.trapezoid(y, x))
    return raw, raw / span


def mean_ci95(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    n = int(len(array))
    if n == 0:
        return {
            "n": 0,
            "mean": math.nan,
            "std": math.nan,
            "sem": math.nan,
            "ci95_low": math.nan,
            "ci95_high": math.nan,
        }
    mean = float(np.mean(array))
    if n == 1:
        return {
            "n": 1,
            "mean": mean,
            "std": math.nan,
            "sem": math.nan,
            "ci95_low": math.nan,
            "ci95_high": math.nan,
        }
    std = float(np.std(array, ddof=1))
    sem = std / math.sqrt(n)
    critical = T_CRITICAL_975.get(n - 1, 1.96)
    half_width = critical * sem
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "sem": sem,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def _read_config(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "config.json").read_text(encoding="utf-8"))


def _final_condition(checkpoints: pd.DataFrame, condition: str) -> pd.Series:
    subset = checkpoints[checkpoints["condition"] == condition]
    if subset.empty:
        raise ValueError(f"No evaluation rows for condition {condition!r}")
    return subset.sort_values("checkpoint_step").iloc[-1]


def _optional_float(row: pd.Series, name: str) -> float:
    return float(row[name]) if name in row.index else math.nan


def build_per_seed_summary(run_dirs: Sequence[str | Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in run_dirs:
        run_dir = Path(item).resolve()
        config = _read_config(run_dir)
        checkpoints = pd.read_csv(run_dir / "evaluations" / "checkpoints.csv")
        default_curve = checkpoints[checkpoints["condition"] == "default"].sort_values(
            "checkpoint_step"
        )
        default = _final_condition(checkpoints, "default")
        robust = _final_condition(checkpoints, "robust_noise_0.2")
        raw_auc, norm_auc = normalized_auc(
            default_curve["checkpoint_step"], default_curve["mean_return"]
        )
        rows.append(
            {
                "seed": int(config["seed"]),
                "run_dir": str(run_dir),
                "final_step": int(default["checkpoint_step"]),
                "final_default_return": float(default["mean_return"]),
                "final_robust_return": float(robust["mean_return"]),
                "robustness_delta": float(
                    robust["mean_return"] - default["mean_return"]
                ),
                "final_forward_reward": float(default["mean_forward_reward"]),
                "final_control_cost": float(default["mean_control_cost"]),
                "final_mean_x_velocity": float(default["mean_x_velocity"]),
                "final_mean_action_change_l2": _optional_float(
                    default, "mean_action_change_l2"
                ),
                "final_mean_abs_torso_pitch": _optional_float(
                    default, "mean_abs_torso_pitch"
                ),
                "final_mean_torso_upright_cost": _optional_float(
                    default, "mean_torso_upright_cost"
                ),
                "final_mean_upside_down_fraction": _optional_float(
                    default, "mean_upside_down_fraction"
                ),
                "final_mean_torso_height": _optional_float(
                    default, "mean_torso_height"
                ),
                "final_mean_coordination_score": _optional_float(
                    default, "mean_coordination_score"
                ),
                "final_mean_coordination_frequency_score": _optional_float(
                    default, "mean_coordination_frequency_score"
                ),
                "final_mean_coordination_phase_score": _optional_float(
                    default, "mean_coordination_phase_score"
                ),
                "final_mean_coordination_speed_gate": _optional_float(
                    default, "mean_coordination_speed_gate"
                ),
                "final_mean_coordination_motion_gate": _optional_float(
                    default, "mean_coordination_motion_gate"
                ),
                "raw_training_auc": raw_auc,
                "normalized_training_auc": norm_auc,
                "wall_time_seconds": float(default["wall_time_seconds"]),
            }
        )
    return pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)


def build_cross_seed_summary(per_seed: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        "final_default_return",
        "final_robust_return",
        "robustness_delta",
        "final_forward_reward",
        "final_control_cost",
        "final_mean_x_velocity",
        "final_mean_action_change_l2",
        "final_mean_abs_torso_pitch",
        "final_mean_torso_upright_cost",
        "final_mean_upside_down_fraction",
        "final_mean_torso_height",
        "final_mean_coordination_score",
        "final_mean_coordination_frequency_score",
        "final_mean_coordination_phase_score",
        "final_mean_coordination_speed_gate",
        "final_mean_coordination_motion_gate",
        "raw_training_auc",
        "normalized_training_auc",
        "wall_time_seconds",
    )
    rows = []
    for metric in metrics:
        rows.append({"metric": metric, **mean_ci95(per_seed[metric].to_numpy())})
    return pd.DataFrame(rows)


def build_trajectory_candidates(
    run_dirs: Sequence[str | Path], candidates_per_type: int = 2
) -> pd.DataFrame:
    """Select high/low-return final episodes for qualitative video review."""
    rows: list[dict[str, Any]] = []
    for item in run_dirs:
        run_dir = Path(item).resolve()
        config = _read_config(run_dir)
        episodes = pd.read_csv(run_dir / "evaluations" / "episodes.csv")
        default = episodes[episodes["condition"] == "default"]
        final_step = default["checkpoint_step"].max()
        final = default[default["checkpoint_step"] == final_step].sort_values("return")
        selections = (
            ("failure_candidate", final.head(candidates_per_type)),
            ("success_candidate", final.tail(candidates_per_type).sort_values("return", ascending=False)),
        )
        for candidate_type, selection in selections:
            for rank, (_, episode) in enumerate(selection.iterrows(), start=1):
                rows.append(
                    {
                        "training_seed": int(config["seed"]),
                        "candidate_type": candidate_type,
                        "rank": rank,
                        "episode_seed": int(episode["episode_seed"]),
                        "return": float(episode["return"]),
                        "episode_length": int(episode["episode_length"]),
                        "checkpoint_step": int(final_step),
                        "run_dir": str(run_dir),
                    }
                )
    return pd.DataFrame(rows)


def _save_figure(fig: plt.Figure, target: Path) -> None:
    fig.tight_layout()
    fig.savefig(target.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(target.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _plot_learning_curve(run_dirs: Sequence[Path], output: Path) -> None:
    curves = []
    fig, axis = plt.subplots(figsize=(7.0, 4.2))
    for run_dir in run_dirs:
        config = _read_config(run_dir)
        checkpoints = pd.read_csv(run_dir / "evaluations" / "checkpoints.csv")
        curve = checkpoints[checkpoints["condition"] == "default"].copy()
        curve["seed"] = int(config["seed"])
        curves.append(curve)
        axis.plot(
            curve["checkpoint_step"],
            curve["mean_return"],
            alpha=0.35,
            linewidth=1.2,
            label=f"seed {config['seed']}",
        )
    combined = pd.concat(curves, ignore_index=True)
    aggregate = combined.groupby("checkpoint_step")["mean_return"].agg(
        ["mean", "std", "count"]
    )
    x = aggregate.index.to_numpy(dtype=float)
    mean = aggregate["mean"].to_numpy(dtype=float)
    axis.plot(x, mean, color="black", linewidth=2.2, label="seed mean")
    if len(run_dirs) > 1:
        std = aggregate["std"].fillna(0).to_numpy(dtype=float)
        axis.fill_between(x, mean - std, mean + std, color="black", alpha=0.14)
    axis.set(xlabel="Environment steps", ylabel="Mean episodic return")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, ncol=2)
    _save_figure(fig, output / "learning_curve")


def _plot_losses(run_dirs: Sequence[Path], output: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.2), sharex=True)
    found = False
    for run_dir in run_dirs:
        path = run_dir / "training_metrics.csv"
        if not path.exists():
            continue
        config = _read_config(run_dir)
        metrics = pd.read_csv(path)
        for axis, column, label in (
            (axes[0], "train_actor_loss", "Actor loss"),
            (axes[1], "train_critic_loss", "Critic loss"),
        ):
            if column in metrics:
                axis.plot(
                    metrics["timestep"],
                    metrics[column],
                    linewidth=1.1,
                    label=f"seed {config['seed']}",
                )
                axis.set_ylabel(label)
                axis.grid(alpha=0.25)
                found = True
    axes[-1].set_xlabel("Environment steps")
    if found:
        axes[0].legend(frameon=False, ncol=3)
    else:
        axes[0].text(0.5, 0.5, "No training_metrics.csv found", ha="center")
    _save_figure(fig, output / "training_losses")


def _plot_components(run_dirs: Sequence[Path], output: Path) -> None:
    records = []
    for run_dir in run_dirs:
        config = _read_config(run_dir)
        checkpoints = pd.read_csv(run_dir / "evaluations" / "checkpoints.csv")
        for condition in ("default", "robust_noise_0.2"):
            row = _final_condition(checkpoints, condition)
            records.append(
                {
                    "seed": int(config["seed"]),
                    "condition": condition,
                    "return": row["mean_return"],
                    "forward reward": row["mean_forward_reward"],
                    "control cost": row["mean_control_cost"],
                    "x velocity": row["mean_x_velocity"],
                }
            )
    data = pd.DataFrame(records)
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.2))
    colors = ["#3973ac", "#d97932"]
    for axis, metric in zip(axes.flat, ("return", "forward reward", "control cost", "x velocity")):
        grouped = data.groupby("condition")[metric]
        conditions = ["default", "robust_noise_0.2"]
        means = [grouped.get_group(condition).mean() for condition in conditions]
        stds = [grouped.get_group(condition).std(ddof=1) for condition in conditions]
        yerr = None if len(run_dirs) == 1 else np.nan_to_num(stds, nan=0.0)
        axis.bar(["default", "noise 0.2"], means, yerr=yerr, color=colors, capsize=4)
        axis.set_title(metric.title())
        axis.grid(axis="y", alpha=0.25)
    _save_figure(fig, output / "final_components")


def generate_report(run_dirs: Sequence[str | Path], output_dir: str | Path) -> Path:
    if not run_dirs:
        raise ValueError("At least one run directory is required")
    resolved_runs = [Path(path).resolve() for path in run_dirs]
    output = Path(output_dir).resolve()
    tables = output / "tables"
    figures = output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    per_seed = build_per_seed_summary(resolved_runs)
    cross_seed = build_cross_seed_summary(per_seed)
    trajectory_candidates = build_trajectory_candidates(resolved_runs)
    per_seed.to_csv(tables / "per_seed_summary.csv", index=False)
    cross_seed.to_csv(tables / "cross_seed_summary.csv", index=False)
    trajectory_candidates.to_csv(tables / "trajectory_candidates.csv", index=False)
    (tables / "baseline_summary.tex").write_text(
        cross_seed.to_latex(index=False, float_format=lambda value: f"{value:.4g}"),
        encoding="utf-8",
    )
    _plot_learning_curve(resolved_runs, figures)
    _plot_losses(resolved_runs, figures)
    _plot_components(resolved_runs, figures)
    (output / "report_manifest.json").write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "run_dirs": [str(path) for path in resolved_runs],
                "auc_definition": (
                    "Trapezoidal area over observed default-condition evaluation checkpoints; "
                    "normalized AUC divides by the observed step span."
                ),
                "uncertainty_definition": (
                    "Sample standard deviation and two-sided 95% Student-t confidence interval "
                    "across seeds."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        action="append",
        required=True,
        help="Completed run directory; repeat once per seed.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = generate_report(args.run_dir, args.output_dir)
    print(f"Report materials written to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
