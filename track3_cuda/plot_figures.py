#!/usr/bin/env python3
"""Generate publication-ready CUDA HalfCheetah-v5 summary figures from archived JSON."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results/halfcheetah_cuda_20261126"
FIG_DIR = RES_DIR / "figures"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sec = json.loads((RES_DIR / "track3_secondary_metrics.json").read_text())

    # Figure A: Course cohort (seeds 0-2) return decomposition (including smooth sweep)
    course = sec["course_seeds_0_2"]
    order_c = [
        ("baseline", "Unmodified\nSAC"),
        ("smooth_0p03", "Smooth\nλ=0.03"),
        ("smooth_0p1", "Smooth\nλ=0.1"),
        ("smooth_0p3", "Smooth\nλ=0.3 (pri.)"),
        ("upright_0p5_smooth_0", "Upright"),
        ("upright_0p5_smooth_0p3", "Smooth +\nupright"),
        ("coord_0p1_smooth_0", "Leg coord."),
        ("coord_0p1_smooth_0p3", "Smooth +\ncoord."),
        ("upright_periodic", "Upright +\ncoord."),
    ]
    labels = [lbl for _, lbl in order_c]
    fwd = [course[k]["forward_reward_mean"] for k, _ in order_c]
    ctrl = [course[k]["control_cost_mean"] for k, _ in order_c]
    ret = [course[k]["clean_return_mean"] for k, _ in order_c]
    ret_sd = [course[k]["clean_return_sd"] for k, _ in order_c]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=180)
    ax.bar(x - 0.18, fwd, width=0.35, label="Forward reward", color="#2b6cb0")
    ax.bar(x + 0.18, ret, width=0.35, yerr=ret_sd, capsize=3, label="Original return (mean ± SD)", color="#2f855a")
    ax.plot(x, ctrl, marker="o", color="#c53030", linewidth=1.6, label="Control cost")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Episode metric (30 det. episodes / seed)")
    ax.set_title("Course Cohort (Seeds 0–2, CUDA 500k): Return Decomposition")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "return_components_course.png")
    plt.close(fig)

    # Figure B: Unified 7-arm CUDA ablation (seeds 5-12, n=8 each)
    core = sec["cuda_seeds_5_12"]
    order_k = [
        ("original_sac", "Unmodified\nSAC"),
        ("smooth_control", "Smooth\ncontrol"),
        ("upright_only", "Upright\nonly"),
        ("upright", "Smooth +\nupright"),
        ("smooth_pitch", "Smooth +\npitch rate"),
        ("pitch_upright", "Smooth + rate\n+ upright"),
        ("pitch_upright_no_smooth", "Pitch rate +\nupright"),
    ]
    labels_k = [lbl for _, lbl in order_k]
    clean_m = [core[k]["clean_return_mean"] for k, _ in order_k]
    r02_m = [core[k]["reset_02_return_mean"] for k, _ in order_k]
    n10_m = [core[k]["obs_010_return_mean"] for k, _ in order_k]

    xk = np.arange(len(labels_k))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=180)
    ax.bar(xk - w, clean_m, width=w, label="Clean (reset=0.10)", color="#2b6cb0")
    ax.bar(xk, r02_m, width=w, label="Reset noise 0.20", color="#4299e1")
    ax.bar(xk + w, n10_m, width=w, label="Obs noise σ=0.10", color="#dd6b20")
    ax.set_xticks(xk)
    ax.set_xticklabels(labels_k, fontsize=8.5)
    ax.set_ylabel("Mean original return")
    ax.set_title("Core CUDA Ablation (Seeds 5–12): Clean vs. Robustness Return")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "robustness_comparison_core.png")
    plt.close(fig)

    print("Saved figures:", sorted(p.name for p in FIG_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
