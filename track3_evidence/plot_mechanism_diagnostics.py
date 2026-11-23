"""Plot checkpoint, observation, continuation and torque-sweep results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


BLUE, ORANGE, GREEN, PURPLE = "#235C8D", "#C05A35", "#267A68", "#785B97"
SCAN = ("clean_r00", "clean_r02", "clean_r05", "clean_r10", "clean_r25", "clean_r50")
LABELS = {"sac_500k": "500k SAC", "smooth_500k": "500k λ = 0.3",
          "clean_r00": "525k SAC control", "clean_r10": "525k SAC pitch rate",
          "course_control": "525k λ = 0.3 control", "course_rate": "525k λ = 0.3 pitch rate"}


def page(title, note, shape):
    fig, axes = plt.subplots(*shape, figsize=(11.7, 8.3), layout="constrained")
    fig.suptitle(title, x=.035, ha="left", fontsize=18, fontweight="bold")
    fig.supxlabel(note, fontsize=9)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    return fig, axes


def build(report, target, holdout, selected_pulse):
    with PdfPages(target, metadata={"Title": "HalfCheetah mechanism diagnostics", "Subject": "Seed 0 follow-up"}) as pdf:
        fig, axes = page("Checkpoint progression and observation noise",
                         "Panels use deterministic episodes 500000–500029 for seed 0. Noise SD = 0.05 in raw observation units.",
                         (2, 2))
        history = report["history"]
        names = ("sac_250k", "sac_300k", "sac_500k", "smooth_500k")
        labels = ("SAC 250k", "SAC 300k", "SAC 500k", "λ = 0.3")
        x = np.arange(4)
        ax = axes[0, 0]
        for i, (cond, label, color) in enumerate((("clean", "Clean", BLUE), ("full", "Noise", ORANGE))):
            ax.bar(x + (i - .5) * .35, [history[g][cond]["mean_speed_m_s"] for g in names],
                   width=.35, color=color, label=label)
        ax.set(xticks=x, xticklabels=labels, ylabel="Mean speed (m/s)", title="A   Speed across saved policies")
        ax.legend(frameon=False)
        ax = axes[0, 1]
        for i, group in enumerate(names):
            ax.plot(x, history[group]["clean"]["action_difference_spectrum"]["band_energy"], "o-",
                    color=(BLUE, GREEN, ORANGE, PURPLE)[i], label=labels[i])
        ax.set(xticks=x, xticklabels=("0–2", "2–4", "4–7", "7–10"), xlabel="Frequency (Hz)",
               ylabel="Mean squared action change", title="B   Clean action-change spectrum")
        ax.legend(frameon=False, fontsize=8)
        mask = report["mask"]
        variables = ("root_pose", "joint_angles", "root_velocity", "joint_velocity", "height", "pitch_angle", "pitch_rate")
        labels = ("Root pose", "Joint angles", "Root velocities", "Joint velocities", "Height", "Pitch angle", "Pitch rate")
        ax = axes[1, 0]
        y = np.arange(len(variables))
        for i, (operation, label, color) in enumerate((("only", "Noise only here", BLUE), ("drop", "Noise omitted here", ORANGE))):
            ax.barh(y + (i - .5) * .34, [mask[f"{operation}_{v}"]["long_inversions"] for v in variables],
                    height=.34, label=label, color=color)
        ax.axvline(mask["full"]["long_inversions"], lw=1.3, linestyle="--", c="#333", label="Full noise")
        ax.set(yticks=y, yticklabels=labels, xlabel="Prolonged inversions / 30", title="C   Paired channel masks")
        ax.invert_yaxis()
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        ax = axes[1, 1]
        k = ("full", "preflip_drop_root_pose", "preflip_drop_joint_angles", "preflip_drop_root_velocity",
             "preflip_drop_joint_velocity")
        ax.bar(np.arange(5), [mask[g]["episode_500029"]["inverted_s"] for g in k], color=[ORANGE] + [BLUE] * 4)
        ax.set(xticks=np.arange(5), xticklabels=("Full", "Root pose", "Joint angle", "Root vel.", "Joint vel."),
               ylabel="Inverted time (s)", title="D   Mask a block at 13.5–15.5 s")
        ax.text(.98,.94,"Episode 500029 only",ha="right",va="top",transform=ax.transAxes,fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = page("High-speed SAC continuation",
                         "All arms resume the same baseline seed 0 checkpoint for 25k steps. Fresh evaluation uses 60 episodes per condition.",
                         (2, 2))
        results = report["continuation"]
        groups = results["groups"]
        matched = results["common_speed_support_all_sweep_weights"]
        weights = [0, .02, .05, .10, .25, .50]
        clean_returns = [groups[g]["clean"]["mean_return"] for g in SCAN]
        original_return = groups["sac_500k"]["clean"]["mean_return"]
        running_pitch = [matched[g]["pitch_abs_p90_deg"] for g in SCAN]
        ax = axes[0, 0]
        ax.plot(weights, clean_returns, "o-", c=BLUE)
        ax.axhline(.98 * original_return, linestyle="--", color=ORANGE, label="98% of the 500k SAC score")
        ax.set(xlabel="Pitch-rate cost weight", ylabel="Original clean return", title="A   Return retention")
        ax.legend(frameon=False, fontsize=8)
        ax = axes[0, 1]
        ax.plot(running_pitch, clean_returns, "o-", color=BLUE)
        for weight, p, r in zip(weights, running_pitch, clean_returns, strict=True):
            ax.annotate(f"{weight:.2f}", (p,r), xytext=(5,5), textcoords="offset points",fontsize=8)
        ax.set(xlabel="Common-speed pitch P90 (°)", ylabel="Original clean return", title="B   Stability and return")
        ax = axes[1, 0]
        inv = [groups[g]["full"]["long_inversions"] for g in SCAN]
        ax.plot(weights, inv, "o-", c=ORANGE)
        ax.axhline(groups["sac_500k"]["full"]["long_inversions"], linestyle="--", color="#444", label="500k SAC")
        if holdout:
            weights_evaluated = (0., .10, .50)
            runs = ("clean_r00", "clean_r10", "clean_r50")
            ax.scatter(weights_evaluated, [holdout["groups"][g]["full"]["long_inversions"] for g in runs],
                       marker="D", c=GREEN, label="Holdout episodes")
        ax.set(xlabel="Pitch-rate cost weight", ylabel="Prolonged inversions / 60", title="C   Noisy evaluation after clean training")
        ax.legend(frameon=False, fontsize=8)
        ax = axes[1, 1]
        noisy = ("noisy_control", "noisy_rate", "noisy_inversion", "noisy_both")
        ticks = ("Control", "Pitch rate", "Inversion", "Both")
        ax.bar(ticks, [results["training_inversions"][g]["inverted_steps"] for g in noisy], color=GREEN)
        for x, g in enumerate(noisy):
            ax.text(x, results["training_inversions"][g]["inverted_steps"], f'{groups[g]["full"]["long_inversions"]}/60',
                    ha="center",va="bottom",fontsize=9)
        ax.set(ylabel="Inverted steps during training", title="D   Training exposure and test inversions")
        ax.text(.99,.97,"Labels show test inversions / 60",transform=ax.transAxes,ha="right",va="top",fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = page("Recovery after a physical torso torque pulse",
                         "A 50 ms pitch torque is applied at 10 s; 40 paired episodes per condition. Recovery uses a half-second upright running window.",
                         (2, 2))
        impulses = report["impulse"] | (selected_pulse["impulse"] if selected_pulse else {})
        for i, (g, cells) in enumerate(impulses.items()):
            t = sorted(int(t) for t in cells)
            runs = [cells[str(torque)] for torque in t]
            style = {"color": (BLUE, ORANGE, GREEN, PURPLE, "#9C6A39", "#517D93", "#B03075")[i],
                     "linestyle": "--" if g in ("sac_500k", "smooth_500k") else "-",
                     "marker": ("s", "^", "o", "o", "d", "d", "P")[i], "ms": 3.5,
                     "label": LABELS.get(g, "525k SAC weight 0.50")}
            for ax, field, ylabel in ((axes[0, 0], "mean_peak_pitch_first_1_s_deg", "Peak absolute pitch (°)"),
                                      (axes[0, 1], "any_inverted_first_5_s", "Any inverted within 5 s (episodes)"),
                                      (axes[1, 0], "mean_recovery_start_censored_at_5_s", "Mean time to recovery (s)"),
                                      (axes[1, 1], "mean_inverted_s_first_5_s", "Mean inverted time (s)")):
                ax.plot(t, [row[field] for row in runs], **style)
                ax.set(xlabel="Applied torque (N·m)", ylabel=ylabel)
        axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--selected-pulse", type=Path)
    args = parser.parse_args()
    holdout = json.loads(args.holdout.read_text()) if args.holdout else None
    pulse = json.loads(args.selected_pulse.read_text()) if args.selected_pulse else None
    build(json.loads(args.summary.read_text()), args.output, holdout, pulse)
