"""Build the Track 3 experiment figure supplement from saved evaluation outputs."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from replays import METHODS

ROOT = Path(__file__).resolve().parents[1]
SHORT = ("SAC", "Action 0.03", "Action 0.1", "Action 0.3", "Upright", "Upright + action",
         "Coordination", "Coordination + action", "Observation noise")
SEEDS = ("#225F9A", "#EC7E42", "#24886D")
PALETTE = ("#42637E", "#6A4C93", "#D16D49", "#24886D", "#81A7BD")
DARK, TEXT, MUTED, GRID = "#142A3D", "#284155", "#4E6375", "#DEE6ED"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13, "axes.titleweight": "bold",
    "text.color": DARK, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#B5C5D1", "pdf.fonttype": 42,
})


def read(path):
    return json.loads(path.read_text())


def page(number, title, subtitle, foot):
    fig = plt.figure(figsize=(12, 8.4), facecolor="white")
    fig.text(.055, .95, "AIAA 4220  /  TRACK 3 HALFCHEETAH", color=MUTED, weight="bold", fontsize=11)
    fig.text(.055, .899, title, color=DARK, weight="bold", fontsize=24)
    fig.text(.055, .861, subtitle, color=TEXT, fontsize=11)
    fig.add_artist(Line2D([.055, .945], [.83, .83], transform=fig.transFigure, color=GRID, lw=1.1))
    fig.add_artist(Line2D([.055, .945], [.076, .076], transform=fig.transFigure, color=GRID, lw=1.1))
    fig.text(.055, .047, foot, color=MUTED, fontsize=8.8)
    fig.text(.945, .047, f"{number} / 8", color=MUTED, fontsize=9, ha="right")
    return fig


def horizontal(ax, labels, groups, title, unit="", dots=True):
    y = np.arange(len(labels))
    m = [mean(g) for g in groups]
    for i, values in enumerate(groups):
        if dots:
            sd = stdev(values) if len(values) > 1 else 0
            ax.hlines(i, m[i] - sd, m[i] + sd, color="#8DA5B9", lw=2, zorder=1)
            ax.scatter(values, np.full(len(values), i), c=SEEDS[:len(values)], s=18, zorder=3)
            ax.scatter(m[i], i, marker="|", c=DARK, s=170, linewidths=1.7, zorder=4)
        else:
            ax.barh(i, m[i], height=.5, color=PALETTE[i % len(PALETTE)], alpha=.9)
            ax.annotate(f" {m[i]:g}", (m[i], i), ha="left", va="center", fontsize=9)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", pad=9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(unit, loc="right", labelpad=4)
    ax.grid(axis="x", color=GRID, lw=.75)
    ax.set_axisbelow(True)
    if not dots:
        ax.set_xlim(0, max(m) * 1.19 if max(m) > 0 else 1)


def grid(fig, rows, cols, *, left=.15, right=.945, top=.79, bottom=.145, wspace=.58, hspace=.58):
    return fig.add_gridspec(rows, cols, left=left, right=right, top=top, bottom=bottom,
                           hspace=hspace, wspace=wspace).subplots(squeeze=False)


def emit(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


def build(data, target):
    source = read(data / "matrix.json")
    curve_data, endpoints = source["curves"], source["endpoints"]
    keys = list(METHODS)
    assert list(curve_data) == list(endpoints) == keys
    actor_path = ROOT / "track3_actor_smoothness/results"
    a10 = read(actor_path / "pilot_100k_summary.json")
    a1 = read(actor_path / "pilot_100k_actor_w1_summary.json")
    torso_path = ROOT / "track3_torso_stability/results"
    ablation = read(torso_path / "ablation_525k_summary.json")
    confirm = read(torso_path / "confirmation_525k_summary.json")
    with PdfPages(target, metadata={"Title": "Track 3 HalfCheetah experiment figures"}) as pdf:
        fig = page(1, "Training curves for all nine 500k configurations",
                   "All 27 runs share the same checkpoint schedule and default evaluation protocol.",
                   "Periodic checkpoints use 30 deterministic episodes at each step. The last point is the periodic checkpoint.")
        axes = grid(fig, 3, 3, left=.086, top=.77, bottom=.16, wspace=.28, hspace=.63)
        for index, (ax, group, name) in enumerate(zip(axes.flat, keys, SHORT, strict=True)):
            for points, color in zip(curve_data[group], SEEDS, strict=True):
                p = np.array(points)
                ax.plot(p[:, 0] / 1000, p[:, 1], lw=1.55, color=color)
            ax.set_title(name, loc="left", pad=6, fontsize=10.5)
            ax.set_ylim(-600, 10600)
            ax.set_xlim(50, 500)
            ax.set_xticks([50, 250, 500])
            ax.set_yticks([0, 5000, 10000])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:g}k" if v else "0"))
            ax.grid(axis="y", color=GRID, lw=.75)
            if index % 3:
                ax.set_yticklabels([])
            if index < 6:
                ax.set_xticklabels([])
        fig.legend([Line2D([], [], color=c, lw=2) for c in SEEDS], ["Seed 0", "Seed 1", "Seed 2"],
                   ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, .105))
        fig.text(.033, .48, "Mean original return", color=TEXT, rotation=90, ha="center", va="center")
        fig.text(.88, .11, "Training steps (thousands)", ha="right", color=TEXT)
        emit(pdf, fig)

        fig = page(2, "Final return across clean, reset and noise conditions",
                   "Original task return from the same evaluation episodes for all 500k configurations.",
                   "Colored dots show training seeds. Dark ticks are means. Lines span mean ± one sample SD. Each seed uses 30 episodes.")
        axes = grid(fig, 2, 2)
        for ax, condition, title in zip(axes.flat, ("clean", "reset_02", "obs_005", "obs_010"),
                ("Default reset", "Reset noise scale 0.2", "Observation noise SD 0.05", "Observation noise SD 0.10"), strict=True):
            horizontal(ax, SHORT, [[row["return"] for row in endpoints[g][condition]] for g in keys], title, "Return")
            ax.set_xlim(-500, 11100)
        emit(pdf, fig)

        fig = page(3, "Speed, control cost, action change and inversions",
                   "Return rewards progress and subtracts control cost. Posture failure is measured separately.",
                   "The first three panels use default resets. Prolonged inversion means beyond ±90° for more than 10% of the episode.")
        axes = grid(fig, 2, 2)
        for ax, metric, title, unit in zip(list(axes.flat)[:3], ("mean_x_velocity", "control_cost", "mean_action_change_l2"),
                ("Forward speed", "Control cost", "Successive action change"), ("m/s", "Cost / episode", "L2 distance"), strict=True):
            horizontal(ax, SHORT, [[r[metric] for r in endpoints[g]["clean"]] for g in keys], title, unit)
        ax = axes[1, 1]
        colors = ("#42637E", "#D16D49")
        y = np.arange(len(keys))
        for i, cond in enumerate(("obs_005", "obs_010")):
            ax.barh(y + .19 * (2*i-1), [sum(r["inversions"] for r in endpoints[g][cond]) for g in keys],
                    height=.34, label=("SD 0.05", "SD 0.10")[i], color=colors[i])
        ax.set(yticks=y, yticklabels=SHORT, xlim=(0, 90), xlabel="Episodes / 90")
        ax.invert_yaxis()
        ax.set_title("Prolonged inversions under noise", loc="left", pad=9)
        ax.legend(frameon=False, loc="lower right", fontsize=8.3)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        emit(pdf, fig)

        fig = page(4, "Both 100k temporal actor-loss pilots",
                   "Actor-loss weights 10 and 1 were compared with the same 100k SAC and fixed action-cost checkpoints.",
                   "These are development runs at 100k. Each seed and condition uses 30 paired evaluation episodes (502000–502029).")
        labels = ("SAC", "Action cost 0.3", "Actor weight 10", "Actor weight 1")
        groups = (a10["baseline"], a10["smooth_0p3"], a10["temporal_actor"], a1["temporal_actor"])
        axes = grid(fig, 2, 2)
        for ax, cond, metric, title, unit in (
            (axes[0, 0], "clean", "return", "Default return", "Return"),
            (axes[0, 1], "obs_005", "return", "Noisy return (SD 0.05)", "Return"),
            (axes[1, 0], "clean", "pitch_abs_p90_deg", "Default torso pitch P90", "Degrees"),
            (axes[1, 1], "obs_005", None, "Prolonged inversions under noise", "Episodes / 90"),
        ):
            values = [[r[metric] for r in g[cond]["seeds"]] if metric else [g[cond]["long_inversion_cases"]] for g in groups]
            horizontal(ax, labels, values, title, unit, dots=metric is not None)
        emit(pdf, fig)

        fig = page(5, "Exploratory torso-cost ablation and confirmation",
                   "These 525k runs start from the separate upright + action-cost parent.",
                   "Top panels use shared speed bins in the clean ablation. Bottom panels report complete rollouts under observation noise SD 0.05.")
        axes = grid(fig, 2, 2)
        gkeys = ("control", "pitch_rate_only", "inversion_only", "torso_cost")
        labels = ("525k control", "Pitch rate", "Extra inversion", "Both costs")
        for ax, k, title, unit in zip(axes[0], ("pitch_abs_p90_deg", "pitch_abs_change_deg_s"),
                                      ("Matched pitch P90", "Matched absolute pitch-change rate"), ("Degrees", "Degrees/s"), strict=True):
            vals = [[row["four_group_comparison"][g][k] for row in ablation["matched_speed"]["clean"]] for g in gkeys]
            horizontal(ax, labels, vals, title, unit)
        horizontal(axes[1, 0], labels, [[ablation["groups"][g]["obs_005"]["long_inversions"]] for g in gkeys],
                   "Ablation inversions", "Episodes / 90", dots=False)
        gkeys = ("parent", "control", "pitch_rate_only")
        horizontal(axes[1, 1], ("500k parent", "525k control", "525k pitch rate"),
                   [[confirm["groups"][g]["obs_005"]["long_inversions"]] for g in gkeys],
                   "Fresh-episode inversions", "Episodes / 180", dots=False)
        emit(pdf, fig)

        fig = page(6, "Motion traces behind the video comparisons",
                   "Replay clocks are synchronized within each row. Inversion corresponds to |torso pitch| above 90°.",
                   "Thin traces are saved at 20 Hz. Speed is a trailing 0.5 s mean. Episodes illustrate behavior, while rates are reported in aggregate.")
        axes = grid(fig, 3, 2, left=.09, top=.795, bottom=.16, hspace=.64, wspace=.22)
        row_specs = (("noise", "Matched noise case", (0, 1)), ("torso", "Torso fine-tune", (0, 3)),
                     ("fresh", "Fresh noise case", (0, 1, 2)))
        t = np.arange(1, 1001) / 20
        for row_index, (scene, label, indices) in enumerate(row_specs):
            case = read(data / f"{scene}-receipt.json")
            with np.load(data / f"{scene}-trace.npz") as raw:
                trajectories = raw["traces"]
            speed_ax, pitch_ax = axes[row_index]
            for n, index in enumerate(indices):
                data_row = trajectories[index]
                vel = np.convolve(np.pad(data_row[:, 0], (9, 0), mode="edge"), np.full(10, .1), "valid")
                name = case["panels"][index]["label"]
                speed_ax.plot(t, vel, color=PALETTE[n], lw=1.15, label=name)
                pitch_ax.plot(t, data_row[:, 1], color=PALETTE[n], lw=.82)
            for ax in (speed_ax, pitch_ax):
                ax.set_xlim(0, 50)
                ax.grid(color=GRID, lw=.55)
            speed_ax.set_title(f"{label}  ·  seed {case['training_seed']} / ep {case['episode']}", loc="left", fontsize=10)
            pitch_ax.set_title("Signed torso pitch", loc="left", fontsize=10)
            speed_ax.set_ylabel("m/s")
            pitch_ax.set_ylabel("Degrees")
            if scene == "torso":
                pitch_ax.set_ylim(-35, 35)
            else:
                pitch_ax.set_ylim(-185, 185)
                pitch_ax.set_yticks([-180, -90, 0, 90, 180])
                for limit in (-90, 90):
                    pitch_ax.axhline(limit, linestyle="--", c="#7991A3", lw=.85)
            speed_ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), frameon=False, ncol=len(indices),
                            fontsize=7.6, handlelength=1.4, columnspacing=.9, borderaxespad=.05)
        emit(pdf, fig)

        primary = read(torso_path / "primary_parent_ablation_525k_summary.json")
        fig = page(7, "Torso ablation from the course checkpoints",
                   "All four 525k arms start from the three λ = 0.3 checkpoints in the primary table.",
                   "Paired evaluation uses 180 episodes per condition and policy. The clean pitch panels match speed within each episode.")
        axes = grid(fig, 2, 2, left=.15, wspace=.45)
        for ax, key, title, label in (
            (axes[0, 0], "pitch_abs_p90_deg", "Clean matched-speed pitch P90", "Degrees"),
            (axes[0, 1], "pitch_abs_change_deg_s", "Clean matched-speed pitch-change rate", "Degrees/s"),
        ):
            pairs = [row["pitch_rate_only_vs_control"] for row in primary["matched_speed"]["clean"]]
            horizontal(ax, ("525k control", "Pitch rate"),
                       [[row[side][key] for row in pairs] for side in ("reference", "candidate")], title, label)
        group_names = ("fixed_0p3", "control", "pitch_rate_only", "inversion_only", "torso_cost")
        labels = ("500k λ = 0.3", "525k control", "Pitch rate", "Extra inversion", "Both costs")
        horizontal(axes[1, 0], labels, [[seed["return"] for seed in primary["groups"][group]["clean"]["seeds"]]
                   for group in group_names], "Clean original return", "Return")
        horizontal(axes[1, 1], labels, [[primary["groups"][group]["obs_005"]["long_inversions"]]
                   for group in group_names], "Prolonged inversions under noise", "Episodes / 180", dots=False)
        emit(pdf, fig)

        fig = page(8, "Command variation in the primary comparison",
                   "The full-episode action-change increase reverses on speed-matched upright samples.",
                   "Each row uses paired episode IDs. Coverage is matched frame mass as a share of all post-5 s command differences.")
        diagnostic = data / "action_variation"
        ax = fig.add_axes([.055, .40, .89, .39])
        ax.imshow(plt.imread(diagnostic / "figure.png"))
        ax.axis("off")
        rows = [read(diagnostic / f"action-seed{seed}.json")["matched_upright_change"] for seed in range(3)]
        values = [[str(seed), *(f"{item:.3f}" for item in row["mean_l2_by_policy"]),
                   f'{row["step_mass"] / (30 * 899):.1%}']
                  for seed, row in enumerate(rows)]
        ax = fig.add_axes([.20, .15, .60, .18])
        ax.axis("off")
        table = ax.table(cellText=values, colLabels=("Seed", "SAC L2", "λ = 0.3 L2", "Coverage"), loc="center")
        table.scale(1, 1.5)
        for (i, _), cell in table.get_celld().items():
            cell.set_edgecolor(GRID)
            if i == 0:
                cell.set_facecolor("#e9f0f4")
                cell.set_text_props(weight="bold")
        emit(pdf, fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    build(args.data, args.target)
