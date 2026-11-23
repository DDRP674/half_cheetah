"""Plot the primary comparison's learning-time action changes and spectrum."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


GROUPS = ("baseline", "smooth_0p3")
LABELS = ("SAC", "λ = 0.3")
COLORS = ("#276187", "#b55132")


def build(source, output):
    records = [json.loads((source / f"action-seed{seed}.json").read_text()) for seed in range(3)]
    assert [row["training_seed"] for row in records] == list(range(3))
    edges = records[0]["frequency_band_edges_hz"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"}):
        fig, (curve, spectrum) = plt.subplots(1, 2, figsize=(9, 2.65), layout="constrained")
        for offset, (group, label, color) in enumerate(zip(GROUPS, LABELS, COLORS, strict=True)):
            entries = [row["groups"][group] for row in records]
            points = np.asarray([row["training_curve"] for row in entries])
            for series in points:
                curve.plot(series[:, 0] / 1000, series[:, 1], color=color, alpha=.25, lw=.9)
            curve.plot(points[0, :, 0] / 1000, points[:, :, 1].mean(axis=0), color=color, lw=2.0, label=label)
            values = np.asarray([row["difference_energy_per_frequency_band"] for row in entries])
            x = np.arange(values.shape[1]) + (offset - .5) * .35
            spectrum.bar(x, values.mean(0), width=.35, color=color, label=label)
            for i, jitter in enumerate((-.08, 0, .08)):
                spectrum.scatter(x + jitter, values[i], c="white", edgecolors=color, linewidths=.8, s=15, zorder=3)
        curve.set(xlabel="Environment steps (thousands)",
                  ylabel="Mean action-change L2", xticks=(50, 150, 250, 350, 500))
        curve.set_title("A   Action change across checkpoints", loc="left")
        spectrum.set(xlabel="Temporal frequency (Hz)",
                     ylabel="Mean squared L2 contribution")
        spectrum.set_title("B   Final action-change spectrum", loc="left")
        spectrum.set_xticks(range(len(edges) - 1), [f"{lo}–{hi}" for lo, hi in zip(edges[:-1], edges[1:], strict=True)])
        curve.legend(loc="lower right", frameon=False, fontsize=8)
        for axis in (curve, spectrum):
            axis.grid(axis="y", color="#dce3e7", linewidth=.6)
            axis.set_axisbelow(True)
        fig.savefig(output, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
