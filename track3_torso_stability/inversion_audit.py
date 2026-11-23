"""Inspect matched rollout trajectories around sustained HalfCheetah inversions."""

import argparse
import json
from pathlib import Path

import numpy as np

from trajectory_metrics import DT, wrapped_pitch


SUSTAINED_STEPS = round(0.5 / DT)
SPEED_WINDOW_STEPS = round(1.0 / DT)


def segments(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2], strict=True)


def mean_speed(speed):
    return float(speed.mean()) if len(speed) else None


def episode_audit(trace):
    speed = trace[:, 0]
    pitch = np.abs(wrapped_pitch(trace))
    inverted = np.cos(trace[:, 2]) < 0
    upright_segments = list(segments(pitch <= 45))
    events = []
    for start, end in segments(inverted):
        if end - start < SUSTAINED_STEPS:
            continue
        recovery = next((max(lo, end) for lo, hi in upright_segments
                         if hi - max(lo, end) >= SPEED_WINDOW_STEPS), None)
        events.append({
            "onset_s": round(float((start + 1) * DT), 3),
            "duration_s": round(float((end - start) * DT), 3),
            "mean_speed_before_m_s": mean_speed(speed[max(0, start - SPEED_WINDOW_STEPS):start]),
            "mean_speed_inverted_m_s": mean_speed(speed[start:end]),
            "recovered_upright_s": round(float((recovery + 1) * DT), 3) if recovery is not None else None,
            "mean_speed_recovered_m_s": (
                mean_speed(speed[recovery:recovery + SPEED_WINDOW_STEPS]) if recovery is not None else None
            ),
        })
    return {
        "episode_mean_speed_m_s": mean_speed(speed),
        "inverted_fraction": float(inverted.mean()),
        "ended_inverted": bool(inverted[-1]),
        "sustained_events": events,
    }


def audit(summary, groups, condition):
    report = json.loads(summary.read_text())
    lower, upper = report["episode_seed_range"]
    episode_ids = list(range(lower, upper + 1))
    cases = []
    counts = dict.fromkeys(groups, 0)
    for reference in report["groups"][groups[0]][condition]["seeds"]:
        seed = reference["training_seed"]
        group_traces = []
        for group in groups:
            name = f"{group}-seed{seed}-{condition}"
            path = summary.parent / "evaluation" / f"{name}.json"
            data = json.loads(path.read_text())
            expected = report["groups"][group][condition]["seeds"][seed]["model_sha256"]
            if data["model_sha256"] != expected or [row["episode_seed"] for row in data["episodes"]] != episode_ids:
                raise ValueError(f"Model or episode IDs differ from the paired summary: {path}")
            with np.load(path.with_suffix(".npz")) as archive:
                group_traces.append(archive["traces"])
        for episode, traces in zip(episode_ids, zip(*group_traces, strict=True), strict=True):
            selected = [group for group, trace in zip(groups, traces, strict=True)
                        if (np.cos(trace[:, 2]) < 0).mean() > .1]
            if not selected:
                continue
            for group in selected:
                counts[group] += 1
            cases.append({"training_seed": seed, "episode_seed": episode, "prolonged_inversion": selected,
                          "groups": {group: episode_audit(trace)
                                     for group, trace in zip(groups, traces, strict=True)}})
    if counts != {group: report["groups"][group][condition]["long_inversions"] for group in groups}:
        raise ValueError("Inversion counts from traces differ from the paired summary")
    return {
        "source_summary": str(summary.absolute()),
        "condition": condition, "episode_seed_range": [lower, upper],
        "sustained_event_min_s": SUSTAINED_STEPS * DT, "upright_recovery_min_s": SPEED_WINDOW_STEPS * DT,
        "long_inversion_counts": counts, "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--condition", default="obs_005")
    args = parser.parse_args()
    print(json.dumps(audit(args.summary, args.groups, args.condition), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
