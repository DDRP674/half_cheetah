"""Quantify large pitch excursions shortly before archived sustained inversions."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from statistics import median

import numpy as np

from trajectory_metrics import DT, wrapped_pitch


THRESHOLDS_DEG = (30, 45, 60)
LOOKBACK_S = 1.


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(combined):
    report = load(combined)
    summaries = {}
    for batch, source in report["source_runs"].items():
        path = Path(source["source"])
        if digest(path) != source["source_sha256"]:
            raise ValueError(f"Archived summary differs from its hash: {path}")
        summaries[batch] = path, load(path)

    @lru_cache(maxsize=32)
    def traces(batch, group, seed, condition):
        path, summary = summaries[batch]
        name = f"{group}-seed{seed}-{condition}"
        trace = path.parent / "evaluation" / f"{name}.npz"
        if digest(trace) != summary["raw_evaluation_sha256"][name]["traces_sha256"]:
            raise ValueError(f"Archived trace differs from its hash: {trace}")
        with np.load(trace) as raw:
            return raw["traces"]

    rows = []
    for case in report["cases"]:
        batch, seed, condition = (case[key] for key in ("batch", "training_seed", "condition"))
        start, _ = summaries[batch][1]["episode_seed_range"]
        index = case["episode_seed"] - start
        onset = round(case["onset_s"] / DT) - 1
        begin = max(0, onset - round(LOOKBACK_S / DT))
        failed = traces(batch, case["group"], seed, condition)[index]
        if np.cos(failed[onset, 2]) >= 0:
            raise ValueError(f"Recorded inversion onset conflicts with trace: {case['episode_seed']}")
        pitch = np.abs(wrapped_pitch(failed[begin:onset]))
        reference = case["reference"]
        control = np.abs(wrapped_pitch(traces(batch, reference, seed, condition)[index, begin:onset])) if reference else None
        excursion = {}
        for threshold in THRESHOLDS_DEG:
            hits = np.flatnonzero(pitch >= threshold)
            excursion[str(threshold)] = {
                "lead_time_s": round((onset - begin - int(hits[0])) * DT, 3) if len(hits) else None,
                "reference_crosses": bool(np.any(control >= threshold)) if control is not None else None,
            }
        rows.append({key: case[key] for key in ("batch", "condition", "group", "reference",
                                                "training_seed", "episode_seed", "onset_s")} | {"excursions": excursion})
    aggregate = {}
    for condition in ("all", *sorted({row["condition"] for row in rows})):
        items = [row for row in rows if condition == "all" or row["condition"] == condition]
        result = {}
        for threshold in THRESHOLDS_DEG:
            values = [row["excursions"][str(threshold)] for row in items]
            lead = [row["lead_time_s"] for row in values if row["lead_time_s"] is not None]
            control = [row["reference_crosses"] for row in values if row["reference_crosses"] is not None]
            result[str(threshold)] = {"failure_windows_crossing": len(lead), "failure_cases": len(items),
                                      "reference_windows_crossing": sum(control), "matched_windows": len(control),
                                      "median_lead_s_among_crossings": median(lead) if lead else None}
        aggregate[condition] = result
    return {"source_sha256": digest(combined), "lookback_s": LOOKBACK_S,
            "condition_counts": aggregate, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("combined_summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = json.dumps(audit(args.combined_summary), indent=2, allow_nan=False) + "\n"
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
