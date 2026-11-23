"""Replay the selected high-speed weights on independent episode draws."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import mechanism_rollouts as rollout
import mechanism_summary as summary
from continuation_curve import digest, read_json, write_json
from trajectory_metrics import match_speed, upright_samples, wrapped_pitch


EPISODES = (519_100, 60)
GROUPS = ("sac_500k", "clean_r00", "clean_r10", "clean_r50")


def prepare(reference, output):
    screen_path = output / "mechanism_summary.json"
    screen = read_json(screen_path)["continuation"]
    groups = screen["groups"]
    support = screen["common_speed_support_all_sweep_weights"]
    eligible = [group for group in rollout.continuation.CLEAN if group != "clean_r00"
                and groups[group]["clean"]["mean_return"] >= .98 * groups["sac_500k"]["clean"]["mean_return"]
                and groups[group]["clean"]["mean_speed_m_s"] >= .98 * groups["sac_500k"]["clean"]["mean_speed_m_s"]]
    winner = min(eligible, key=lambda group: (groups[group]["full"]["long_inversions"], support[group]["pitch_abs_p90_deg"]))
    if winner != "clean_r50":
        raise ValueError(f"The screening rule selected {winner}")
    root = output / "holdout"
    root.mkdir(exist_ok=True)
    link = root / "continuations"
    if not link.exists():
        link.symlink_to(output / "continuations", target_is_directory=True)
    path = root / "protocol.json"
    record = {"screen_summary_sha256": digest(screen_path), "episode_range": list(EPISODES),
              "groups": list(GROUPS), "source_sha256": digest(Path(__file__)),
              "reference": str(reference), "selected_by_fewest_long_inversions_then_common_pitch_p90": winner}
    if path.exists() and read_json(path) != record:
        raise ValueError("Holdout protocol changed")
    write_json(path, record)
    return root


def finish(root):
    manifest, tapes, values = {}, {}, {}
    for g in GROUPS:
        tapes[g], values[g] = {}, {}
        for mode in ("clean", "full"):
            tape, ids, raw = summary.load(root, "continuation", g, mode, manifest)
            assert raw["holdout_source_sha256"] == digest(Path(__file__))
            tapes[g][mode], values[g][mode] = tape, summary.basic(tape)
    def samples(group):
        tape = tapes[group]["clean"]
        return upright_samples(tape, wrapped_pitch(tape), 45, 1, 100)
    pairs = {}
    for g in ("clean_r10", "clean_r50"):
        for ref in ("sac_500k", "clean_r00"):
            pairs[f"{g}_vs_{ref}"] = {"clean_matched_speed": match_speed(samples(ref), samples(g)),
                                     "paired_long_inversions": summary.inversion_changes(
                                         tapes[ref]["full"], tapes[g]["full"], ids)}
    write_json(root / "holdout_summary.json", {
        "protocol": read_json(root / "protocol.json"), "groups": values, "pairs": pairs,
        "raw_evaluation_sha256": manifest, "episode_count": sum(m["episode_count"] for m in manifest.values()),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "output", "prior"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("group", choices=("prepare", "summarize", *GROUPS))
    args = parser.parse_args()
    root = prepare(args.reference, args.output)
    rollout.EPISODES["continuation"] = EPISODES
    if args.group == "prepare":
        return
    if args.group == "summarize":
        finish(root)
        return
    for mode in ("clean", "full"):
        rollout.save_rollouts(SimpleNamespace(reference=args.reference, output=root, prior=args.prior,
                                               study="continuation", group=args.group, condition=mode))
        path = root / "continuation" / f"{args.group}_{mode}.json"
        write_json(path, read_json(path) | {"holdout_source_sha256": digest(Path(__file__))})


if __name__ == "__main__":
    main()
