"""Apply the existing sham and stress pulses to the scan-selected policy."""

import argparse
from pathlib import Path

import mechanism_impulse_extension as extension
import mechanism_rollouts as rollout
import mechanism_summary as summary
from continuation_curve import digest, read_json, write_json


GROUP = "clean_r50"
LEVELS = (-480, -320, 0, 320, 480)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "output", "prior"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("level", choices=("summarize", *map(str, LEVELS)))
    args = parser.parse_args()
    screen = args.output / "mechanism_summary.json"
    selected = args.output / "holdout/protocol.json"
    selection = read_json(selected)
    if selection["screen_summary_sha256"] != digest(screen) or (
        selection["selected_by_fewest_long_inversions_then_common_pitch_p90"] != GROUP
    ):
        raise ValueError("The policy does not match the frozen selection")
    if args.level == "summarize":
        raw = {}
        impulse = summary.impulse(args.output, raw, policies=(GROUP,), torques=LEVELS)
        for torque in LEVELS:
            rec = read_json(args.output / "impulse" / f"{GROUP}_{torque}.json")
            assert rec["selection_followup_sha256"] == digest(Path(__file__))
        write_json(args.output / "selected_pulse_summary.json", {
            "impulse": impulse, "raw_evaluation_sha256": raw, "screen_summary_sha256": digest(screen),
            "selection_sha256": digest(selected), "episode_count": sum(r["episode_count"] for r in raw.values()),
        })
        return
    rollout.TORQUES += extension.TORQUES
    rollout.IMPULSE_GROUPS += (GROUP,)
    args.study, args.group, args.condition = "impulse", GROUP, args.level
    rollout.save_rollouts(args)
    path = args.output / "impulse" / f"{GROUP}_{args.level}.json"
    write_json(path, read_json(path) | {"selection_followup_sha256": digest(Path(__file__)),
                                       "extension_sha256": digest(Path(extension.__file__))})


if __name__ == "__main__":
    main()
