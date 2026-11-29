"""Split root-pose noise into height and pitch-angle contributions."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import mechanism_rollouts as rollout
from continuation_curve import digest, read_json, write_json


MODES = ("only_pitch_angle", "drop_pitch_angle")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "output", "prior"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("condition", choices=MODES)
    args = parser.parse_args()
    rollout.CHANNELS["pitch_angle"] = (1,)
    rollout.MASKS += MODES
    rollout.save_rollouts(SimpleNamespace(**vars(args), group="sac_500k", study="mask"))
    path = args.output / "mask" / f"sac_500k_{args.condition}.json"
    write_json(path, read_json(path) | {"extension_sha256": digest(Path(__file__)), "pitch_angle_index": 1})


if __name__ == "__main__":
    main()
