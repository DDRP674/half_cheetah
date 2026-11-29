"""Stress the same paired torque test after the initial sweep yielded no inversions."""

import argparse
from pathlib import Path

import mechanism_rollouts as rollout
from continuation_curve import digest, read_json, write_json


TORQUES = (-480, -320, 320, 480)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "output", "prior"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("group", choices=rollout.IMPULSE_GROUPS)
    parser.add_argument("condition", type=int, choices=TORQUES)
    args = parser.parse_args()
    args.study = "impulse"
    rollout.TORQUES += TORQUES
    rollout.save_rollouts(args)
    path = args.output / "impulse" / f"{args.group}_{args.condition}.json"
    write_json(path, read_json(path) | {"extension_sha256": digest(Path(__file__))})


if __name__ == "__main__":
    main()
