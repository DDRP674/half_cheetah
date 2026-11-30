#!/usr/bin/env python3
"""Download and SHA-256-verify CUDA HalfCheetah-v5 weights from GitHub Releases."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

WEIGHTS_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = WEIGHTS_DIR / "manifest.json"
OUT_ROOT = WEIGHTS_DIR / "halfcheetah_cuda_20261126"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoints(manifest: dict, cohorts: list[str]) -> None:
    checked = 0
    for entry in manifest["checkpoints"]:
        if entry["cohort"] not in cohorts:
            continue
        p = OUT_ROOT / entry["path"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
        actual = sha256(p)
        if actual != entry["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {p}: expected {entry['sha256']}, got {actual}"
            )
        checked += 1
    print(f"Verified {checked} CUDA checkpoints against {MANIFEST_PATH.name}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort",
        action="append",
        help="Specific cohort(s) to download/verify (default: all).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing unpacked checkpoints.",
    )
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text())
    all_cohorts = list(manifest["bundles"].keys())
    cohorts = args.cohort or all_cohorts
    unknown = set(cohorts) - set(all_cohorts)
    if unknown:
        print(f"Unknown cohort(s): {sorted(unknown)}", file=sys.stderr)
        return 1

    if not args.verify_only:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        for cohort in cohorts:
            bundle = manifest["bundles"][cohort]
            tar_path = WEIGHTS_DIR / bundle["filename"]
            print(f"Downloading {bundle['filename']} from release {manifest['release_tag']}...")
            subprocess.run(
                [
                    "gh",
                    "release",
                    "download",
                    manifest["release_tag"],
                    "-R",
                    manifest["repo"],
                    "-p",
                    bundle["filename"],
                    "-D",
                    str(WEIGHTS_DIR),
                    "--clobber",
                ],
                check=True,
            )
            actual_tar = sha256(tar_path)
            if actual_tar != bundle["sha256"]:
                raise ValueError(
                    f"Archive SHA-256 mismatch for {tar_path}: expected {bundle['sha256']}, got {actual_tar}"
                )
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(OUT_ROOT)
            tar_path.unlink()

    verify_checkpoints(manifest, cohorts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
