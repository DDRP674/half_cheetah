"""Compare both recovery intervention timings on the same previously evaluated episodes."""

import argparse
from pathlib import Path

from confirm import paired_inversions
from continuation_curve import TRAINING_SEEDS, digest, read_json, write_json
from evaluate import evaluate_checkpoint, summarize
from height_observer_study import PARENT, RATE, load_model
from recovery_assist_study import ASSISTED, RecoveryAssist, RecoveryEpisode


IMMEDIATE = "recovery_immediate"
DEFERRED = "recovery_deferred"
GROUPS = (PARENT, RATE, IMMEDIATE, DEFERRED)
PAIRS = ((RATE, IMMEDIATE), (RATE, DEFERRED), (IMMEDIATE, DEFERRED))


def evaluate(report, output, seed):
    options = report["protocol"]["episodes"]["screen"]
    existing_deferred = report["protocol"]["recovery"].get("defer_self_recovery", False)
    missing = IMMEDIATE if existing_deferred else DEFERRED
    checkpoint = load_model(report["protocol"], RATE, seed)
    session = None

    def wrap_policy(primary):
        nonlocal session
        session = RecoveryAssist(primary, 86_000 + seed, defer_self_recovery=not existing_deferred)
        return session

    def wrap_env(env):
        return RecoveryEpisode(env, session)

    evaluate_checkpoint(output, missing, seed, checkpoint, wrap_policy=wrap_policy, wrap_env=wrap_env, **options)


def link_origins(source, report, output):
    existing = DEFERRED if report["protocol"]["recovery"].get("defer_self_recovery", False) else IMMEDIATE
    for old, new in ((PARENT, PARENT), (RATE, RATE), (ASSISTED, existing)):
        for condition in report["conditions"]:
            for seed in TRAINING_SEEDS:
                origin = f"{old}-seed{seed}-{condition}"
                name = f"{new}-seed{seed}-{condition}"
                for suffix, key in (("json", "episodes_sha256"), ("npz", "traces_sha256")):
                    original = source.parent / "evaluation" / f"{origin}.{suffix}"
                    if digest(original) != report["raw_evaluation_sha256"][origin][key]:
                        raise ValueError(f"Original paired rollout differs from its archived receipt: {original}")
                    target = output / "evaluation" / f"{name}.{suffix}"
                    if not target.is_symlink():
                        target.symlink_to(original.absolute())
                    elif target.resolve() != original.resolve():
                        raise ValueError(f"Cross-evaluation link already points to another batch: {target}")


def finish(source, original, output):
    options = original["protocol"]["episodes"]["screen"]
    link_origins(source, original, output)
    report = summarize(output, groups=GROUPS, pairs=PAIRS, **options)
    report["source_screen_sha256"] = digest(source)
    report["scope"] = "cross-replay of already screened episode batches"
    report["paired_prolonged_inversions"] = {
        condition: {
            f"{candidate}_vs_{reference}": paired_inversions(
                output, reference, candidate, episode_start=options["episode_start"],
                episode_count=options["episode_count"], condition=condition,
            ) for reference, candidate in PAIRS
        } for condition in ("obs_005", "obs_010")
    }
    report["raw_evaluation_sha256"] = {
        f"{group}-seed{seed}-{condition}": {
            "episodes_sha256": digest(output / "evaluation" / f"{group}-seed{seed}-{condition}.json"),
            "traces_sha256": digest(output / "evaluation" / f"{group}-seed{seed}-{condition}.npz"),
        }
        for group in GROUPS for seed in TRAINING_SEEDS for condition in original["conditions"]
    }
    target = output / "recovery_assist_cross_summary.json"
    write_json(target, report)
    print(f"Wrote {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_screen", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, choices=TRAINING_SEEDS)
    args = parser.parse_args()
    report = read_json(args.source_screen)
    if args.seed is None:
        finish(args.source_screen, report, args.output)
    else:
        evaluate(report, args.output, args.seed)


if __name__ == "__main__":
    main()
