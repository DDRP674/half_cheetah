"""Validate the archived HalfCheetah episodes and print seed-level results as JSON."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import degrees, isclose, isfinite
from pathlib import Path
from statistics import mean, stdev


EPISODE_METRICS = (
    "return", "forward_reward", "control_cost", "mean_x_velocity", "mean_action_change_l2",
    "mean_abs_torso_pitch", "upside_down_fraction", "mean_coordination_score",
)
POSTURE_METRICS = ("pitch_abs_p90_deg", "pitch_abs_change_deg_s", "upright_forward_fraction")


def expected_episodes(manifest):
    for cohort, plan in manifest["cohorts"].items():
        for arm, seeds in plan["arms"].items():
            for seed in seeds:
                for condition in manifest["conditions"]:
                    start = plan["episode_start"]
                    yield (cohort, arm, seed, condition), range(start, start + plan["episodes_per_setting"])


def load_episodes(path, manifest):
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != manifest["episodes_sha256"]:
        raise ValueError("The episode archive checksum differs from the manifest.")
    plan = dict(expected_episodes(manifest))
    grouped = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            episode = json.loads(line)
            key = tuple(episode[name] for name in ("cohort", "arm", "training_seed", "condition"))
            episode_seed = episode["episode_seed"]
            if key not in plan or episode_seed not in plan[key] or episode_seed in grouped[key]:
                raise ValueError(f"Unexpected or duplicate episode {key}, {episode_seed}")
            metrics = EPISODE_METRICS
            if key[0] == "cuda_seeds_5_12":
                metrics += POSTURE_METRICS
            if episode["episode_length"] != 1000 or any(not isfinite(episode[m]) for m in metrics):
                raise ValueError(f"Incomplete episode or metric {key}, {episode_seed}")
            if not isclose(episode["return"], episode["forward_reward"] - episode["control_cost"],
                           rel_tol=0, abs_tol=1e-7):
                raise ValueError(f"Reward decomposition differs {key}, {episode_seed}")
            grouped[key][episode_seed] = episode
    for key, ids in plan.items():
        if grouped[key].keys() != set(ids):
            raise ValueError(f"Incomplete episode set {key}")
    return grouped


def seed_result(episodes, metrics):
    result = {metric: mean(row[metric] for row in episodes) for metric in metrics}
    result["mean_abs_pitch_deg"] = degrees(result.pop("mean_abs_torso_pitch"))
    result["prolonged_inversions"] = sum(row["upside_down_fraction"] > 0.1 for row in episodes)
    result["episodes"] = len(episodes)
    return result


def combine(methods, arms, conditions):
    combined = {}
    for arm, seeds in arms.items():
        combined[arm] = {}
        for condition in conditions:
            values = [methods[arm][str(seed)][condition] for seed in seeds]
            aggregate = {
                "training_seeds": list(seeds),
                "episodes": sum(row["episodes"] for row in values),
                "prolonged_inversions": sum(row["prolonged_inversions"] for row in values),
                "return_sample_sd": stdev(row["return"] for row in values),
            }
            for key in values[0]:
                if key not in aggregate:
                    aggregate[key] = mean(row[key] for row in values)
            combined[arm][condition] = aggregate
    return combined


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text())
    episodes = load_episodes(root / "episodes.jsonl.gz", manifest)
    per_seed = {}
    cohorts = {}
    for cohort, plan in manifest["cohorts"].items():
        metrics = EPISODE_METRICS + (POSTURE_METRICS if cohort == "cuda_seeds_5_12" else ())
        data = {
            arm: {
                str(seed): {
                    condition: seed_result(
                        list(episodes[cohort, arm, seed, condition].values()), metrics
                    )
                    for condition in manifest["conditions"]
                }
                for seed in seeds
            }
            for arm, seeds in plan["arms"].items()
        }
        per_seed[cohort] = data
        cohorts[cohort] = combine(data, plan["arms"], manifest["conditions"])
    cuda = per_seed["cuda_seeds_5_12"]
    matched = {arm: manifest["matched_original_sac_seeds"] for arm in cuda}
    print(json.dumps({
        "evaluation_sets": len(episodes),
        "total_episodes": sum(len(rows) for rows in episodes.values()),
        "per_seed": per_seed,
        "cohorts": cohorts,
        "matched_original_sac_5_7": combine(cuda, matched, manifest["conditions"]),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
