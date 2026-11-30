"""Unified CUDA dispatcher for supplementary HalfCheetah-v5 experiments on TAI.

Queues (in priority order, using only idle GPUs with zero active compute apps):
  1. original_sac (smooth=0, upright=0), seeds 8-12 -> original_sac_paired_20261126/
  2. upright_only (smooth=0, upright=0.5), seeds 5-12 -> upright_only_20261129/

Also evaluates existing CUDA checkpoints for smooth_0p03 and smooth_0p1 (seeds 0-2)
on the 4 standard course conditions (clean, reset_02, obs_005, obs_010; 30 episodes
starting at 500000) into smooth_sweep_eval_20261129/.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from dispatch import atomic_write, gpu_rows, log, read_json

STEPS = 500_000
CORE_EPISODE_START = 656_000
CORE_EPISODE_COUNT = 60
COURSE_EPISODE_START = 500_000
COURSE_EPISODE_COUNT = 30
CONDITIONS = {
    "clean": (0.1, 0.0),
    "reset_02": (0.2, 0.0),
    "obs_005": (0.1, 0.05),
    "obs_010": (0.1, 0.10),
}
COMMON_FIELDS = (
    "env_id", "algo", "policy", "device", "total_steps",
    "reset_noise_scale", "robust_reset_noise_scale", "observation_normalization",
    "eval_freq", "eval_episodes", "eval_seed", "sac",
)

JOBS = [
    ("original_sac", seed, 0.0, "original_sac_paired_20261126", f"paired-seed-{seed}")
    for seed in (8, 9, 10, 11, 12)
] + [
    ("upright_only", seed, 0.5, "upright_only_20261129", f"upright-only-seed-{seed}")
    for seed in (5, 6, 7, 8, 9, 10, 11, 12)
]


MIN_FREE_MIB = 6000
MAX_PER_GPU = 5


def gpu_free_table():
    rows = gpu_rows("--query-gpu=index,uuid,memory.free")
    result = []
    for index, uuid, mem_str in rows:
        free_mib = int(mem_str.split()[0])
        result.append((index, uuid, free_mib))
    return result


class SupplementQueue:
    def __init__(self, root: Path):
        self.root = root
        self.state_dir = root / "supplement_20261129"
        self.reference = read_json(
            root / "core_20261125/results/upright/seed_5/factorial-seed-5/config.json"
        )
        source = root / "source"
        self.base = root.parent / "half_cheetah_main_rerun_20261117"
        self.env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(map(str, (self.base, source / "stability", source / "core"))),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            TMPDIR=str(root / "tmp"),
            PYTHONUNBUFFERED="1",
            PYTHONDONTWRITEBYTECODE="1",
        )

    def output_dir(self, out_name: str) -> Path:
        return self.root / out_name

    def run_path(self, arm: str, seed: int, out_name: str, run_name: str) -> Path:
        return self.output_dir(out_name) / "results" / arm / f"seed_{seed}" / run_name

    def marker(self, out_name: str, seed: int, suffix: str) -> Path:
        return self.output_dir(out_name) / "logs" / f"seed-{seed}.{suffix}"

    def training_args(self, arm: str, seed: int, upright_lambda: float, out_name: str, run_name: str):
        return [
            "--env-id", "HalfCheetah-v5", "--algo", "sac", "--device", "cuda",
            "--total-steps", str(STEPS), "--seed", str(seed),
            "--eval-freq", "50000", "--eval-episodes", "30", "--eval-seed", "100000",
            "--reset-noise-scale", "0.1", "--robust-reset-noise-scale", "0.2",
            "--action-smoothness-lambda", "0",
            "--torso-upright-lambda", str(upright_lambda),
            "--coordination-lambda", "0", "--observation-noise-std", "0",
            "--video-episodes", "0", "--no-save-replay-buffer",
            "--output-root", str(self.output_dir(out_name) / "results"),
            "--experiment", arm, "--run-name", run_name,
        ]

    def verify_config(self, arm: str, seed: int, upright_lambda: float, config: dict):
        different = [f for f in COMMON_FIELDS if config[f] != self.reference[f]]
        bad_shape = []
        if config["action_smoothness_lambda"] != 0:
            bad_shape.append("action_smoothness_lambda")
        if abs(float(config["torso_upright_lambda"]) - upright_lambda) > 1e-9:
            bad_shape.append("torso_upright_lambda")
        if config["coordination_lambda"] != 0:
            bad_shape.append("coordination_lambda")
        if config["observation_noise_std"] != 0:
            bad_shape.append("observation_noise_std")
        if config["seed"] != seed or different or bad_shape:
            raise RuntimeError(f"Invalid config for {arm} seed {seed}: {different + bad_shape}")

    def verify_model(self, job):
        arm, seed, upright_lambda, out_name, run_name = job
        run = self.run_path(arm, seed, out_name, run_name)
        self.verify_config(arm, seed, upright_lambda, read_json(run / "config.json"))
        model = run / "models" / "final_model.zip"
        finished = read_json(run / "completion.json")
        if not finished["completed"] or finished["total_steps"] != STEPS:
            raise RuntimeError(f"Incomplete training for {arm} seed {seed}")
        if Path(finished["final_model"]) != model or not model.is_file():
            raise RuntimeError(f"Missing checkpoint for {arm} seed {seed}: {model}")
        with model.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        marker = self.marker(out_name, seed, "training_complete")
        if marker.is_file() and marker.read_text().strip() != digest:
            raise RuntimeError(f"Checkpoint hash changed for {arm} seed {seed}")
        return model, digest

    def status(self, job, message: str):
        arm, seed, _, out_name, _ = job
        self.marker(out_name, seed, "status").parent.mkdir(parents=True, exist_ok=True)
        atomic_write(self.marker(out_name, seed, "status"), message + "\n")
        log(f"{arm} seed {seed}: {message}")

    def logged_run(self, command, logfile: Path, gpu: str):
        env = dict(self.env, CUDA_VISIBLE_DEVICES=gpu)
        logfile.parent.mkdir(parents=True, exist_ok=True)
        with logfile.open("a") as handle:
            subprocess.run(
                [sys.executable, *command], cwd=self.root, env=env, check=True,
                stdout=handle, stderr=subprocess.STDOUT, pass_fds=(self.lock_fd,),
            )

    def train(self, job, index: str, uuid: str):
        arm, seed, upright_lambda, out_name, run_name = job
        if self.run_path(arm, seed, out_name, run_name).exists():
            raise RuntimeError(f"Existing unfinished run for {arm} seed {seed}")
        self.status(job, f"training on GPU {index} (CUDA)")
        self.logged_run(
            ["-m", "baseline.train_mujoco", *self.training_args(arm, seed, upright_lambda, out_name, run_name)],
            self.marker(out_name, seed, "train.log"), uuid,
        )
        _, digest = self.verify_model(job)
        atomic_write(self.marker(out_name, seed, "training_complete"), digest + "\n")

    def evaluate_checkpoint(self, arm: str, seed: int):
        from evaluate import evaluate_checkpoint

        matches = [j for j in JOBS if j[0] == arm and j[1] == seed]
        if len(matches) != 1:
            raise ValueError(f"Unknown job: {arm} seed {seed}")
        job = matches[0]
        _, _, _, out_name, _ = job
        model, digest = self.verify_model(job)
        evaluate_checkpoint(
            self.output_dir(out_name) / "evaluations", arm, seed, (model, digest, STEPS),
            episode_start=CORE_EPISODE_START, episode_count=CORE_EPISODE_COUNT, conditions=CONDITIONS,
        )

    def evaluate_smooth_sweep(self):
        from evaluate import evaluate_checkpoint

        out = self.root / "smooth_sweep_eval_20261129"
        out.mkdir(parents=True, exist_ok=True)
        for arm in ("smooth_0p03", "smooth_0p1"):
            for seed in (0, 1, 2):
                done_flag = out / f"{arm}-seed{seed}.complete"
                if done_flag.is_file():
                    continue
                hits = sorted((self.base / "results" / arm / f"seed_{seed}").rglob("final_model.zip"))
                if len(hits) != 1:
                    raise RuntimeError(f"Expected 1 model for {arm} seed {seed}, got {hits}")
                model = hits[0]
                with model.open("rb") as h:
                    digest = hashlib.file_digest(h, "sha256").hexdigest()
                log(f"Evaluating existing CUDA checkpoint {arm} seed {seed} (30 ep x 4 conds)")
                evaluate_checkpoint(
                    out / "evaluations", arm, seed, (model, digest, STEPS),
                    episode_start=COURSE_EPISODE_START, episode_count=COURSE_EPISODE_COUNT,
                    conditions=CONDITIONS,
                )
                done_flag.touch()
        log("Completed smooth_0p03 & smooth_0p1 (seeds 0-2) 4-condition evaluation.")

    def evaluate(self, job):
        arm, seed, _, out_name, _ = job
        self.status(job, "evaluating checkpoint (60 ep x 4 conds)")
        self.logged_run(
            [str(Path(__file__).resolve()), str(self.root), "--evaluate", arm, str(seed)],
            self.marker(out_name, seed, "eval.log"), "",
        )
        self.marker(out_name, seed, "complete").touch()
        self.marker(out_name, seed, "failed").unlink(missing_ok=True)
        self.status(job, "complete")

    def failure(self, job, error):
        _, seed, _, out_name, _ = job
        atomic_write(self.marker(out_name, seed, "failed"), str(error) + "\n")
        self.status(job, f"failed: {error}")

    def check(self):
        from baseline import train_mujoco
        from evaluate import evaluate_checkpoint

        for arm, seed, upright_lambda, out_name, run_name in JOBS:
            args = train_mujoco.build_parser().parse_args(
                self.training_args(arm, seed, upright_lambda, out_name, run_name)
            )
            train_mujoco.validate_args(args)
            self.verify_config(arm, seed, upright_lambda, train_mujoco.resolved_config(args))
        assert callable(evaluate_checkpoint)
        print(f"Verified all {len(JOBS)} CUDA supplement training configs (original_sac 8-12 + upright_only 5-12).")

    def run(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / "dispatch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.lock_fd = lock.fileno()
            atomic_write(self.state_dir / "dispatcher.pid", f"{os.getpid()}\n")
            atomic_write(self.state_dir / "status.txt", "RUNNING\n")

            pending = deque()
            training = {}  # (uuid, slot_id) -> (job, future)
            evaluations = {}
            next_slot = 0

            with ThreadPoolExecutor(max_workers=14) as pool:
                # Run CPU evaluation for existing CUDA smooth_0p03 & smooth_0p1 immediately
                sweep_fut = pool.submit(
                    self.logged_run,
                    [str(Path(__file__).resolve()), str(self.root), "--eval-smooth-sweep"],
                    self.state_dir / "smooth_sweep_eval.log",
                    "",
                )

                for job in JOBS:
                    arm, seed, _, out_name, run_name = job
                    if self.marker(out_name, seed, "complete").is_file():
                        continue
                    if (self.run_path(arm, seed, out_name, run_name) / "completion.json").is_file():
                        try:
                            _, digest = self.verify_model(job)
                            atomic_write(self.marker(out_name, seed, "training_complete"), digest + "\n")
                            evaluations[(arm, seed)] = pool.submit(self.evaluate, job)
                        except Exception as error:
                            self.failure(job, error)
                    else:
                        pending.append(job)
                        self.status(job, "queued for shared CUDA GPU (>=6 GiB free VRAM)")

                while pending or training:
                    for key, (job, worker) in list(training.items()):
                        if worker.done():
                            training.pop(key)
                            try:
                                worker.result()
                                evaluations[(job[0], job[1])] = pool.submit(self.evaluate, job)
                            except Exception as error:
                                self.failure(job, error)
                    if pending:
                        # Round-robin across GPUs with >= MIN_FREE_MIB free VRAM so load spreads evenly
                        eligible = [
                            (index, uuid, free_mib)
                            for index, uuid, free_mib in sorted(gpu_free_table(), key=lambda x: -x[2])
                            if free_mib >= MIN_FREE_MIB
                        ]
                        launched_any = True
                        while pending and eligible and launched_any:
                            launched_any = False
                            for index, uuid, _ in eligible:
                                if not pending:
                                    break
                                active_on_gpu = sum(1 for (u, _) in training if u == uuid)
                                if active_on_gpu < MAX_PER_GPU:
                                    job = pending.popleft()
                                    next_slot += 1
                                    training[(uuid, next_slot)] = (job, pool.submit(self.train, job, index, uuid))
                                    launched_any = True
                                    time.sleep(1.0)
                    if pending or training:
                        time.sleep(5)

                try:
                    sweep_fut.result()
                except Exception as error:
                    log(f"smooth_sweep_eval failed: {error}")

                for (arm, seed), worker in evaluations.items():
                    try:
                        worker.result()
                    except Exception as error:
                        log(f"{arm} seed {seed} eval failed: {error}")

            complete = sum(self.marker(j[3], j[1], "complete").is_file() for j in JOBS)
            state = "COMPLETE" if complete == len(JOBS) else f"INCOMPLETE {complete}/{len(JOBS)}"
            atomic_write(self.state_dir / "status.txt", state + "\n")
            log(state)
            return 0 if complete == len(JOBS) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--eval-smooth-sweep", action="store_true")
    parser.add_argument("--evaluate", nargs=2, metavar=("ARM", "SEED"))
    args = parser.parse_args()
    queue = SupplementQueue(args.root.resolve())
    if args.evaluate is not None:
        queue.evaluate_checkpoint(args.evaluate[0], int(args.evaluate[1]))
    elif args.eval_smooth_sweep:
        queue.evaluate_smooth_sweep()
    elif args.check:
        queue.check()
    else:
        sys.exit(queue.run())
