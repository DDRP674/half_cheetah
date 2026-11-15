import subprocess
from pathlib import Path


BASELINE_DIR = Path(__file__).resolve().parents[1]
SCRIPT = BASELINE_DIR / "run_baseline.ps1"
GRID_SCRIPT = BASELINE_DIR / "run_smoothness_grid.ps1"
UPRIGHT_SCRIPT = BASELINE_DIR / "run_upright_ablation.ps1"
COORDINATION_SCRIPT = BASELINE_DIR / "run_coordination_ablation.ps1"


def run_dry(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(SCRIPT),
            "-DryRun",
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def run_grid_dry(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(GRID_SCRIPT),
            "-DryRun",
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def run_grid(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(GRID_SCRIPT),
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def run_upright_dry(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(UPRIGHT_SCRIPT),
            "-DryRun",
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def run_coordination_dry(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(COORDINATION_SCRIPT),
            "-DryRun",
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def run_coordination(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(COORDINATION_SCRIPT),
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_official_dry_run_trains_requested_seeds_and_generates_one_report(tmp_path):
    result = run_dry(
        "-Seeds",
        "0,2",
        "-BatchId",
        "official-test",
        "-OutputRoot",
        str(tmp_path),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("train_mujoco.py") == 2
    assert "--seed 0" in result.stdout
    assert "--seed 2" in result.stdout
    assert result.stdout.count("--total-steps 500000") == 2
    assert result.stdout.count("--eval-freq 50000") == 2
    assert result.stdout.count("--eval-episodes 30") == 2
    assert result.stdout.count("--run-dir") == 2
    assert result.stdout.count("generate_report.py") == 1


def test_smoke_dry_run_uses_small_non_reportable_budget(tmp_path):
    result = run_dry(
        "-Seeds",
        "7",
        "-SmokeTest",
        "-BatchId",
        "smoke-test",
        "-OutputRoot",
        str(tmp_path),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("train_mujoco.py") == 1
    assert "--total-steps 20" in result.stdout
    assert "--eval-freq 10" in result.stdout
    assert "--eval-episodes 1" in result.stdout
    assert "--no-save-replay-buffer" in result.stdout
    assert "SMOKE TEST" in result.stdout


def test_baseline_dry_run_forwards_optional_action_smoothness_lambda(tmp_path):
    result = run_dry(
        "-Seeds",
        "0",
        "-BatchId",
        "smooth-test",
        "-OutputRoot",
        str(tmp_path),
        "-ActionSmoothnessLambda",
        "0.1",
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("--action-smoothness-lambda 0.1") == 1


def test_baseline_dry_run_forwards_optional_torso_upright_lambda(tmp_path):
    result = run_dry(
        "-Seeds",
        "0",
        "-BatchId",
        "upright-test",
        "-OutputRoot",
        str(tmp_path),
        "-TorsoUprightLambda",
        "0.5",
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("--torso-upright-lambda 0.5") == 1


def test_baseline_dry_run_forwards_optional_coordination_lambda(tmp_path):
    result = run_dry(
        "-Seeds",
        "0",
        "-BatchId",
        "coordination-test",
        "-OutputRoot",
        str(tmp_path),
        "-CoordinationLambda",
        "0.1",
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("--coordination-lambda 0.1") == 1


def test_smoothness_grid_dry_run_covers_three_lambdas_by_three_seeds(tmp_path):
    result = run_grid_dry(
        "-BatchId",
        "grid-test",
        "-OutputRoot",
        str(tmp_path),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("train_mujoco.py") == 9
    assert result.stdout.count("generate_report.py") == 3
    for seed in (0, 1, 2):
        assert result.stdout.count(f"--seed {seed}") == 3
    for value in ("0.03", "0.1", "0.3"):
        assert result.stdout.count(f"--action-smoothness-lambda {value}") == 3
    for experiment in (
        "action_smoothness_lambda_0p03",
        "action_smoothness_lambda_0p1",
        "action_smoothness_lambda_0p3",
    ):
        assert result.stdout.count(f"--experiment {experiment}") == 3


def test_smoothness_grid_preflights_every_planned_output_before_training(tmp_path):
    collision = (
        tmp_path
        / "action_smoothness_lambda_0p3"
        / "batches"
        / "collision-test"
    )
    collision.mkdir(parents=True)

    result = run_grid(
        "-BatchId",
        "collision-test",
        "-OutputRoot",
        str(tmp_path),
    )

    assert result.returncode != 0
    assert "Planned output already exists" in result.stderr
    assert "train_mujoco.py" not in result.stdout
    assert not (tmp_path / "action_smoothness_lambda_0p03").exists()


def test_upright_ablation_dry_run_covers_two_smoothness_configs(tmp_path):
    result = run_upright_dry(
        "-BatchId",
        "upright-grid-test",
        "-OutputRoot",
        str(tmp_path),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("train_mujoco.py") == 6
    assert result.stdout.count("generate_report.py") == 2
    assert result.stdout.count("--torso-upright-lambda 0.5") == 6
    assert result.stdout.count("--action-smoothness-lambda 0.3") == 3
    for seed in (0, 1, 2):
        assert result.stdout.count(f"--seed {seed}") == 2
    assert result.stdout.count("--experiment torso_upright_0p5_smooth_0 ") == 3
    assert result.stdout.count("--experiment torso_upright_0p5_smooth_0p3") == 3


def test_coordination_ablation_dry_run_covers_two_smoothness_configs(tmp_path):
    result = run_coordination_dry(
        "-BatchId",
        "coordination-grid-test",
        "-OutputRoot",
        str(tmp_path),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("train_mujoco.py") == 6
    assert result.stdout.count("generate_report.py") == 2
    assert result.stdout.count("--coordination-lambda 0.1") == 6
    assert result.stdout.count("--action-smoothness-lambda 0.3") == 3
    assert "--torso-upright-lambda" not in result.stdout
    for seed in (0, 1, 2):
        assert result.stdout.count(f"--seed {seed}") == 2
    assert result.stdout.count("--experiment coordination_lambda_0p1_smooth_0 ") == 3
    assert result.stdout.count("--experiment coordination_lambda_0p1_smooth_0p3") == 3


def test_coordination_ablation_preflights_every_output_before_training(tmp_path):
    collision = (
        tmp_path
        / "coordination_lambda_0p1_smooth_0p3"
        / "batches"
        / "collision-test"
    )
    collision.mkdir(parents=True)

    result = run_coordination(
        "-BatchId",
        "collision-test",
        "-OutputRoot",
        str(tmp_path),
    )

    assert result.returncode != 0
    assert "Planned output already exists" in result.stderr
    assert "train_mujoco.py" not in result.stdout
    assert not (tmp_path / "coordination_lambda_0p1_smooth_0").exists()
