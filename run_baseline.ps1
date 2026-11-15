[CmdletBinding()]
param(
    [string]$CondaEnvironment = "embodiedai",
    [string]$Seeds = "0,1,2",
    [string]$OutputRoot = "",
    [string]$Experiment = "baseline",
    [string]$BatchId = "",
    [string]$Device = "auto",
    [int]$TotalSteps = 500000,
    [int]$EvalFrequency = 50000,
    [int]$EvalEpisodes = 30,
    [double]$ActionSmoothnessLambda = 0.0,
    [double]$TorsoUprightLambda = 0.0,
    [double]$CoordinationLambda = 0.0,
    [switch]$SmokeTest,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$BaselineDir = $PSScriptRoot
$TrainScript = Join-Path $BaselineDir "train_mujoco.py"
$ReportScript = Join-Path $BaselineDir "visualization\generate_report.py"

if ([double]::IsNaN($ActionSmoothnessLambda) -or
    [double]::IsInfinity($ActionSmoothnessLambda) -or
    $ActionSmoothnessLambda -lt 0) {
    throw "ActionSmoothnessLambda must be finite and non-negative."
}
$ActionSmoothnessLambdaText = $ActionSmoothnessLambda.ToString(
    "R", [System.Globalization.CultureInfo]::InvariantCulture
)
if ([double]::IsNaN($TorsoUprightLambda) -or
    [double]::IsInfinity($TorsoUprightLambda) -or
    $TorsoUprightLambda -lt 0) {
    throw "TorsoUprightLambda must be finite and non-negative."
}
$TorsoUprightLambdaText = $TorsoUprightLambda.ToString(
    "R", [System.Globalization.CultureInfo]::InvariantCulture
)
if ([double]::IsNaN($CoordinationLambda) -or
    [double]::IsInfinity($CoordinationLambda) -or
    $CoordinationLambda -lt 0) {
    throw "CoordinationLambda must be finite and non-negative."
}
$CoordinationLambdaText = $CoordinationLambda.ToString(
    "R", [System.Globalization.CultureInfo]::InvariantCulture
)

if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $OutputRoot = Join-Path $BaselineDir "results"
}
$OutputRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputRoot)

if ([string]::IsNullOrWhiteSpace($BatchId)) {
    $prefix = if ($SmokeTest) { "smoke" } else { "official" }
    $BatchId = "$prefix-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
}

if ($BatchId -notmatch '^[A-Za-z0-9._-]+$') {
    throw "BatchId may contain only letters, numbers, dot, underscore, and hyphen."
}

$SeedValues = @()
foreach ($token in $Seeds.Split(',')) {
    $trimmed = $token.Trim()
    $parsed = 0
    if (-not [int]::TryParse($trimmed, [ref]$parsed)) {
        throw "Invalid seed '$trimmed'. Use a comma-separated list such as 0,1,2."
    }
    if ($SeedValues -notcontains $parsed) {
        $SeedValues += $parsed
    }
}
if ($SeedValues.Count -eq 0) {
    throw "At least one seed is required."
}

if ($SmokeTest) {
    $TotalSteps = 20
    $EvalFrequency = 10
    $EvalEpisodes = 1
    Write-Host "=== SMOKE TEST: outputs are not valid research results ===" -ForegroundColor Yellow
}
elseif ($TotalSteps -ne 500000 -or $EvalFrequency -ne 50000 -or $EvalEpisodes -ne 30) {
    Write-Host "WARNING: non-handbook budget; disclose this deviation and do not call it the official baseline." -ForegroundColor Yellow
}

function Format-Command {
    param([string]$Executable, [string[]]$Arguments)
    $display = @($Executable)
    foreach ($argument in $Arguments) {
        if ($argument -match '\s') {
            $display += '"' + $argument + '"'
        }
        else {
            $display += $argument
        }
    }
    return ($display -join ' ')
}

function Invoke-CheckedCommand {
    param([string]$Executable, [string[]]$Arguments)
    $commandText = Format-Command -Executable $Executable -Arguments $Arguments
    if ($DryRun) {
        Write-Output "[DRY RUN] $commandText"
        return
    }
    Write-Host "`n>>> $commandText" -ForegroundColor Cyan
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE`: $commandText"
    }
}

if (-not $DryRun) {
    if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
        throw "Windows Conda was not found. Open Anaconda PowerShell Prompt and run this script again."
    }
    Write-Host "Checking Conda environment '$CondaEnvironment'..." -ForegroundColor Cyan
    Invoke-CheckedCommand -Executable "conda" -Arguments @(
        "run", "-n", $CondaEnvironment, "python", "-c",
        "import gymnasium, mujoco, stable_baselines3, torch, pandas, matplotlib; print('Environment OK')"
    )
}

$BatchDir = Join-Path (Join-Path (Join-Path $OutputRoot $Experiment) "batches") $BatchId
$ReportDir = Join-Path $BatchDir "report"
if (-not $DryRun) {
    if (Test-Path -LiteralPath $BatchDir) {
        throw "Batch directory already exists: $BatchDir`nChoose another -BatchId to prevent overwriting."
    }
    New-Item -ItemType Directory -Path $BatchDir -Force | Out-Null
}

$RunDirs = @()
$StartedAt = (Get-Date).ToUniversalTime()
foreach ($seed in $SeedValues) {
    $RunName = "$BatchId-seed-$seed"
    $RunDir = Join-Path (Join-Path (Join-Path $OutputRoot $Experiment) "seed_$seed") $RunName
    if (-not $DryRun -and (Test-Path -LiteralPath $RunDir)) {
        throw "Run directory already exists: $RunDir`nChoose another -BatchId to prevent mixing results."
    }

    $TrainArguments = @(
        "run", "-n", $CondaEnvironment, "python", $TrainScript,
        "--env-id", "HalfCheetah-v5",
        "--algo", "sac",
        "--total-steps", "$TotalSteps",
        "--eval-freq", "$EvalFrequency",
        "--eval-episodes", "$EvalEpisodes",
        "--eval-seed", "100000",
        "--reset-noise-scale", "0.1",
        "--robust-reset-noise-scale", "0.2",
        "--seed", "$seed",
        "--output-root", $OutputRoot,
        "--experiment", $Experiment,
        "--run-name", $RunName,
        "--device", $Device
    )
    if ($ActionSmoothnessLambda -gt 0) {
        $TrainArguments += @(
            "--action-smoothness-lambda", $ActionSmoothnessLambdaText
        )
    }
    if ($TorsoUprightLambda -gt 0) {
        $TrainArguments += @(
            "--torso-upright-lambda", $TorsoUprightLambdaText
        )
    }
    if ($CoordinationLambda -gt 0) {
        $TrainArguments += @(
            "--coordination-lambda", $CoordinationLambdaText
        )
    }
    if ($SmokeTest) {
        $TrainArguments += @(
            "--metric-freq", "2",
            "--max-episode-steps", "5",
            "--video-episodes", "0",
            "--learning-starts", "1",
            "--batch-size", "2",
            "--buffer-size", "100",
            "--no-save-replay-buffer"
        )
    }
    else {
        $TrainArguments += @("--metric-freq", "1000", "--video-episodes", "1")
    }

    Write-Host "`n=== Training seed $seed ===" -ForegroundColor Green
    Invoke-CheckedCommand -Executable "conda" -Arguments $TrainArguments
    $RunDirs += $RunDir

    if (-not $DryRun) {
        $RequiredArtifacts = @(
            "completion.json",
            "config.json",
            "manifest.json",
            "models\final_model.zip",
            "evaluations\episodes.csv",
            "evaluations\steps.csv",
            "evaluations\checkpoints.csv",
            "training_metrics.csv"
        )
        if (-not $SmokeTest) {
            $RequiredArtifacts += "models\final_replay_buffer.pkl"
        }
        foreach ($relativePath in $RequiredArtifacts) {
            $artifact = Join-Path $RunDir $relativePath
            if (-not (Test-Path -LiteralPath $artifact)) {
                throw "Training returned successfully but a required artifact is missing: $artifact"
            }
        }
    }
}

$ReportArguments = @("run", "-n", $CondaEnvironment, "python", $ReportScript)
foreach ($runDir in $RunDirs) {
    $ReportArguments += @("--run-dir", $runDir)
}
$ReportArguments += @("--output-dir", $ReportDir)

Write-Host "`n=== Generating cross-seed tables and figures ===" -ForegroundColor Green
Invoke-CheckedCommand -Executable "conda" -Arguments $ReportArguments

if (-not $DryRun) {
    $RequiredReportArtifacts = @(
        "report_manifest.json",
        "tables\per_seed_summary.csv",
        "tables\cross_seed_summary.csv",
        "tables\trajectory_candidates.csv",
        "figures\learning_curve.png",
        "figures\training_losses.png",
        "figures\final_components.png"
    )
    foreach ($relativePath in $RequiredReportArtifacts) {
        $artifact = Join-Path $ReportDir $relativePath
        if (-not (Test-Path -LiteralPath $artifact)) {
            throw "Report generation returned successfully but an artifact is missing: $artifact"
        }
    }

    $Manifest = [ordered]@{
        batch_id = $BatchId
        experiment = $Experiment
        smoke_test = [bool]$SmokeTest
        conda_environment = $CondaEnvironment
        seeds = $SeedValues
        total_steps_per_seed = $TotalSteps
        eval_frequency = $EvalFrequency
        eval_episodes = $EvalEpisodes
        action_smoothness_lambda = $ActionSmoothnessLambda
        torso_upright_lambda = $TorsoUprightLambda
        coordination_lambda = $CoordinationLambda
        started_at_utc = $StartedAt.ToString("o")
        completed_at_utc = (Get-Date).ToUniversalTime().ToString("o")
        run_dirs = $RunDirs
        report_dir = $ReportDir
    }
    $Manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $BatchDir "batch_manifest.json") -Encoding UTF8

    Write-Host "`n=== Baseline pipeline complete ===" -ForegroundColor Green
    Write-Host "Batch manifest: $(Join-Path $BatchDir 'batch_manifest.json')"
    Write-Host "Report materials: $ReportDir"
}
