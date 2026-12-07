[CmdletBinding()]
param(
    [string]$CondaEnvironment = "embodiedai",
    [string]$Seeds = "0,1,2",
    [string]$Lambdas = "0.03,0.1,0.3",
    [string]$OutputRoot = "",
    [string]$BatchId = "",
    [string]$Device = "auto",
    [int]$TotalSteps = 500000,
    [int]$EvalFrequency = 50000,
    [int]$EvalEpisodes = 30,
    [switch]$SmokeTest,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$BaselineDir = $PSScriptRoot
$BaselineRunner = Join-Path $BaselineDir "run_baseline.ps1"
$InvariantCulture = [System.Globalization.CultureInfo]::InvariantCulture

if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $OutputRoot = Join-Path $BaselineDir "results"
}
$OutputRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputRoot)

if ([string]::IsNullOrWhiteSpace($BatchId)) {
    $prefix = if ($SmokeTest) { "smoothness-smoke" } else { "smoothness-grid" }
    $BatchId = "$prefix-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
}
if ($BatchId -notmatch '^[A-Za-z0-9._-]+$') {
    throw "BatchId may contain only letters, numbers, dot, underscore, and hyphen."
}

$LambdaValues = @()
foreach ($token in $Lambdas.Split(',')) {
    $trimmed = $token.Trim()
    $parsed = 0.0
    $valid = [double]::TryParse(
        $trimmed,
        [System.Globalization.NumberStyles]::Float,
        $InvariantCulture,
        [ref]$parsed
    )
    if (-not $valid -or [double]::IsNaN($parsed) -or
        [double]::IsInfinity($parsed) -or $parsed -le 0) {
        throw "Invalid lambda '$trimmed'. Use positive finite values such as 0.03,0.1,0.3."
    }
    if ($LambdaValues -notcontains $parsed) {
        $LambdaValues += $parsed
    }
}
if ($LambdaValues.Count -eq 0) {
    throw "At least one action-smoothness lambda is required."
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
$NormalizedSeedsText = $SeedValues -join ","

$GridBatchDir = Join-Path (Join-Path (Join-Path $OutputRoot "action_smoothness_grid") "batches") $BatchId
$StartedAt = (Get-Date).ToUniversalTime()
$GridRuns = @()
foreach ($lambda in $LambdaValues) {
    $lambdaText = $lambda.ToString("R", $InvariantCulture)
    $lambdaSlug = $lambdaText.Replace("-", "m").Replace(".", "p")
    $experiment = "action_smoothness_lambda_$lambdaSlug"
    $GridRuns += [ordered]@{
        lambda = $lambda
        lambda_text = $lambdaText
        experiment = $experiment
        batch_dir = Join-Path (Join-Path (Join-Path $OutputRoot $experiment) "batches") $BatchId
        status = "planned"
        started_at_utc = $null
        completed_at_utc = $null
        error = $null
    }
}

if (-not $DryRun) {
    $PlannedPaths = @($GridBatchDir)
    foreach ($run in $GridRuns) {
        $PlannedPaths += $run.batch_dir
        foreach ($seed in $SeedValues) {
            $PlannedPaths += Join-Path (
                Join-Path (Join-Path $OutputRoot $run.experiment) "seed_$seed"
            ) "$BatchId-seed-$seed"
        }
    }
    foreach ($plannedPath in $PlannedPaths) {
        if (Test-Path -LiteralPath $plannedPath) {
            throw "Planned output already exists: $plannedPath`nChoose another -BatchId to prevent mixing results."
        }
    }

    $GridBatchParent = Split-Path -Parent $GridBatchDir
    New-Item -ItemType Directory -Path $GridBatchParent -Force | Out-Null
    New-Item -ItemType Directory -Path $GridBatchDir | Out-Null
    $ManifestPath = Join-Path $GridBatchDir "grid_manifest.json"
    $Manifest = [ordered]@{
        batch_id = $BatchId
        status = "running"
        smoke_test = [bool]$SmokeTest
        conda_environment = $CondaEnvironment
        seeds = $SeedValues
        lambdas = $LambdaValues
        total_steps_per_seed = if ($SmokeTest) { 20 } else { $TotalSteps }
        eval_frequency = if ($SmokeTest) { 10 } else { $EvalFrequency }
        eval_episodes = if ($SmokeTest) { 1 } else { $EvalEpisodes }
        started_at_utc = $StartedAt.ToString("o")
        completed_at_utc = $null
        error = $null
        runs = $GridRuns
    }

    function Write-GridManifest {
        $temporaryPath = Join-Path $GridBatchDir (".grid_manifest.{0}.tmp" -f [guid]::NewGuid())
        $Manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $temporaryPath -Encoding UTF8
        Move-Item -LiteralPath $temporaryPath -Destination $ManifestPath -Force
    }

    Write-GridManifest
}

foreach ($run in $GridRuns) {
    Write-Host "`n=== Smoothness grid: lambda=$($run.lambda_text) ===" -ForegroundColor Magenta
    if (-not $DryRun) {
        $run.status = "running"
        $run.started_at_utc = (Get-Date).ToUniversalTime().ToString("o")
        Write-GridManifest
    }
    $RunnerParameters = @{
        CondaEnvironment = $CondaEnvironment
        Seeds = $NormalizedSeedsText
        OutputRoot = $OutputRoot
        Experiment = $run.experiment
        BatchId = $BatchId
        Device = $Device
        TotalSteps = $TotalSteps
        EvalFrequency = $EvalFrequency
        EvalEpisodes = $EvalEpisodes
        ActionSmoothnessLambda = $run.lambda
    }
    if ($SmokeTest) {
        $RunnerParameters["SmokeTest"] = $true
    }
    if ($DryRun) {
        $RunnerParameters["DryRun"] = $true
    }
    try {
        & $BaselineRunner @RunnerParameters
        if (-not $DryRun) {
            $run.status = "completed"
            $run.completed_at_utc = (Get-Date).ToUniversalTime().ToString("o")
            Write-GridManifest
        }
    }
    catch {
        if (-not $DryRun) {
            $run.status = "failed"
            $run.completed_at_utc = (Get-Date).ToUniversalTime().ToString("o")
            $run.error = $_.Exception.Message
            $Manifest.status = "failed"
            $Manifest.completed_at_utc = (Get-Date).ToUniversalTime().ToString("o")
            $Manifest.error = $_.Exception.Message
            Write-GridManifest
        }
        throw
    }
}

if (-not $DryRun) {
    $Manifest.status = "completed"
    $Manifest.completed_at_utc = (Get-Date).ToUniversalTime().ToString("o")
    Write-GridManifest
    Write-Host "`n=== Action-smoothness grid complete ===" -ForegroundColor Green
    Write-Host "Grid manifest: $ManifestPath"
}
