
[CmdletBinding()]
param(
    [string[]]$JudgeIds = @(
        "local_qwen3_8b",
        "gemini_3_5_flash_lite",
        "groq_gpt_oss_120b"
    ),
    [ValidateRange(1, 50)]
    [int]$BatchSize = 10
)

$ErrorActionPreference = "Stop"

# this script lives in scripts/outer_test/; the project root is two levels up
$ProjectRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSCommandPath))
$Runner = Join-Path $ProjectRoot "scripts/outer_test/fajc_heldout_verifier_runner_v1_2.py"
$OutputRoot = Join-Path $ProjectRoot "experiments\runs\fajc_rag\outer_test_verifiers_v1_2"

$KnownJudges = @(
    "local_qwen3_8b",
    "gemini_3_5_flash_lite",
    "groq_gpt_oss_120b"
)

$ResumableStatuses = @(
    "PARTIAL_RESUMABLE",
    "STOPPED_ON_ERROR_RESUMABLE"
)

foreach ($judge in $JudgeIds) {
    if ($judge -notin $KnownJudges) {
        throw "Unknown judge_id '$judge'. Allowed: $($KnownJudges -join ', ')"
    }
}

if (-not (Test-Path -LiteralPath $Runner -PathType Leaf)) {
    throw "Runner not found: $Runner"
}

$WaitSeconds = @{
    "local_qwen3_8b" = 3
    "gemini_3_5_flash_lite" = 65
    "groq_gpt_oss_120b" = 65
}

Write-Host ("=" * 84)
Write-Host "FAJC OUTER-TEST CON BATCH RUNNER v1.3"
Write-Host "Project: $ProjectRoot"
Write-Host "Judges: $($JudgeIds -join ', ')"
Write-Host "Batch size: $BatchSize"
Write-Host "One judge at a time; checkpoint-resuming; stop on provider failures"
Write-Host "No gold labels or baseline predictions should be sent to providers."
Write-Host ("=" * 84)

foreach ($judge in $JudgeIds) {

    $judgeDir = Join-Path $OutputRoot $judge
    $manifestPath = Join-Path $judgeDir "con_manifest.json"
    $logPath = Join-Path $ProjectRoot ("fajc_heldout_{0}_con_batches.log" -f $judge)

    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        Write-Host "STOP: CON manifest not found for ${judge}: $manifestPath" -ForegroundColor Red
        break
    }

    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json

    if ($manifest.judge_id -ne $judge -or $manifest.verifier -ne "con") {
        Write-Host "STOP: manifest identity mismatch for $judge." -ForegroundColor Red
        break
    }

    $success = [int]$manifest.successful_judgments
    $remaining = [int]$manifest.remaining_judgments
    $status = [string]$manifest.status

    Write-Host "`n--- $judge ---"
    Write-Host "Current checkpoint: $success / 176; remaining: $remaining; status: $status"

    if ($status -eq "OUTER_TEST_VERIFIER_COMPLETE_PENDING_INDEPENDENT_AUDIT" -and $remaining -eq 0) {
        Write-Host "$judge CON already complete; skipping inference."
        continue
    }

    if ($status -notin $ResumableStatuses) {
        Write-Host "STOP: unexpected manifest status '$status' for $judge." -ForegroundColor Red
        break
    }

    while ($true) {

        $before = [int]$manifest.successful_judgments

        Write-Host "`nStarting next batch for $judge; checkpoint $before / 176 ..."

        & python $Runner --judge-id $judge --verifier con --run --max-new-requests $BatchSize *>> $logPath
        $pythonExitCode = $LASTEXITCODE

        if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
            Write-Host "STOP: manifest disappeared. Check $logPath" -ForegroundColor Red
            break
        }

        $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json

        $after = [int]$manifest.successful_judgments
        $remaining = [int]$manifest.remaining_judgments
        $status = [string]$manifest.status
        $added = $after - $before

        $failuresThisRun = 0

        if ($null -ne $manifest.failures_this_run) {
            $failuresThisRun = [int]$manifest.failures_this_run
        }

        Write-Host "Batch result: status=$status; successful=$after/176; added=$added; remaining=$remaining; failures_this_run=$failuresThisRun; exit=$pythonExitCode"
        Write-Host "Log: $logPath"

        if ($pythonExitCode -ne 0) {
            Write-Host "STOP: Python exited with code $pythonExitCode. Check the log before resuming." -ForegroundColor Red
            break
        }

        if ($failuresThisRun -gt 0 -or $status -eq "STOPPED_ON_ERROR_RESUMABLE") {
            Write-Host "STOP: provider failure recorded. Successful checkpoints are preserved. Inspect the log before retrying." -ForegroundColor Yellow
            break
        }

        if ($status -eq "OUTER_TEST_VERIFIER_COMPLETE_PENDING_INDEPENDENT_AUDIT" -and $remaining -eq 0 -and $after -eq 176) {
            Write-Host "$judge CON inference COMPLETE (176/176). Independent audit is still required." -ForegroundColor Green
            break
        }

        if ($status -ne "PARTIAL_RESUMABLE") {
            Write-Host "STOP: unexpected status '$status'. Inspect the manifest and log." -ForegroundColor Red
            break
        }

        if ($added -le 0) {
            Write-Host "STOP: no new successful checkpoints were added. Avoiding an endless retry loop." -ForegroundColor Yellow
            break
        }

        $pause = [int]$WaitSeconds[$judge]

        if ($remaining -gt 0) {
            Write-Host "Waiting $pause seconds before the next batch ..."
            Start-Sleep -Seconds $pause
        }
    }

    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json

    if ($manifest.status -ne "OUTER_TEST_VERIFIER_COMPLETE_PENDING_INDEPENDENT_AUDIT" -or [int]$manifest.remaining_judgments -ne 0) {
        Write-Host "`nStopping before the next judge. Rerun this script after resolving the issue; successful checkpoints will be retained." -ForegroundColor Yellow
        break
    }
}

Write-Host "`nCON batch runner finished. Check each manifest and log. Do not calculate held-out metrics until the independent CON audit passes."
