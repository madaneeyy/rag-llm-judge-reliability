
Set-Location $PSScriptRoot

$R = "experiments\runs\research_validation_v1_0\gap5_ragtruth_protocol\gate5D_ragtruth_execution_v1_0\judge_run_v1_0"
$Log = Join-Path $R "audit_log.jsonl"
$RunnerPID = 22404
$RefreshSeconds = 5

while ($true) {
    if (-not (Test-Path $Log)) {
        Write-Host "Audit log not found: $Log" -ForegroundColor Red
        Start-Sleep -Seconds $RefreshSeconds
        continue
    }

    # Read the audit log without modifying it.
    $events = @(
        Get-Content -LiteralPath $Log -ErrorAction SilentlyContinue |
        ForEach-Object {
            try {
                $_ | ConvertFrom-Json -ErrorAction Stop
            }
            catch {
                # Ignore an incomplete JSON line being written.
            }
        }
    )

    $started = @($events | Where-Object { $_.type -eq "attempt_started" })
    $outcomes = @($events | Where-Object { $_.type -eq "attempt_outcome" })

    $qStarted = @($started | Where-Object { $_.judge -eq "local_qwen3_8b" }).Count
    $gStarted = @($started | Where-Object { $_.judge -eq "groq_gpt_oss_120b" }).Count

    $qOutcomes = @($outcomes | Where-Object { $_.judge -eq "local_qwen3_8b" })
    $gOutcomes = @($outcomes | Where-Object { $_.judge -eq "groq_gpt_oss_120b" })

    $qValid = @($qOutcomes | Where-Object { $_.classification -eq "valid" }).Count
    $gValid = @($gOutcomes | Where-Object { $_.classification -eq "valid" }).Count
    $g429 = @($gOutcomes | Where-Object { $_.classification -eq "429" }).Count

    $qOther = $qOutcomes.Count - $qValid
    $gOther = $gOutcomes.Count - $gValid - $g429

    $qPending = [Math]::Max(0, $qStarted - $qOutcomes.Count)
    $gPending = [Math]::Max(0, $gStarted - $gOutcomes.Count)

    $retryWaits = @($events | Where-Object { $_.type -eq "retry_wait" }).Count
    $waitCompleted = @($events | Where-Object { $_.type -eq "wait_completed" }).Count

    $logInfo = Get-Item -LiteralPath $Log
    $ageSeconds = [Math]::Round(((Get-Date) - $logInfo.LastWriteTime).TotalSeconds, 1)
    $groq429Rate = if ($gOutcomes.Count -gt 0) {
        [Math]::Round(100 * $g429 / $gOutcomes.Count, 1)
    } else { 0 }

    $runner = Get-Process -Id $RunnerPID -ErrorAction SilentlyContinue

    Clear-Host

    Write-Host "========================================================" -ForegroundColor Cyan
    Write-Host "          RAGTRUTH LIVE JUDGE MONITOR" -ForegroundColor Cyan
    Write-Host "========================================================" -ForegroundColor Cyan
    Write-Host "Time:             $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    Write-Host "Refresh interval: $RefreshSeconds seconds"
    Write-Host "Audit log age:    $ageSeconds seconds"
    Write-Host "Audit log size:   $([Math]::Round($logInfo.Length / 1MB, 2)) MB"

    Write-Host "`n--- QWEN: local_qwen3_8b ---" -ForegroundColor Green
    Write-Host "Attempts started: $qStarted"
    Write-Host "Valid outcomes:   $qValid" -ForegroundColor Green
    Write-Host "Other outcomes:   $qOther"
    Write-Host "Unresolved starts: $qPending"

    Write-Host "`n--- GROQ: groq_gpt_oss_120b ---" -ForegroundColor Yellow
    Write-Host "Attempts started: $gStarted"
    Write-Host "Valid outcomes:   $gValid" -ForegroundColor Green
    Write-Host "HTTP 429:         $g429" -ForegroundColor Yellow
    Write-Host "Other outcomes:   $gOther"
    Write-Host "Unresolved starts: $gPending"
    Write-Host "429 share:        $groq429Rate% of Groq attempt outcomes"

    Write-Host "`n--- RETRY ACTIVITY ---" -ForegroundColor Magenta
    Write-Host "Retry waits:      $retryWaits"
    Write-Host "Waits completed:  $waitCompleted"

    Write-Host "`n--- RUNNER PROCESS ---" -ForegroundColor Cyan
    if ($runner) {
        Write-Host "Status: RUNNING" -ForegroundColor Green
        Write-Host "PID:    $RunnerPID"
        Write-Host "CPU:    $([Math]::Round($runner.CPU, 1)) seconds"
        Write-Host "RAM:    $([Math]::Round($runner.WorkingSet64 / 1MB, 1)) MB"
    } else {
        Write-Host "Status: PROCESS NOT FOUND" -ForegroundColor Red
    }

    Write-Host "`n--- LATEST AUDIT EVENTS ---" -ForegroundColor Cyan
    $events | Select-Object -Last 8 | ForEach-Object {
        Write-Host ("{0,-18} {1,-19} {2,-10} {3}" -f `
            $_.type, $_.judge, $_.classification, $_.timestamp_utc)
    }

    Write-Host "`nPress CTRL+C to stop monitoring. This does NOT stop the runner." -ForegroundColor DarkGray

    Start-Sleep -Seconds $RefreshSeconds
}
