# run_everything.ps1
# Master runner: train + LLOCV for all methods × variables × time resolutions,
# then call select_and_produce_best.py to produce maps only for the best method
# per variable.
#
# LLOCV always uses the full test split for the resolution
# (monthly = 12 months, weekly = 52 weeks, daily = 365 days, ...).
# Month filters are applied only in select_and_produce_best.py for map production:
#   monthly / weekly : full 2025
#   daily            : April + May 2025
#   six_hourly       : April 2025
#
# Stops on first non-zero exit.

$ErrorActionPreference = "Stop"

$datenRoot = Split-Path $PSScriptRoot -Parent
$logDir = Join-Path $datenRoot "Plots\logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$scriptBase = [System.IO.Path]::GetFileNameWithoutExtension($MyInvocation.MyCommand.Name)
$logFile = Join-Path $logDir "${scriptBase}_${timestamp}.txt"
Start-Transcript -Path $logFile -Force | Out-Null
Write-Host "Full log will be saved to: $logFile" -ForegroundColor Yellow

try {
    $env:WEEKLY_HOLDOUT_STAMP = Join-Path $PSScriptRoot "Output\_run_stamp\holdout_stamp.json"
    python (Join-Path $PSScriptRoot "shared\splits\stamp_holdout.py")
    if ($LASTEXITCODE -ne 0) { throw "holdout stamp failed" }

    $parents  = @("precip_sum","temp_mean","wind_mean","rh_mean","snow_mean","swe")
    $children = @("temp_min","temp_max","snow_max","snow_min")
    $vars     = $parents + $children

    $resolutions = @("monthly","weekly","daily","six_hourly")

    function Run-Step($label, $cmd) {
        Write-Host "`n========== $label ==========" -ForegroundColor Cyan
        Write-Host $cmd
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        Invoke-Expression $cmd
        if ($LASTEXITCODE -ne 0) { throw "FAILED: $label (exit $LASTEXITCODE)" }
        $sw.Stop()
        Write-Host "OK ($([math]::Round($sw.Elapsed.TotalMinutes,1)) min)" -ForegroundColor Green
    }

    foreach ($res in $resolutions) {
        Write-Host "`n################ $res ################" -ForegroundColor Magenta

        # LLOCV always uses the full test split for the resolution
        # (monthly=12, weekly=52, daily=365, ...).
        # Month filters are applied only later in select_and_produce_best.py.

        # ---------- Train (pooled + Kriging) ----------
        Run-Step "RFSI train $res"   "python RFSI/train_rfsi.py --time-resolution $res --variables $($vars -join ' ')"
        foreach ($v in $vars) {
            Run-Step "CNN train $v $res" "python CNN/train_cnn.py --time-resolution $res --variable $v"
        }
        Run-Step "RGI train $res"    "python RGI/train_rgi.py --time-resolution $res --variables $($vars -join ' ')"
        foreach ($v in $vars) {
            Run-Step "SMACNP train $v $res" "python SMACNP/train_smacnp.py --time-resolution $res --variables $v"
        }
        Run-Step "Kriging train $res" "python Kriging/train_kriging.py --time-resolution $res --variables $($vars -join ' ')"

        # ---------- LLOCV (all methods) ----------
        Run-Step "IDW llocv $res"    "python IDW/llocv_idw.py --time-resolution $res --variables $($vars -join ' ')"
        Run-Step "Kriging llocv $res" "python Kriging/llocv_kriging.py --time-resolution $res --variables $($vars -join ' ')"
        foreach ($v in $vars) {
            Run-Step "FREI llocv $v $res" "python FREI/llocv_frei.py --time-resolution $res --score test --variable $v"
            Run-Step "GAM llocv $v $res"  "python GAM/llocv_gam.py --time-resolution $res --score test --variable $v"
        }
        Run-Step "RFSI llocv $res"   "python RFSI/llocv_pooled.py --time-resolution $res --variables $($vars -join ' ')"
        foreach ($v in $vars) {
            Run-Step "CNN llocv $v $res" "python CNN/llocv_cnn.py --time-resolution $res --score test --variable $v"
        }
        Run-Step "RGI llocv $res"    "python RGI/llocv_rgi.py --time-resolution $res --variables $($vars -join ' ')"
        foreach ($v in $vars) {
            Run-Step "SMACNP llocv $v $res" "python SMACNP/llocv_smacnp.py --time-resolution $res --variable $v"
        }

        # ---------- Select best method and produce for this resolution ----------
        Write-Host "`n---------- SELECT AND PRODUCE BEST ($res) ----------" -ForegroundColor Magenta
        Run-Step "select_and_produce_best $res" "python select_and_produce_best.py --time-resolution $res"
    }

    Write-Host "`nEverything finished." -ForegroundColor Green
} finally {
    Stop-Transcript
    Write-Host "Log saved to: $logFile" -ForegroundColor Yellow
}
