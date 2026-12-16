# run_produce_april2025_best.ps1
# Produce gridded NC maps for April 2025 (daily) using only the best-performing
# method per parent variable. Models must already exist (tune/train already done).
# Parents only: precip_sum, temp_mean, wind_mean, rh_mean, snow_mean, swe.
# Stops on first non-zero exit.

$ErrorActionPreference = "Stop"

# Log all terminal output to Daten\Plots\logs
$datenRoot = Split-Path $PSScriptRoot -Parent
$logDir = Join-Path $datenRoot "Plots\logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$scriptBase = [System.IO.Path]::GetFileNameWithoutExtension($MyInvocation.MyCommand.Name)
$logFile = Join-Path $logDir "${scriptBase}_${timestamp}.txt"
Start-Transcript -Path $logFile -Force | Out-Null
Write-Host "Full log will be saved to: $logFile" -ForegroundColor Yellow

try {
$res    = "daily"
$months = "2025-04"

function Run-Step($label, $cmd) {
    Write-Host "`n========== $label ==========" -ForegroundColor Cyan
    Write-Host $cmd
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { throw "FAILED: $label (exit $LASTEXITCODE)" }
    $sw.Stop()
    Write-Host "OK ($([math]::Round($sw.Elapsed.TotalMinutes,1)) min)" -ForegroundColor Green
}

# Best method per parent (from LLOCV RMSE)
# precip_sum  -> RGI
# temp_mean   -> GAM
# wind_mean   -> SMACNP
# rh_mean     -> SMACNP
# snow_mean   -> Kriging
# swe         -> Kriging

#Run-Step "RGI produce precip_sum" `
 #   "python RGI/produce_rgi_maps.py --time-resolution $res --variables precip_sum --months $months"

#Run-Step "GAM produce temp_mean" `
   # "python GAM/produce_gam_maps.py --time-resolution $res --variable temp_mean --months $months"

#Run-Step "SMACNP produce wind_mean" `
  #  "python SMACNP/produce_smacnp_maps.py --time-resolution $res --variable wind_mean --months $months"

#Run-Step "SMACNP produce rh_mean" `
   # "python SMACNP/produce_smacnp_maps.py --time-resolution $res --variable rh_mean --months $months"

Run-Step "Kriging produce snow_mean" `
    "python Kriging/produce_kriging_maps.py --time-resolution $res --variables snow_mean --months $months"

Run-Step "Kriging produce swe" `
    "python Kriging/produce_kriging_maps.py --time-resolution $res --variables swe --months $months"

Write-Host "`nApril 2025 daily produce finished for best models." -ForegroundColor Green
} finally {
    Stop-Transcript
    Write-Host "Log saved to: $logFile" -ForegroundColor Yellow
}
