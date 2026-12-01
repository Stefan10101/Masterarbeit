# run_half_hourly_all.ps1
# Half-hourly tune + LLOCV.
# Hours: default 00/06/12/18. Timestamps capped at 365 by sampling whole days
# (91 days x 4 hours = 364 slots, balanced across the day).
# Tune and LLOCV both pass --max-times 365.
# Produce left commented. Stops on first non-zero exit.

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
$env:WEEKLY_HOLDOUT_STAMP = Join-Path $PSScriptRoot "Output\_run_stamp\holdout_stamp.json"
python (Join-Path $PSScriptRoot "shared\splits\stamp_holdout.py")
if ($LASTEXITCODE -ne 0) { throw "holdout stamp failed" }
# Parents first, then children (so inherited hypers exist).
$parents = @("precip_sum","temp_mean","wind_mean","rh_mean","snow_mean","slr","swe")
$children = @("temp_min","temp_max","wind_max","snow_max","snow_min","slr_min","slr_max","swe_min","swe_max")
$vars = $parents + $children
$res  = "half_hourly"
$cap  = "--max-times 365"

function Run-Step($label, $cmd) {
    Write-Host "`n========== $label ==========" -ForegroundColor Cyan
    Write-Host $cmd
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { throw "FAILED: $label (exit $LASTEXITCODE)" }
    $sw.Stop()
    Write-Host "OK ($([math]::Round($sw.Elapsed.TotalMinutes,1)) min)" -ForegroundColor Green
}

# IDW
Run-Step "IDW tune"  "python IDW/tune_idw.py --time-resolution $res $cap --variables $($vars -join ' ')"
Run-Step "IDW llocv" "python IDW/llocv_idw.py --time-resolution $res $cap --variables $($vars -join ' ')"
# Run-Step "IDW produce" "python IDW/produce_idw_maps.py --time-resolution $res --variables $($vars -join ' ')"

# Kriging — needs --months all
Run-Step "Kriging tune"  "python Kriging/tune_kriging.py --time-resolution $res $cap --months all --variables $($vars -join ' ')"
Run-Step "Kriging llocv" "python Kriging/llocv_kriging.py --time-resolution $res $cap --variables $($vars -join ' ')"
# Run-Step "Kriging produce" "python Kriging/produce_kriging_maps.py --time-resolution $res --variables $($vars -join ' ')"

# FREI — needs --months all and --score test
foreach ($v in $vars) {
    Run-Step "FREI tune $v"  "python FREI/tune_frei.py --time-resolution $res $cap --months all --variable $v"
    Run-Step "FREI llocv $v" "python FREI/llocv_frei.py --time-resolution $res $cap --score test --variable $v"
    # Run-Step "FREI produce $v" "python FREI/produce_frei_maps.py --time-resolution $res --variable $v"
}

# GAM — needs --months all and --score test
foreach ($v in $vars) {
    Run-Step "GAM tune $v"  "python GAM/tune_gam.py --time-resolution $res $cap --months all --variable $v"
    Run-Step "GAM llocv $v" "python GAM/llocv_gam.py --time-resolution $res $cap --score test --variable $v"
    # Run-Step "GAM produce $v" "python GAM/produce_gam_maps.py --time-resolution $res --variable $v"
}

# RFSI
Run-Step "RFSI tune"  "python RFSI/tune_pooled.py --time-resolution $res $cap --variables $($vars -join ' ')"
Run-Step "RFSI llocv" "python RFSI/llocv_pooled.py --time-resolution $res $cap --variables $($vars -join ' ')"
# Run-Step "RFSI produce" "python RFSI/produce_rfsi_maps.py --time-resolution $res --variables $($vars -join ' ')"

# CNN
foreach ($v in $vars) {
    Run-Step "CNN tune $v"  "python CNN/tune_cnn.py --time-resolution $res $cap --variable $v"
    Run-Step "CNN train $v" "python CNN/train_cnn.py --time-resolution $res $cap --variable $v"
    Run-Step "CNN llocv $v" "python CNN/llocv_cnn.py --time-resolution $res $cap --score test --variable $v"
    # Run-Step "CNN produce $v" "python CNN/produce_cnn_maps.py --time-resolution $res --variable $v"
}

# RGI
Run-Step "RGI tune"  "python RGI/tune_rgi.py --time-resolution $res $cap --variables $($vars -join ' ')"
Run-Step "RGI llocv" "python RGI/llocv_rgi.py --time-resolution $res $cap --variables $($vars -join ' ')"
# Run-Step "RGI produce" "python RGI/produce_rgi_maps.py --time-resolution $res --variables $($vars -join ' ')"

# SMACNP
foreach ($v in $vars) {
    Run-Step "SMACNP tune $v"  "python SMACNP/tune_smacnp.py --time-resolution $res $cap --variable $v"
    Run-Step "SMACNP llocv $v" "python SMACNP/llocv_smacnp.py --time-resolution $res $cap --variable $v"
    # Run-Step "SMACNP produce $v" "python SMACNP/produce_smacnp_maps.py --time-resolution $res --variable $v"
}

Write-Host "`nHalf-hourly (00/06/12/18, 365 slots) tune + LLOCV finished (maps still commented)." -ForegroundColor Green
} finally {
    Stop-Transcript
    Write-Host "Log saved to: $logFile" -ForegroundColor Yellow
}
