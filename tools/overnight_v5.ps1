<#
Overnight run (2026-11-24, docs/PLAN_v6.md):
  a) trains v5_mdm to completion (configs/train_v5.json: fine-tune from v4 with the edge-quarter and quality inputs),
     in WSL on the GPU, in the background;
  b) meanwhile, first: the test of the untested RealRuins builds on village 50% (do their uploads reproduce terrain
     like 41710 and 34661?): 98 blueprints, under an hour; village's blueprints are backed up in
     data/raw/rr_game/village-250-50, so a new world's download can't take them away;
  c) then up to -WorldBatches terrain-check batches of -BatchSize blueprints (100: smaller batches, as the game and the
     training share memory overnight) on the new world's save;
  then scores both worlds (per RealRuins build) and waits for the training to finish.

Before starting: RimWorld closed (the mod DLL is rebuilt first, for -terrainbuilds), Steam running, the new world's
save made (same seed and coverage 50%, Geological Landforms, Biome Transitions, RealRuins, its blueprints downloaded).
Each step logs to runs/overnight_v5.log; training to runs/v5_mdm.log, batches to runs/terrain_batches.log.
If the training stops early: bash tools/run_wsl_gpu.sh runs/v5_mdm.log '~/venvs/dm/bin/python' -u train/train.py
configs/train_v5.json --resume

Usage: powershell -ExecutionPolicy Bypass -File tools\overnight_v5.ps1 -Save blood50 -Seed blood [-WorldBatches 8]
  [-BatchSize 100] [-SkipTraining] [-SkipTest] [-TestSave village50] [-TestBuilds 2.2.2.41846,2.2.2.36610,2.2.2.41915]
#>
param(
    [Parameter(Mandatory = $true)][string]$Save,
    [Parameter(Mandatory = $true)][string]$Seed,
    [int]$WorldBatches = 8,
    [int]$BatchSize = 100,
    [string]$TestSave = 'village50',
    [string]$TestBuilds = '2.2.2.41846,2.2.2.36610,2.2.2.41915',
    [double]$TimeoutHours = 5,
    [switch]$SkipTraining,
    [switch]$SkipTest
)

$mod = Split-Path -Parent $PSScriptRoot
$log = Join-Path $mod 'runs\overnight_v5.log'
$bash = 'C:\Program Files\Git\bin\bash.exe'
New-Item -ItemType Directory -Force (Join-Path $mod 'runs') | Out-Null
Set-Location $mod

function Write-Log($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg"
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

if (Get-Process RimWorldWin64 -ErrorAction SilentlyContinue) {
    Write-Log 'RimWorld is running; close it first (the mod DLL is rebuilt before the batches).'
    exit 1
}
$savesDir = Join-Path $env:USERPROFILE 'AppData\LocalLow\Ludeon Studios\RimWorld by Ludeon Studios\Saves'
foreach ($s in @($Save) + $(if (-not $SkipTest) { @($TestSave) } else { @() })) {
    if (-not (Test-Path (Join-Path $savesDir "$s.rws"))) { Write-Log "no save named '$s' in $savesDir"; exit 1 }
}
Write-Log "overnight v5: save '$Save' (seed $Seed), up to $WorldBatches batches of $BatchSize$(if (-not $SkipTest) { "; first the test on '$TestSave', builds $TestBuilds" })"

# 0. Rebuild the mod (the builds test needs -terrainbuilds)
$build = & dotnet build (Join-Path $mod 'DiffusionMaps.csproj') -c 1.6 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Log "mod build failed; the builds test is skipped:`n$($build | Select-Object -Last 5 | Out-String)"
    $SkipTest = $true
} else { Write-Log 'mod built' }

# a) training, in the background
$train = $null
if (-not $SkipTraining) {
    Write-Log 'a) starting training v5_mdm (log runs/v5_mdm.log)'
    $train = Start-Process -FilePath $bash -PassThru -WindowStyle Minimized -ArgumentList @(
        'tools/run_wsl_gpu.sh', 'runs/v5_mdm.log', '~/venvs/dm/bin/python', '-u', 'train/train.py', 'configs/train_v5.json')
    Start-Sleep -Seconds 120
    $head = Get-Content (Join-Path $mod 'runs\v5_mdm.log') -ErrorAction SilentlyContinue | Select-Object -Last 3
    Write-Log "training after 2 min: $($head -join ' | ')"
}

# b) the untested builds on village 50% (short; first, so it is done whatever happens later)
if (-not $SkipTest) {
    Write-Log "b) test batch on '$TestSave' with builds $TestBuilds"
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'terrain_batches.ps1') -Save $TestSave `
        -MaxBatches 1 -TimeoutHours $TimeoutHours -Builds $TestBuilds -BatchSize $BatchSize
    Write-Log "b) done"
}

# c) the new world
Write-Log "c) up to $WorldBatches terrain batches of $BatchSize on '$Save'"
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'terrain_batches.ps1') -Save $Save `
    -MaxBatches $WorldBatches -TimeoutHours $TimeoutHours -BatchSize $BatchSize
Write-Log "c) done"

# scores (per world, per RealRuins build)
$scores = & python -I tools/terrain_score.py $Seed village 2>&1
Add-Content -Path (Join-Path $mod 'runs\overnight_v5_scores.txt') -Value ($scores | Out-String) -Encoding utf8
Write-Log 'terrain scores written to runs/overnight_v5_scores.txt'

if ($train) {
    Write-Log 'waiting for the training to finish'
    $train.WaitForExit()
    $tail = Get-Content (Join-Path $mod 'runs\v5_mdm.log') | Select-Object -Last 4
    Write-Log "training finished: $($tail -join ' | ')"
}
Write-Log 'overnight v5 finished'
