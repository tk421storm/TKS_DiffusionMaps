<#
Overnight run (2026-11-29, docs/PLAN_v6.md):
  a) trains v7r_mdm (configs/train_v7r.json: fine-tune from v6 with the rooms input, rooms per type from
     train/rooms.py) in WSL on the GPU, in the background: does the model follow a room list?
  b) meanwhile terrain-check batches of -BatchSize blueprints: first what is left on blood 50% (blood's blueprints are
     backed up in data/raw/rr_game/blood-250-50), then the new world town 50%;
  then scores both worlds (per RealRuins build) and waits for the training to finish.

Before starting: RimWorld closed (the mod DLL is rebuilt and installed first), Steam running, the save 'town50' made
(seed town, coverage 50%, map size 250, Geological Landforms, Biome Transitions, RealRuins, its blueprints downloaded).
Logs: runs/overnight_v7.log; training runs/v7r_mdm.log; batches runs/terrain_batches.log.
If the training stops early: bash tools/run_wsl_gpu.sh runs/v7r_mdm.log '~/venvs/dm/bin/python' -u train/train.py
configs/train_v7r.json --resume

-TrainConfig (default configs/train_v8.json): the training to run; its log is runs/<config name>.log
(train_v8.json -> runs/v8_mdm.log). Scores are written for the two saves' seeds (save name without trailing digits).

Usage: powershell -ExecutionPolicy Bypass -File tools\overnight_v7.ps1 [-FirstSave blood50] [-FirstBatches 6]
  [-Save town50] [-WorldBatches 10] [-BatchSize 100] [-TrainConfig configs/train_v8.json] [-SkipTraining]
#>
param(
    [string]$FirstSave = 'blood50',
    [int]$FirstBatches = 6,
    [string]$Save = 'town50',
    [int]$WorldBatches = 10,
    [int]$BatchSize = 100,
    [double]$TimeoutHours = 3,
    [string]$TrainConfig = 'configs/train_v8.json',
    [switch]$SkipTraining
)

$mod = Split-Path -Parent $PSScriptRoot
$log = Join-Path $mod 'runs\overnight_v7.log'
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
foreach ($s in @($FirstSave, $Save)) {
    if (-not (Test-Path (Join-Path $savesDir "$s.rws"))) { Write-Log "no save named '$s' in $savesDir"; exit 1 }
}
Write-Log "overnight v7: up to $FirstBatches batches on '$FirstSave', then up to $WorldBatches on '$Save', $BatchSize each"

# 0. Rebuild and install the mod (the batches load it)
$build = & dotnet build (Join-Path $mod 'DiffusionMaps.csproj') -c 1.6 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Log "mod build failed, stopping:`n$($build | Select-Object -Last 5 | Out-String)"
    exit 1
}
Write-Log 'mod built'

# a) training, in the background
$train = $null
$runName = (Get-Content (Join-Path $mod $TrainConfig) -Raw | ConvertFrom-Json).name
$trainLog = "runs/$runName.log"
if (-not $SkipTraining) {
    Write-Log "a) starting training $runName ($TrainConfig, log $trainLog)"
    $train = Start-Process -FilePath $bash -PassThru -WindowStyle Minimized -ArgumentList @(
        'tools/run_wsl_gpu.sh', $trainLog, '~/venvs/dm/bin/python', '-u', 'train/train.py', $TrainConfig)
    Start-Sleep -Seconds 180
    $head = Get-Content (Join-Path $mod $trainLog) -ErrorAction SilentlyContinue | Select-Object -Last 3
    Write-Log "training after 3 min: $($head -join ' | ')"
}

# b) terrain batches: blood's remainder, then town
foreach ($job in @(@($FirstSave, $FirstBatches), @($Save, $WorldBatches))) {
    Write-Log "b) up to $($job[1]) terrain batches of $BatchSize on '$($job[0])'"
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'terrain_batches.ps1') -Save $job[0] `
        -MaxBatches $job[1] -TimeoutHours $TimeoutHours -BatchSize $BatchSize
    Write-Log "b) '$($job[0])' done"
}

# scores (per world, per RealRuins build)
$seeds = @($FirstSave, $Save) | ForEach-Object { $_ -replace '\d+$', '' } | Select-Object -Unique
$scores = & python -I tools/terrain_score.py @seeds 2>&1
Set-Content -Path (Join-Path $mod 'runs\overnight_v7_scores.txt') -Value ($scores | Out-String) -Encoding utf8
Write-Log 'terrain scores written to runs/overnight_v7_scores.txt'

if ($train) {
    Write-Log 'waiting for the training to finish'
    $train.WaitForExit()
    $tail = Get-Content (Join-Path $mod $trainLog) | Select-Object -Last 4
    Write-Log "training finished: $($tail -join ' | ')"
}
Write-Log 'overnight v7 finished'
