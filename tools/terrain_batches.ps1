<#
Runs terrain-check batches unattended: starts RimWorld with -terrainbatch=<save>, which loads the save, runs
"Terrain check: next batch" (up to 300 blueprints) and quits; then starts it again, until the world has nothing left,
-MaxBatches is reached or a run reports an error. A run that takes longer than -TimeoutHours is killed and counted
(blueprints already written to data/terrain are skipped by the next batch, so nothing is lost but the one in progress).

The save: a colony on the world to check (same seed and coverage as the blueprints), with the mod list the check needs
(Geological Landforms, Biome Transitions, RealRuins). Steam should be running.

-Builds: RealRuins builds to check instead of the matching ones (comma-separated, passed as -terrainbuilds), to test
whether uploads from other builds reproduce their terrain.

Usage: powershell -ExecutionPolicy Bypass -File tools\terrain_batches.ps1 -Save village50 [-MaxBatches 4] [-TimeoutHours 5]
       [-Builds 2.2.2.41846,2.2.2.36610,2.2.2.41915]
Score afterwards: python tools/terrain_score.py village
#>
param(
    [Parameter(Mandatory = $true)][string]$Save,
    [int]$MaxBatches = 4,
    [double]$TimeoutHours = 5,
    [string]$Builds = '',
    [int]$BatchSize = 0     # blueprints per run (-terrainbatchsize); 0 = the mod's default, 300
)

$mod = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $mod '..\..\RimWorldWin64.exe' | Resolve-Path
$status = Join-Path $mod 'runs\terrain_batch_status.txt'
$log = Join-Path $mod 'runs\terrain_batches.log'
New-Item -ItemType Directory -Force (Split-Path $status) | Out-Null

function Write-Log($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg"
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

if (Get-Process RimWorldWin64 -ErrorAction SilentlyContinue) {
    Write-Log 'RimWorld is already running; close it first.'
    exit 1
}

for ($i = 1; $i -le $MaxBatches; $i++) {
    Remove-Item $status -ErrorAction SilentlyContinue
    $gameArgs = @("-terrainbatch=$Save")
    if ($Builds) { $gameArgs += "-terrainbuilds=$Builds" }
    if ($BatchSize -gt 0) { $gameArgs += "-terrainbatchsize=$BatchSize" }
    Write-Log "batch $i of ${MaxBatches}: starting RimWorld with $($gameArgs -join ' ')"
    $p = Start-Process -FilePath $exe -ArgumentList $gameArgs -PassThru
    if (-not $p.WaitForExit([int]($TimeoutHours * 3600 * 1000))) {
        Write-Log "batch ${i}: still running after $TimeoutHours h, killing it"
        Stop-Process -Id $p.Id -Force
        Start-Sleep -Seconds 10
        continue
    }
    $result = if (Test-Path $status) { (Get-Content $status -Raw).Trim() } else { 'no status (crashed or closed by hand)' }
    Write-Log "batch ${i}: $result"
    if ($result -eq 'checked 0') { Write-Log 'nothing left to check on this world'; break }
    if ($result -like 'error*') { break }
    Start-Sleep -Seconds 10   # let the old process release its files
}
Write-Log 'finished'
