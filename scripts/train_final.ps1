$ErrorActionPreference = "Stop"

$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
$ckptDir = "checkpoints/final_simple_seed42"
$latestDir = "$ckptDir/latest"

Write-Host "=== DroneOps AI Final Training (500 Episodes, Seed 42) ===" -ForegroundColor Cyan

if (Test-Path "$latestDir/training_state.pt") {
    Write-Host "Resuming from $latestDir..."
    & $py main.py --resume $latestDir --episodes 500 --seed 42 --no-dashboard --checkpoint-dir $ckptDir
} else {
    Write-Host "Starting fresh 500-episode training into $ckptDir..."
    & $py main.py --episodes 500 --seed 42 --no-dashboard --checkpoint-dir $ckptDir
}

exit $LASTEXITCODE
