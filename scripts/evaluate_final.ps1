$ErrorActionPreference = "Stop"

$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
$ckptDir = "checkpoints/final_simple_seed42"

if (-not (Test-Path "$ckptDir/actor_trained.pth")) {
    Write-Error "Final checkpoint not found at '$ckptDir/actor_trained.pth'. Run .\scripts\train_final.ps1 first."
    exit 1
}

Write-Host "=== DroneOps AI Final Evaluation (30 Held-Out Seeds: 2000..2029) ===" -ForegroundColor Cyan
& $py evaluate.py --episodes 30 --seed-start 2000 --checkpoint-dir $ckptDir --output-dir reports/final_benchmark
exit $LASTEXITCODE
