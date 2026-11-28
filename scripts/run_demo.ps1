$ErrorActionPreference = "Stop"

$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
$ckptDir = "checkpoints/final_simple_seed42"

if (-not (Test-Path "$ckptDir/actor_trained.pth")) {
    Write-Error "Final checkpoint not found at '$ckptDir/actor_trained.pth'. Run .\scripts\train_final.ps1 first."
    exit 1
}

Write-Host "=== Launching DroneOps AI Mission Control ===" -ForegroundColor Cyan
& $py run_dashboard.py --checkpoint-dir $ckptDir
exit $LASTEXITCODE
