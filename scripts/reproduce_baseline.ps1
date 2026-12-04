$ErrorActionPreference = "Stop"

$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
$ckptDir = "checkpoints/final_simple_seed42"
$outDir  = "reports/baseline_reproduction"

if (-not (Test-Path "$ckptDir/actor_trained.pth")) {
    Write-Error "Baseline checkpoint not found at '$ckptDir/actor_trained.pth'. Run .\scripts\train_final.ps1 first."
    exit 1
}

Write-Host "=== Reproducing MLP-SAC Baseline (30 Seeds: 2000..2029) ===" -ForegroundColor Cyan
& $py evaluate.py --episodes 30 --seed-start 2000 --checkpoint-dir $ckptDir --output-dir $outDir
exit $LASTEXITCODE
