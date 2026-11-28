$ErrorActionPreference = "Stop"

Write-Host "=== DroneOps AI Setup ===" -ForegroundColor Cyan

# 1. Verify Python
$pyVersion = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Error "Python is not installed or not on PATH."
    exit 1
}
Write-Host "Using $pyVersion"

# 2. Create virtual environment
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment in .venv..."
    python -m venv .venv
}

$venvPy = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Error "Virtual environment python not found at $venvPy"
    exit 1
}

# 3. Install dependencies
Write-Host "Installing dependencies from requirements.txt..."
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r requirements.txt

# 4. Verify PyTorch & core imports
Write-Host "Verifying PyTorch and core module imports..."
& $venvPy -c "import torch, numpy, matplotlib, PySide6, pyqtgraph; from env.swarm_env import SwarmEnv; from training.trainer import Trainer; from evaluation.policies import RandomPolicy, HeuristicPolicy, SACPolicy; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"

# 5. Run quick smoke test
Write-Host "Running smoke tests..."
& $venvPy -m pytest tests/test_phase1_core.py -v
if ($LASTEXITCODE -ne 0) {
    Write-Error "Smoke tests failed."
    exit $LASTEXITCODE
}

Write-Host "Setup complete! Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
