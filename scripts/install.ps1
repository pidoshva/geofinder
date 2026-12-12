$ErrorActionPreference = "Stop"

Write-Host "==> Installing GeoFinder (Windows)..." -ForegroundColor Cyan

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Host "Error: Python 3.10+ is required and must be on PATH." -ForegroundColor Red
    exit 1
}

$venvDir = if ($env:VENV_DIR) { $env:VENV_DIR } else { ".venv" }

Write-Host "==> Creating virtual environment at $venvDir..." -ForegroundColor Cyan
python -m venv $venvDir

& "$venvDir\Scripts\Activate.ps1"

Write-Host "==> Installing GeoFinder + OpenCV + Gemini & Cloud Vision SDKs..." -ForegroundColor Cyan
python -m pip install --upgrade pip
pip install -e ".[all]"

if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
    Write-Host "==> Created .env from .env.example (add your GEMINI_API_KEY / GOOGLE_CLOUD_VISION_API_KEY)." -ForegroundColor Yellow
}

Write-Host "==> Installation complete! Running preflight diagnostics..." -ForegroundColor Green
geofinder doctor --skip-camera-probe --no-banner

Write-Host ""
Write-Host "Next steps:" -ForegroundColor Green
Write-Host "  1. Activate venv:  .\$venvDir\Scripts\Activate.ps1"
Write-Host "  2. Try live demo:  geofinder demo"
Write-Host "  3. Add keys in .env and run:  geofinder --5h"
