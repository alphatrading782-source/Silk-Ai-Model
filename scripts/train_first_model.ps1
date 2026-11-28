[CmdletBinding()]
param(
    [switch]$AcceptTinyStoriesLicense,
    [int]$TrainingSteps = 200,
    [int]$CorpusBytes = 8388608
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

if (-not $AcceptTinyStoriesLicense) {
    throw @"
TinyStories is distributed under CDLA-Sharing-1.0.
Read the agreement first: https://cdla.dev/sharing-1-0/
After reviewing it, rerun this script with -AcceptTinyStoriesLicense.
"@
}

if ($TrainingSteps -lt 1 -or $TrainingSteps -gt 10000) {
    throw "TrainingSteps must be between 1 and 10000."
}
if ($CorpusBytes -lt 1024 -or $CorpusBytes -gt 33554432) {
    throw "CorpusBytes must be between 1024 and 33554432."
}

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$venvPython = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "Creating local Python environment..."
    python -m venv (Join-Path $repoRoot ".venv")
    if ($LASTEXITCODE -ne 0) { throw "Python virtual environment creation failed." }
}

Write-Host "Installing SILK development, data, and training dependencies..."
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
& $venvPython -m pip install -e ".[dev,data,training]"
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }

Write-Host "Preparing a bounded TinyStories sample..."
& $venvPython -m silk.data.prepare_tinystories --accept-license --max-bytes $CorpusBytes
if ($LASTEXITCODE -ne 0) { throw "Dataset preparation failed." }

Write-Host "Training SILK's experimental CPU model..."
& $venvPython -m silk.training.train_tiny --data "data/training/tinystories.txt" --steps $TrainingSteps --batch-size 4 --gradient-accumulation 2 --threads 4 --output "checkpoints/silk-tiny-cpu.pt"
if ($LASTEXITCODE -ne 0) { throw "SILK training failed." }

Write-Host ""
Write-Host "First SILK training run finished."
Write-Host "Checkpoint: checkpoints/silk-tiny-cpu.pt"
Write-Host "Dataset metadata: data/training/tinystories.txt.metadata.json"
Write-Host "This is a small research prototype, not a general-purpose assistant."
