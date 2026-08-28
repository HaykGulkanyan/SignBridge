# tasks.ps1 — the full SignBridge command sequence for PowerShell.
# Usage:  .\tasks.ps1 <task>     e.g.  .\tasks.ps1 setup
# Run tasks IN THE ORDER listed by:  .\tasks.ps1 help

param(
    [Parameter(Position = 0)][string]$Task = "help",
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)

$ErrorActionPreference = "Stop"
$Venv = Join-Path $PSScriptRoot ".venv"
$Py = Join-Path $Venv "Scripts\python.exe"

function Assert-Venv {
    if (-not (Test-Path $Py)) {
        Write-Host "No .venv found. Run:  .\tasks.ps1 setup" -ForegroundColor Red
        exit 1
    }
}

switch ($Task) {
    "setup" {
        # Create the venv with Python 3.12 (system 3.14 is too new for mediapipe).
        py -3.12 -m venv $Venv
        & $Py -m pip install --upgrade pip
        & $Py -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
        # Torch comes from the cu128 index (RTX 5060 / sm_120 needs it):
        & $Py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
        & $Py -m pip install -e $PSScriptRoot     # the signbridge package + CLI
        # Verify the two fragile installs:
        & $Py -c "import mediapipe; print('mediapipe OK:', mediapipe.__version__)"
        & $Py (Join-Path $PSScriptRoot "scripts\check_gpu.py")
    }
    "check-gpu"    { Assert-Venv; & $Py scripts\check_gpu.py }
    "verify"       { Assert-Venv; & $Py scripts\verify_dataset.py }
    "filter"       { Assert-Venv; & $Py scripts\filter_vocab.py }
    "extract"      { Assert-Venv; & $Py scripts\extract_keypoints.py }
    "augment-test" { Assert-Venv; & $Py scripts\augment.py }
    "train"        { Assert-Venv; & $Py train.py }
    "evaluate"     { Assert-Venv; & $Py scripts\evaluate.py }
    "export"       { Assert-Venv; & $Py scripts\export_model.py }
    "benchmark"    { Assert-Venv; & $Py scripts\benchmark.py }
    "run"          { Assert-Venv; & $Py -m signbridge.cli run }
    "run-no-llm"   { Assert-Venv; & $Py -m signbridge.cli run --no-llm }
    "sentence-eval" { Assert-Venv; & $Py eval\sentence_accuracy.py }
    "test"         { Assert-Venv; & $Py -m pytest tests -q }
    "tensorboard"  { Assert-Venv; & (Join-Path $Venv "Scripts\tensorboard.exe") --logdir runs }
    "record"       {
        Assert-Venv
        if (-not $Rest -or $Rest.Count -lt 1) { Write-Host "Usage: .\tasks.ps1 record <GLOSS>"; exit 1 }
        & $Py tools\record_sign.py --gloss $Rest[0]
    }
    "finetune"     { Assert-Venv; & $Py finetune.py }
    default {
        Write-Host "SignBridge tasks (run in this order):"
        Write-Host "  setup          create .venv (py -3.12), install everything, check GPU"
        Write-Host "  check-gpu      re-run the GPU/CUDA verification"
        Write-Host "  verify         verify the ASL_Citizen dataset is complete"
        Write-Host "  filter         match vocab -> coverage report + selected clips"
        Write-Host "  extract        extract MediaPipe keypoints (long: hours)"
        Write-Host "  augment-test   sanity-check augmentations on one clip"
        Write-Host "  train          train the classifier (GPU)"
        Write-Host "  evaluate       re-run test-split evaluation of the newest run"
        Write-Host "  export         export best model to TorchScript + ONNX"
        Write-Host "  benchmark      measure CPU/GPU latency per window"
        Write-Host "  run            live webcam recognition (LLM sentences)"
        Write-Host "  run-no-llm     live recognition without the LLM"
        Write-Host "  sentence-eval  40-utterance sentence-level accuracy (needs API key)"
        Write-Host "  test           run the unit tests"
        Write-Host "  tensorboard    open training curves (http://localhost:6006)"
        Write-Host "  record <G>     record personal samples for gloss G"
        Write-Host "  finetune       fine-tune with personal recordings"
    }
}
