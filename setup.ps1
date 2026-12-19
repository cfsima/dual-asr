# Sets up the two isolated Python 3.12 environments for dual-asr using uv:
#   .venv             -> CUDA 12 stack (faster-whisper / KB-Whisper-large / Whisper v3)
#   .venv-pianissimo  -> CUDA 13 stack (onnx-asr / Pianissimo-sv / Parakeet TDT ONNX)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required. Install it from https://docs.astral.sh/uv/ and re-run setup.ps1."
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning "ffmpeg was not found on PATH. Install ffmpeg to convert non-WAV inputs automatically."
}

$env:UV_CACHE_DIR = Join-Path $Root ".cache\uv"
$env:HF_HOME = Join-Path $Root ".cache\hf"
New-Item -ItemType Directory -Force -Path $env:UV_CACHE_DIR, $env:HF_HOME | Out-Null

# Pick Python 3.12 if available, otherwise let uv resolve 3.12
$PythonSpec = "3.12"
if (Test-Path "C:\Python312\python.exe") {
    $PythonSpec = "C:\Python312\python.exe"
}

Write-Host "`n=== Creating .venv (CUDA 12 / faster-whisper) ===" -ForegroundColor Cyan
if (-not (Test-Path (Join-Path $Root ".venv\Scripts\python.exe"))) {
    uv venv --python $PythonSpec (Join-Path $Root ".venv")
}
uv pip install --python (Join-Path $Root ".venv\Scripts\python.exe") `
    faster-whisper `
    huggingface-hub `
    soundfile `
    numpy `
    silero-vad `
    nvidia-cublas-cu12 `
    nvidia-cudnn-cu12 `
    nvidia-cuda-nvrtc-cu12

Write-Host "`n=== Creating .venv-pianissimo (CUDA 13 / onnx-asr) ===" -ForegroundColor Cyan
if (-not (Test-Path (Join-Path $Root ".venv-pianissimo\Scripts\python.exe"))) {
    uv venv --python $PythonSpec (Join-Path $Root ".venv-pianissimo")
}
$OnnxPy = Join-Path $Root ".venv-pianissimo\Scripts\python.exe"
uv pip install --python $OnnxPy `
    onnx-asr `
    "onnxruntime-gpu[cuda,cudnn]==1.32.0" `
    "nvidia-cublas~=13.0" `
    huggingface-hub `
    soundfile `
    numpy

# Ensure CPU onnxruntime does not shadow onnxruntime-gpu if pulled transitively.
$hasCpuOrt = uv pip list --python $OnnxPy | Select-String "^onnxruntime\s"
if ($hasCpuOrt) {
    uv pip uninstall --python $OnnxPy onnxruntime
    uv pip install --python $OnnxPy --reinstall "onnxruntime-gpu==1.32.0"
}

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "Launch GUI:  .\start_gui.ps1  (or double-click start_gui.bat)"
Write-Host "Run CLI:     .venv\Scripts\python.exe dual_asr.py path\to\audio.m4a --lang sv"
