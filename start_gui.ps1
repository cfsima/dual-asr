$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root
$env:HF_HOME = Join-Path $Root ".cache\hf"

$Py = if (Test-Path (Join-Path $Root ".venv\Scripts\pythonw.exe")) {
    Join-Path $Root ".venv\Scripts\pythonw.exe"
} elseif (Test-Path (Join-Path $Root ".venv\Scripts\python.exe")) {
    Join-Path $Root ".venv\Scripts\python.exe"
} else {
    "python"
}

Start-Process -FilePath $Py -ArgumentList (Join-Path $Root "dual_asr_gui.py") -WorkingDirectory $Root
