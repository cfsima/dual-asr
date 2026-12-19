@echo off
cd /d "%~dp0"
set "HF_HOME=%~dp0.cache\hf"
if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0dual_asr_gui.py"
) else (
    python "%~dp0dual_asr_gui.py"
)
