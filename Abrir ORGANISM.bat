@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" "tools\windows_app.py"
) else (
  start "" pythonw "tools\windows_app.py"
)
