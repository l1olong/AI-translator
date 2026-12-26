@echo off
cd /d "%~dp0"
if exist "dist\VoxFlowUA\VoxFlowUA.exe" (
    start "" "dist\VoxFlowUA\VoxFlowUA.exe"
) else (
    start "" ".venv\Scripts\pythonw.exe" "run.py"
)
