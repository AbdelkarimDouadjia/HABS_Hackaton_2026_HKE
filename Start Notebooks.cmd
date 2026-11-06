@echo off
cd /d "%~dp0"
set "PATH=%~dp0.venv\Scripts;%PATH%"
".venv\Scripts\python.exe" -m notebook starting_notebooks/bdf_exploration.ipynb
if errorlevel 1 pause
