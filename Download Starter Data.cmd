@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
echo Requires your Hugging Face login and approved HABS dataset access.
echo Downloads the tables and day-1 emotion recordings for up to 12 participants.
".venv\Scripts\python.exe" download_starter_data.py
if errorlevel 1 (
  echo Download failed. Check login and dataset approval before retrying.
  pause
  exit /b 1
)
pause
