@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -File "%~dp0HABS Results.ps1" status
pause
