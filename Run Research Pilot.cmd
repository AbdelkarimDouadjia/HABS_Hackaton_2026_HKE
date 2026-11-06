@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
".venv\Scripts\habs.exe" run --data ./sample --out ./out/pilot
if errorlevel 1 goto failed
".venv\Scripts\python.exe" plot_pilot.py --out ./out/pilot
if errorlevel 1 goto failed
echo Pilot results and figures are in out\pilot.
pause
exit /b 0
:failed
echo The pilot failed. Review the error above.
pause
exit /b 1
