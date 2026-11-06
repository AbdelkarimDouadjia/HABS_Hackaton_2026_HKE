@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m unittest -q
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u participant_study.py --stage download
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u participant_study.py --stage development
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u participant_study.py --stage features --part 0
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u participant_study.py --stage features --part 1
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u participant_study.py --stage final
if errorlevel 1 goto done
".venv\Scripts\python.exe" report_participant_study.py
:done
pause
