@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m unittest -q
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u -c "from pathlib import Path; from clean_signals import extract_clean; from signal_study import reservation; from threadpoolctl import threadpool_limits; threadpool_limits(limits=1); extract_clean(Path('sample'),reservation()['development_ids'],Path('out/signal_audit/features'))"
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u signal_study.py --stage development
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u signal_study.py --stage shuffle
if errorlevel 1 goto done
".venv\Scripts\python.exe" report_signal_study.py --development-only
if errorlevel 1 goto done
".venv\Scripts\python.exe" signal_study.py --stage freeze
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u signal_study.py --stage final
if errorlevel 1 goto done
".venv\Scripts\python.exe" report_signal_study.py
:done
pause
