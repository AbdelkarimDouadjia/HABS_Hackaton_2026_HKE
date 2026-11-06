@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m unittest -q
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u improve_models.py --stage download
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u improve_models.py --stage development
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u ablate_features.py
if errorlevel 1 goto done
".venv\Scripts\python.exe" -u improve_models.py --stage final
if errorlevel 1 goto done
".venv\Scripts\python.exe" check_model_results.py
:done
pause
