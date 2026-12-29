@echo off
cd /d "%~dp0"
set "HF_HOME=%CD%\cache\huggingface"
set "TORCH_HOME=%CD%\cache\torch"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
".venv\Scripts\python.exe" app.py
if errorlevel 1 pause
