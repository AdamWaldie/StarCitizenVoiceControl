@echo off
rem Starts the voice service. First run: see README "Install".
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (set PY=.venv\Scripts\python.exe) else (set PY=python)
%PY% -m scvc %*
pause
