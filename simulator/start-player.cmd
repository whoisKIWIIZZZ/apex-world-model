@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not defined R5C_ROOT set "R5C_ROOT=C:\Games\R5C-S31"
set "PYTHONPATH=%~dp0deps"
set "PYTHONNOUSERSITE=1"
"%R5C_ROOT%\.r5c\python\python.exe" -B -X utf8 "%~dp0player.py"
if errorlevel 1 pause
