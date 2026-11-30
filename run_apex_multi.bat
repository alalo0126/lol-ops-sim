@echo off
REM Collect challenger/GM (+ pros in data\pros.txt) solo-queue games, patches 26.20-26.23, for late-game baron stats.
REM Double-click. Rerun to resume. Log: data\apex_multi\collect_log.txt
REM Keep this file ASCII only.
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set RIOT_API_KEY=
if exist "%~dp0..\riot_key.txt" set /p RIOT_API_KEY=<"%~dp0..\riot_key.txt"
python collect\collect_apex_multi.py --target 5000
pause
