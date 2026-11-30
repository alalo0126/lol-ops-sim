@echo off
chcp 65001 >nul
cd /d %~dp0
echo 1,000판 타임라인을 경기 끝까지 요약합니다 (몇 분 걸림)...
python tools\stage6_compact.py --full
echo.
echo 끝나면 data\stage6_full.json.gz 가 생겨요. 이 창은 닫아도 됩니다.
pause
