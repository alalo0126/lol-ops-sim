@echo off
chcp 65001 >nul
cd /d %~dp0..
if "%RIOT_API_KEY%"=="" if exist "D:\AI\lol\riot_key.txt" set /p RIOT_API_KEY=<"D:\AI\lol\riot_key.txt"
if "%RIOT_API_KEY%"=="" set /p RIOT_API_KEY=Riot API 키(RGAPI-...): 
rem 패치가 오면 game.cfg가 초기화돼 리플레이 API가 꺼진다 → 매번 다시 켠다
python -m tools.replay_track --enable-api --game-dir "D:\Riot Games\League of Legends"
rem 1) 지금 클라이언트 빌드와 같은 경기만 티어당 30판 (data\tiers_<빌드>)
python -u collect\collect_tiers.py --build client --root auto --target 30 --tiers GOLD,SILVER,BRONZE
rem 2) 리플레이: 골드는 26.22 18판에 더해 2판, 실버·브론즈 20판씩 (받기 한도에 걸리면 멈춤, 다음 날 다시 실행)
python -u -m tools.tier_replays --root auto --extra-from data/tiers --tier GOLD --count 20
python -u -m tools.tier_replays --root auto --tier SILVER --count 20
python -u -m tools.tier_replays --root auto --tier BRONZE --count 20
pause
