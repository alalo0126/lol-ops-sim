"""챌린저·그랜드마스터 솔로랭크 경기를 여러 패치(기본 26.20~26.23)에 걸쳐 모은다 (후반 바론 표본 늘리기).

  python collect/collect_apex_multi.py --target 5000
  python collect/collect_apex_multi.py --compact-only      # 받아 둔 경기를 data/apex_multi_full.jsonl.gz로 요약만

- 26.20~26.23은 일반 협곡 시스템(바론·장로·영혼·용) 변경 없음(knowledge/patch_timeline.md, 26.23 노트).
- 마스터는 넣지 않음(kk 2026-11-30: 에메랄드~마스터를 오가는 선수가 많음).
  지금 티어만 API로 보이므로 '이번 시즌 판 수'(wins+losses) --min-games 이상인 선수만 시드로 쓴다.
- 시드 포지션은 상관없음(바론 분석은 양 팀 정글러 위치만 씀). 같은 경기는 한 번만, 1단계 1,000판(data/raw)과 겹치면 뺀다.
- 한 선수 쏠림 방지: 선수당 --per-player판까지.
- 프로(kk 2026-11-30): data/pros.txt에 한 줄에 Riot ID 하나("이름#태그", # 뒤 태그 필수, '//' 뒤는 메모)를 적으면
  티어·판 수 조건 없이 먼저 시드로 쓴다(--pro-per-player판까지). 한국 서버 계정만. deeplol.gg 프로 목록은 화면이 스크립트로
  그려져 자동으로 못 읽으므로 손으로 옮긴다.
- 원본은 data/apex_multi/raw/<경기>.json.gz(판당 약 100KB). 끊겨도 같은 명령으로 이어서 받는다.
"""
import argparse
import datetime
import gzip
import json
import os
import sys
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from riot_api import RiotAPI, KeyExpired  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "apex_multi")
RAW = os.path.join(OUT, "raw")
STATE = os.path.join(OUT, "state.json")
LOG = os.path.join(OUT, "collect_log.txt")
COMPACT = os.path.join(DATA, "apex_multi_full.jsonl.gz")


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8", buffering=1)
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def vkey(game_version):
    a, b = game_version.split(".")[:2]
    return int(a), int(b)


def patch_key(patch):   # 표기 26.20 → API 16.20
    y, m = patch.split(".")
    return int(y) - 10, int(m)


def load_state():
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    return {"players_done": [], "rejected": {}, "per_player": {}}


def save_state(state):
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.replace(tmp, STATE)


def saved():
    return {n[:-8] for n in os.listdir(RAW) if n.endswith(".json.gz")}


def collect_player(api, puuid, tier, lo, hi, state, have, target, per_player, start_time):
    got = state["per_player"].get(puuid, 0)
    start = 0
    while got < per_player and len(have) < target:
        ids = api.match_ids(puuid, start=start, count=100, start_time=start_time)
        if not ids:
            break
        for mid in ids:
            if got >= per_player or len(have) >= target:
                break
            if mid in have or mid in state["rejected"]:
                if state["rejected"].get(mid) == "older_patch":
                    state["per_player"][puuid] = got
                    return
                continue
            detail = api.match(mid)
            if not detail:
                state["rejected"][mid] = "not_found"
                continue
            info = detail["info"]
            k = vkey(info["gameVersion"])
            if k < lo:
                state["rejected"][mid] = "older_patch"
                state["per_player"][puuid] = got
                return
            if k > hi:
                state["rejected"][mid] = "newer_patch"
                continue
            if any(p.get("gameEndedInEarlySurrender") for p in info["participants"]):
                state["rejected"][mid] = "remake"
                continue
            if sum(p.get("teamPosition") == "JUNGLE" for p in info["participants"]) != 2:
                state["rejected"][mid] = "no_two_junglers"
                continue
            timeline = api.timeline(mid)
            if not timeline:
                state["rejected"][mid] = "no_timeline"
                continue
            seed = next((p for p in info["participants"] if p["puuid"] == puuid), {})
            path = os.path.join(RAW, f"{mid}.json.gz")
            with gzip.open(path + ".tmp", "wt", encoding="utf-8") as f:
                json.dump({"detail": detail, "timeline": timeline,
                           "seed": {"puuid": puuid, "tier": tier, "participantId": seed.get("participantId")}}, f, ensure_ascii=False)
            os.replace(path + ".tmp", path)
            have.add(mid)
            got += 1
            print(f"    저장 {mid} {info['gameVersion'][:5]} {info['gameDuration'] // 60}분 · 누적 {len(have)}/{target} · API {api.calls}")
        start += len(ids)
        if len(ids) < 100:
            break
    state["per_player"][puuid] = got


def compact_all():
    """한 판씩 요약해 바로 쓴다(5,000판을 메모리에 모으면 PC에서 멈췄음, 2026-11-30)."""
    from tools.stage6_compact import compact
    names = sorted(n for n in os.listdir(RAW) if n.endswith(".json.gz"))
    tmp, ok = COMPACT + ".part", 0
    with gzip.open(tmp, "wt", encoding="utf-8") as out:
        for i, n in enumerate(names, 1):
            try:
                with gzip.open(os.path.join(RAW, n), "rt", encoding="utf-8") as f:
                    d = json.load(f)
                c = compact(d, full=True)
                c["match"] = n[:-8]
                c["seed_tier"] = d.get("seed", {}).get("tier")
                out.write(json.dumps(c) + "\n")
                ok += 1
            except Exception as e:  # 깨진 파일 하나로 전체를 멈추지 않는다
                print(f"  요약 실패 {n}: {e!r}")
            if i % 500 == 0:
                print(f"  요약 {i}/{len(names)}")
    os.replace(tmp, COMPACT)
    print(f"요약 {ok}판 → {COMPACT} ({os.path.getsize(COMPACT) / 1e6:.0f}MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-patch", default="26.20")
    ap.add_argument("--to-patch", default="26.23")
    ap.add_argument("--since", default="2026-10-07", help="이 날짜(KST) 이후 경기만 찾음(26.20 첫 경기 무렵)")
    ap.add_argument("--target", type=int, default=5000)
    ap.add_argument("--per-player", type=int, default=12)
    ap.add_argument("--min-games", type=int, default=150, help="이번 시즌 솔로랭크 판 수(wins+losses)가 이보다 적은 선수는 시드로 안 씀")
    ap.add_argument("--tiers", default="challenger,grandmaster")
    ap.add_argument("--platform", default="kr")
    ap.add_argument("--compact-only", action="store_true")
    ap.add_argument("--pros", default=os.path.join(DATA, "pros.txt"))
    ap.add_argument("--pro-per-player", dest="pro_per_player", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    sys.stdout = Tee(LOG)
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(sys.argv[1:])}")
    if a.compact_only:
        compact_all()
        return
    if "master" in a.tiers.split(","):
        print("주의: 마스터 포함")
    lo, hi = patch_key(a.from_patch), patch_key(a.to_patch)
    start_time = datetime.datetime.strptime(a.since + " +0900", "%Y-%m-%d %z").timestamp()
    have = saved()
    old = os.path.join(DATA, "raw")
    first_stage = {n[:-5] for n in os.listdir(old) if n.endswith(".json")} if os.path.isdir(old) else set()
    state = load_state()
    for mid in first_stage:
        state["rejected"].setdefault(mid, "in_stage1")   # 1단계 1,000판과 겹치는 경기는 뺀다(따로 합침)
    api = RiotAPI(platform=a.platform)
    print(f"패치 {a.from_patch}~{a.to_patch} · {a.since} 이후 · 목표 {a.target}판 · 지금 {len(have)}판 · 1단계 제외 {len(first_stage)}판")
    t0 = time.time()
    try:
        for line in (open(a.pros, encoding="utf-8-sig").read().splitlines() if os.path.exists(a.pros) else []):
            rid = line.split("//")[0].strip()
            if len(have) >= a.target or "#" not in rid:
                continue
            name, tag = rid.rsplit("#", 1)
            acc = api._get(f"https://{api.region}.api.riotgames.com/riot/account/v1/accounts/by-riot-id/"
                           f"{urllib.parse.quote(name.strip())}/{urllib.parse.quote(tag.strip())}")
            if not acc or not acc.get("puuid"):
                print(f"  프로 {rid}: 계정 못 찾음")
                continue
            if acc["puuid"] in state["players_done"]:
                continue
            print(f"  프로 {rid}")
            collect_player(api, acc["puuid"], "pro", lo, hi, state, have, a.target, a.pro_per_player, start_time)
            state["players_done"].append(acc["puuid"])
            save_state(state)
        for tier in a.tiers.split(","):
            entries = sorted(api.apex_entries(tier), key=lambda e: -e.get("leaguePoints", 0))
            ok = [e for e in entries if e.get("wins", 0) + e.get("losses", 0) >= a.min_games]
            print(f"[{tier}] {len(entries)}명 중 이번 시즌 {a.min_games}판 이상 {len(ok)}명")
            for i, e in enumerate(ok):
                if len(have) >= a.target:
                    break
                puuid = e.get("puuid")
                if not puuid or puuid in state["players_done"]:
                    continue
                print(f"  ({i + 1}/{len(ok)}) {tier} {e.get('leaguePoints')}LP {e.get('wins', 0) + e.get('losses', 0)}판")
                collect_player(api, puuid, tier, lo, hi, state, have, a.target, a.per_player, start_time)
                state["players_done"].append(puuid)
                save_state(state)
    except KeyboardInterrupt:
        save_state(state)
        print("중단. 다시 실행하면 이어서 받습니다.")
        return
    except KeyExpired as e:
        save_state(state)
        print(f"{e}\n키를 새로 받아 riot_key.txt에 넣고 다시 실행하면 이어서 받습니다.")
        return
    save_state(state)
    print(f"수집 끝: {len(have)}판 · API {api.calls}회 · {(time.time() - t0) / 60:.0f}분")
    compact_all()


if __name__ == "__main__":
    main()
