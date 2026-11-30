"""티어별 기준선: 그 티어에 오래 머문 선수의 솔로랭크 경기(모든 포지션)를 모은다.

Riot은 티어 이력을 주지 않으므로 league-v4 목록의 값으로 대신 거른다.
  - 이번 시즌 판수(wins+losses) >= --min-games
  - freshBlood=false (최근 올라온 선수 아님), 시즌 승률 --wr-min~--wr-max
  - veteran은 --veteran일 때만 (2026-11-17 probe: 브론즈~에메랄드 0명, 아이언 1%, 다이아 5%, 마스터 78%라 기본 끔)
선수 편중을 막기 위해 시드 1명당 최대 --per-seed 판만 받는다.
받은 경기는 data/tiers/<TIER>/raw/<경기>.json.gz (경기 정보+타임라인+시드 정보).

  python collect/collect_tiers.py --probe        # 티어별 시드 기준 분포만 보기(경기 안 받음)
  python collect/collect_tiers.py --target 1000  # 아이언→브론즈→…→마스터 순서
  python collect/collect_tiers.py --patch 26.23 --target 30 --root data/tiers_26.23   # 리플레이용 새 패치 경기만 조금

끊기거나 키가 만료돼도 같은 명령으로 다시 실행하면 이어서 받는다.
"""
import argparse
import gzip
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from riot_api import RiotAPI, KeyExpired  # noqa: E402
from collect_matches import version_key  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "tiers")
DIVISIONS = ["I", "II", "III", "IV"]
ORDER = "IRON,BRONZE,SILVER,GOLD,PLATINUM,EMERALD,DIAMOND,MASTER"
APEX = {"MASTER", "GRANDMASTER", "CHALLENGER"}


BUILD = ""


def client_build():
    sys.path.insert(0, ROOT)
    from tools.replay_track import DEFAULT_GAME_DIR, LCU, find_game_dir
    v = (LCU(find_game_dir(DEFAULT_GAME_DIR)).get("/lol-replays/v1/configuration") or {}).get("gameVersion", "")
    return ".".join(v.split(".")[:3])


def save_json(path, obj, gz=False):
    tmp = path + ".tmp"
    opener = gzip.open if gz else open
    with opener(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def raw_dir(tier):
    d = os.path.join(OUT, tier, "raw")
    os.makedirs(d, exist_ok=True)
    return d


def saved(tier):
    return sum(1 for n in os.listdir(raw_dir(tier)) if n.endswith(".json.gz"))


def all_saved_ids():
    ids = set()
    if os.path.isdir(OUT):
        for t in os.listdir(OUT):
            d = os.path.join(OUT, t, "raw")
            if os.path.isdir(d):
                ids.update(n[:-8] for n in os.listdir(d) if n.endswith(".json.gz"))
    return ids


def fetch_seeds(api, tier, max_pages):
    """구간별 목록을 받아 data/tiers/<TIER>/entries.json에 저장(재실행 시 재사용)."""
    path = os.path.join(OUT, tier, "entries.json")
    cached = load_json(path, None)
    if cached is not None:
        return cached
    entries = []
    if tier in APEX:
        rows = api.apex_entries(tier.lower())
        entries = [{"puuid": r.get("puuid"), "division": "I", "lp": r.get("leaguePoints"),
                    "wins": r.get("wins", 0), "losses": r.get("losses", 0),
                    "veteran": bool(r.get("veteran")), "freshBlood": bool(r.get("freshBlood")),
                    "inactive": bool(r.get("inactive"))} for r in rows if r.get("puuid")]
        print(f"  {tier}: {len(entries)}명")
    for div in ([] if tier in APEX else DIVISIONS):
        for page in range(1, max_pages + 1):
            rows = api.tier_entries(tier, div, page)
            if not rows:
                break
            entries.extend({"puuid": r.get("puuid"), "division": div,
                            "lp": r.get("leaguePoints"), "wins": r.get("wins", 0),
                            "losses": r.get("losses", 0), "veteran": bool(r.get("veteran")),
                            "freshBlood": bool(r.get("freshBlood")),
                            "inactive": bool(r.get("inactive"))} for r in rows if r.get("puuid"))
        print(f"  {tier} {div}: 누적 {len(entries)}명")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_json(path, entries)
    return entries


def win_rate(e):
    return e["wins"] / max(e["wins"] + e["losses"], 1)


def is_long_stay(e, min_games, need_veteran, wr=(0.0, 1.0)):
    """오래 머문 선수: 판수 많음 + veteran + 최근 승급 아님 + 시즌 승률이 범위 안.

    승률 범위는 부캐 양학(빠르게 올라가 승률 높음)과 일부러 던져 티어를 붙잡는 계정(한쪽으로 쏠림)을
    줄이려는 것. 오래 머문 선수는 시즌 승률이 50% 근처에 모인다.
    """
    if e["inactive"] or e["freshBlood"]:
        return False
    if need_veteran and not e["veteran"]:
        return False
    return e["wins"] + e["losses"] >= min_games and wr[0] <= win_rate(e) <= wr[1]


def probe(entries, tier):
    import statistics
    n = len(entries)
    games = sorted(e["wins"] + e["losses"] for e in entries)
    q = lambda p: games[min(n - 1, int(p * n))] if n else 0  # noqa: E731
    vet = [e for e in entries if e["veteran"]]
    fresh = sum(e["freshBlood"] for e in entries)
    print(f"[{tier}] {n}명 · 판수 중앙 {q(0.5)} (p25 {q(0.25)}, p75 {q(0.75)}, p90 {q(0.9)})")
    print(f"  veteran {len(vet)}명 ({len(vet) / max(n, 1):.0%}), 그 판수 중앙 "
          f"{statistics.median([e['wins'] + e['losses'] for e in vet]) if vet else '-'}"
          f" · freshBlood {fresh}명 ({fresh / max(n, 1):.0%})")
    wrs = sorted(win_rate(e) for e in entries if e["wins"] + e["losses"] >= 150)
    if wrs:
        m = len(wrs)
        print(f"  판수>=150 시즌 승률 p5 {wrs[int(0.05 * m)]:.0%} · 중앙 {wrs[m // 2]:.0%} · "
              f"p95 {wrs[min(m - 1, int(0.95 * m))]:.0%} · 60% 넘음 {sum(w > 0.6 for w in wrs) / m:.0%}")
    for g in (50, 100, 150, 200, 300):
        a = sum(is_long_stay(e, g, False) for e in entries)
        b = sum(is_long_stay(e, g, True) for e in entries)
        print(f"  판수>={g}: {a}명 · +veteran {b}명")


def collect_seed(api, tier, seed, prefix_key, state, per_seed, target, seen):
    rej = state["rejected"]
    got = 0
    ids = api.match_ids(seed["puuid"], start=0, count=20)
    for mid in ids:
        if got >= per_seed or saved(tier) >= target:
            return
        if mid in seen:
            continue
        if rej.get(mid) == "older_patch":
            return
        if mid in rej:
            continue
        detail = api.match(mid)
        if not detail:
            rej[mid] = "not_found"
            continue
        info = detail["info"]
        vkey = version_key(info["gameVersion"])
        if vkey < prefix_key:
            rej[mid] = "older_patch"
            return
        if vkey > prefix_key:
            rej[mid] = "newer_patch"
            continue
        if BUILD and not info["gameVersion"].startswith(BUILD):
            rej[mid] = "other_build"   # 같은 패치의 이전 핫픽스: 시드의 다음 경기로(더 옛 경기는 이전 빌드일 테니 멈춤)
            return
        if any(p.get("gameEndedInEarlySurrender") for p in info["participants"]):
            rej[mid] = "remake"
            continue
        me = next((p for p in info["participants"] if p["puuid"] == seed["puuid"]), None)
        if not me:
            rej[mid] = "seed_missing"
            continue
        timeline = api.timeline(mid)
        if not timeline:
            rej[mid] = "no_timeline"
            continue
        save_json(os.path.join(raw_dir(tier), f"{mid}.json.gz"),
                  {"detail": detail, "timeline": timeline,
                   "seed": dict(seed, tier=tier, participantId=me["participantId"],
                                teamPosition=me.get("teamPosition"))}, gz=True)
        seen.add(mid)
        got += 1
        print(f"    저장 {mid} ({me.get('teamPosition')} {me['championName']}) "
              f"{tier} {saved(tier)}/{target} · API {api.calls}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default=ORDER,
                    help="쉼표 구분, 순서대로 채움 (기본 아이언→마스터)")
    ap.add_argument("--target", type=int, default=1000, help="티어당 경기 수")
    ap.add_argument("--patch", default="", help="예: 26.22. 비우면 첫 시드의 최신 경기 패치")
    ap.add_argument("--min-games", type=int, default=150)
    ap.add_argument("--wr-min", type=float, default=0.35, help="시즌 승률 하한(아이언 150판+ 중앙 44%)")
    ap.add_argument("--wr-max", type=float, default=0.58, help="시즌 승률 상한(양학 부캐 거르기)")
    ap.add_argument("--veteran", action="store_true", help="veteran 조건 켜기(다이아 아래는 거의 0명)")
    ap.add_argument("--no-veteran", action="store_true", help="(기본값과 같음, 예전 명령 호환)")
    ap.add_argument("--per-seed", type=int, default=3)
    ap.add_argument("--max-pages", type=int, default=8, help="구간당 목록 페이지(205명/쪽)")
    ap.add_argument("--platform", default="kr")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--root", default="", help="저장 폴더(기본 data/tiers). 예: data/tiers_26.23 (패치별로 따로 둘 때). "
                                             "'auto'면 data/tiers_<빌드> (--build와 함께)")
    ap.add_argument("--build", default="", help="gameVersion 빌드까지 맞출 때(리플레이용). 예: 16.23.841 또는 'client'"
                                              "(롤 클라이언트에서 읽음). 핫픽스만 달라도 리플레이가 안 열려서 필요")
    args = ap.parse_args()
    global OUT, BUILD
    if args.build == "client":
        args.build = client_build()
        print(f"클라이언트 빌드 {args.build}")
    BUILD = args.build.rstrip(".") + "." if args.build else ""
    if args.root == "auto":
        args.root = os.path.join("data", f"tiers_{args.build}")
    if args.root:
        OUT = os.path.join(ROOT, args.root)

    api = RiotAPI(platform=args.platform)
    state_path = os.path.join(OUT, "state.json")
    os.makedirs(OUT, exist_ok=True)
    state = load_json(state_path, {"seeds_done": {}, "rejected": {}, "patch": ""})
    seen = all_saved_ids()
    t0 = time.time()
    try:
        for tier in [t.strip().upper() for t in args.tiers.split(",") if t.strip()]:
            entries = fetch_seeds(api, tier, args.max_pages)
            if args.probe:
                probe(entries, tier)
                continue
            seeds = [e for e in entries if is_long_stay(e, args.min_games, args.veteran and not args.no_veteran,
                                                (args.wr_min, args.wr_max))]
            random.Random(0).shuffle(seeds)
            print(f"[{tier}] 시드 후보 {len(seeds)}/{len(entries)}명 · 현재 {saved(tier)}/{args.target}판")
            if args.target > len(seeds) * args.per_seed:
                print(f"  주의: 시드×{args.per_seed}판 < 목표. --min-games를 낮추거나 --max-pages를 늘리세요.")
            patch = args.patch or (f"{int(BUILD.split('.')[0]) + 10}.{BUILD.split('.')[1]}" if BUILD else state["patch"])
            if not patch and seeds:
                ids = api.match_ids(seeds[0]["puuid"], count=1)
                gv = api.match(ids[0])["info"]["gameVersion"] if ids else ""
                patch = f"{int(gv.split('.')[0]) + 10}.{gv.split('.')[1]}"
                print(f"  패치 자동: {patch} (gameVersion {gv})")
            state["patch"] = patch
            year, minor = patch.split(".")
            prefix_key = (int(year) - 10, int(minor))
            done = set(state["seeds_done"].get(tier, []))
            for i, s in enumerate(seeds):
                if saved(tier) >= args.target:
                    break
                if s["puuid"] in done:
                    continue
                print(f"  ({i + 1}/{len(seeds)}) {tier} {s['division']} {s['lp']}LP "
                      f"{s['wins'] + s['losses']}판")
                collect_seed(api, tier, s, prefix_key, state, args.per_seed, args.target, seen)
                state["seeds_done"].setdefault(tier, []).append(s["puuid"])
                done.add(s["puuid"])
                save_json(state_path, state)
            print(f"[{tier}] {saved(tier)}판")
    except KeyExpired as e:
        save_json(state_path, state)
        sys.exit(str(e))
    except KeyboardInterrupt:
        save_json(state_path, state)
        sys.exit("\n중단. 다시 실행하면 이어서 받습니다.")
    save_json(state_path, state)
    print(f"완료 · API 호출 {api.calls}회 · {(time.time() - t0) / 60:.1f}분")


if __name__ == "__main__":
    main()
