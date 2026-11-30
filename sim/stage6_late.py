"""후반 확장 7단계: 6단계 비교를 18~30분으로. 실제 상황(전체 길이 1,000판)마다 학습 정글러의 다음 1분 선택을 뽑고,
범주별 반사실(첫 1분을 그 범주로 묶고 경기 끝까지)로 실제 승패를 비교한다.

    SIM_HORIZON=2100 STAGE6_POLICY=models/stage23_late/policy_latest.npz python3 -m sim.stage6_late situations
    ... python3 -m sim.stage6_late counterfactual --sample 1200
    ... python3 -m sim.stage6_late report     → reports/stage6_late.md

실제 상태 옮기기는 sim/stage6.py reconstruct(0~20분과 같음) + late_state(포탑·억제기·넥서스 포탑·바론·장로·영혼·버프).
알려진 단순화: 살아 있는 포탑의 방패·체력은 가득으로 둠(타임라인에 포탑 체력 없음), 넥서스 포탑은 깨진 뒤 3분 안이면 깨진 것으로.
"""
import argparse, collections, json, math, os, sys
from multiprocessing import Pool
import numpy as np

from .data import ROOT
from .game import Game
from .late import LATE_END_S
from .ppo import Policy
from .stage6 import (CATS, CAT_KO, CAT_ACTIONS, RealMatch, label, load_compact, reconstruct, sim_window, ELITE_KEY, OBJ_RULES)
from .winprob import WinProb

MINUTES = range(18, 31)
POLICY = os.environ.get("STAGE6_POLICY") or os.path.join(ROOT, "models", "stage23_late", "policy_latest.npz")
TAG = os.environ.get("STAGE6_TAG", "")   # 정책별로 결과 파일을 나눌 때(예: _21a)
LANE = {"TOP_LANE": "top", "MID_LANE": "mid", "BOT_LANE": "bot"}
TIER = {"OUTER_TURRET": 0, "INNER_TURRET": 1, "BASE_TURRET": 2}
_S = {}


def late_state(g, rm, t):
    """실제 경기 t초의 후반 상태를 g(horizon 2100)에 옮긴다."""
    L = g.late
    ms = t * 1000
    ev = rm.m["events"]
    for T in (100, 200):
        for ln in ("top", "mid", "bot"):
            g.lanes.towers[T][ln] = [float(g.lanes.p["plates_per_turret"])] * 4
        L.inhib_down_at[T] = {}
        L.nexus[T] = [float(L.p["nexus_turrets_hp"]), float(L.p["nexus_hp"])]
    for b in ev["tower"]:
        if b[0] > ms:
            continue
        T, ln = b[1], LANE.get(b[2])
        if b[3] == "TOWER_BUILDING" and b[4] in TIER and ln:
            g.lanes.towers[T][ln][TIER[b[4]]] = 0.0
        elif b[3] == "INHIBITOR_BUILDING" and ln and ms - b[0] < 300000:
            g.lanes.towers[T][ln][3] = 0.0
            L.inhib_down_at[T][ln] = b[0] / 1000
        elif b[4] == "NEXUS_TURRET" and ms - b[0] < 180000:
            L.nexus[T][0] = max(0.0, L.nexus[T][0] - L.p["nexus_turrets_hp"] / 2)
    g.lanes.first_tower = any(b[0] <= ms and b[3] == "TOWER_BUILDING" for b in ev["tower"])
    drakes = [e for e in rm.elite if e[1] == "DRAGON" and e[2] != "ELDER_DRAGON" and e[0] <= ms]
    for T in (100, 200):
        g.obj_taken["dragon"][T] = sum(1 for e in drakes if e[3] == T)
    souls = [s for s in ev.get("soul", []) if s[1] in (100, 200) and s[0] <= ms]
    L.soul = {100: False, 200: False}
    elders = [e for e in rm.elite if e[2] == "ELDER_DRAGON" and e[0] <= ms]
    for T in (100, 200):
        g.obj_taken["elder"][T] = sum(1 for e in elders if e[3] == T)
    if souls:
        L.soul[souls[0][1]] = True
        g.objectives["dragon"].update(alive=False, spawn_at=None, respawn=None)
        spawn = souls[0][0] / 1000 + 360
        for e in elders:
            spawn = e[0] / 1000 + 360
        g.objectives["elder"].update(alive=spawn <= t, spawn_at=None if spawn <= t else spawn)
    barons = [e for e in rm.elite if e[1] == "BARON_NASHOR" and e[0] <= ms]
    for T in (100, 200):
        g.obj_taken["baron"][T] = sum(1 for e in barons if e[3] == T)
    spawn = 1200 if not barons else barons[-1][0] / 1000 + 360
    g.objectives["baron"].update(alive=spawn <= t, spawn_at=None if spawn <= t else spawn)
    for name, evs, dur in (("baron", barons, 180), ("elder", elders, 150)):
        for T in (100, 200):
            last = max((e[0] / 1000 for e in evs if e[3] == T), default=None)
            L.buff_until[name][T] = last + dur if last is not None and t - last < dur else -1.0
    # 항복 판정 등 매 분 일은 다음 정각부터
    L.next_minute = (int(t // 60) + 1) * 60


def gold_state(rm, team, minute):
    d = rm.diffs(minute)["gold"] * (1 if team == 100 else -1)
    return "앞섬" if d >= 3000 else "뒤짐" if d <= -3000 else "비슷"


def baron_state(rm, minute):
    t = minute * 60000
    bar = [e[0] for e in rm.elite if e[1] == "BARON_NASHOR" and e[0] <= t]
    spawn = 1200000 if not bar else bar[-1] + 360000
    return "바론 있음" if spawn <= t else "바론 없음"


def _init():
    G = load_compact(os.path.join(ROOT, "data", "stage6_full.json.gz"))
    _S["matches"] = G
    _S["wp"] = WinProb(json.load(open(os.path.join(ROOT, "sim", "winprob35.json"), encoding="utf-8")))
    _S["pol"] = Policy.from_file(POLICY)
    _S["nodes"] = Game(seed=0).map.nodes


def _fn(seed):
    pol = _S["pol"]
    pol.rng = np.random.default_rng(seed)
    return lambda o, m, mw, ms: pol.act(o, m, mw, ms)


def rebuild(mi, team, minute, seed, cat=None, policy=True):
    rm = RealMatch(_S["matches"][mi])
    t = minute * 60
    g, bot = reconstruct(rm, team, minute, _fn(seed) if policy else None, _S["wp"], seed=seed,
                         constrain=(cat, t + 60) if cat else None, horizon=LATE_END_S)
    late_state(g, rm, t)
    g.update_intel()
    return rm, g, bot


def real_window(rm, team, minute, nodes):
    w = rm.window(team, minute, nodes)
    t0, t1 = minute * 60000, (minute + 1) * 60000
    bar = [e[0] for e in rm.elite if e[1] == "BARON_NASHOR" and e[0] <= t0]
    w["obj_live"] = w["obj_live"] or (1200000 if not bar else bar[-1] + 360000) <= t1
    return w


# ---------------------------------------------------------------------- 1. 상황
def _situations(mi):
    m = _S["matches"][mi]
    rm = RealMatch(m)
    if not rm.valid:
        return []
    nodes = _S["nodes"]
    out = []
    for team in (100, 200):
        for minute in MINUTES:
            if len(rm.frames) <= minute + 1 or m["duration"] <= (minute + 1) * 60:
                continue
            seed = mi * 1000 + team + minute
            real = label(real_window(rm, team, minute, nodes), team, nodes)
            _, g, bot = rebuild(mi, team, minute, seed)
            j = bot.c
            cs0, t0 = j.jungle_cs, g.t
            while g.t < t0 + 60 and g.ended is None:
                g.step()
            w = sim_window(g, team, t0, g.t, cs0)
            w["obj_live"] = any(g.objectives[k]["alive"] for k in ("dragon", "baron", "elder"))
            ai = label(w, team, nodes)
            a = ACTION_OF(bot)
            out.append({"mi": mi, "team": team, "minute": minute, "real": real, "ai": ai, "ai_action": a,
                        "gold": gold_state(rm, team, minute), "baron": baron_state(rm, minute),
                        "win": int((m["win100"] == 1) == (team == 100))})
    return out


def ACTION_OF(bot):
    from .agent import ACTION_NAMES
    return ACTION_NAMES[bot.cur_action] if bot.cur_action is not None else None


def situations(a):
    with Pool(initializer=_init) as pool:
        n = len(load_compact(os.path.join(ROOT, "data", "stage6_full.json.gz")))
        R = [s for r in pool.imap(_situations, range(n), chunksize=8) for s in r]
    json.dump(R, open(os.path.join(ROOT, "data", f"stage6_late_situations{TAG}.json"), "w", encoding="utf-8"))
    print(len(R), "상황")


# ---------------------------------------------------------------------- 2. 반사실
def _cf(job):
    mi, team, minute, seed, cat = job
    _, g, bot = rebuild(mi, team, minute, seed, cat=cat)
    g.run()
    win = float(g.ended == team) if g.ended is not None else _S["wp"].for_team(g, team)
    return {"mi": mi, "team": team, "minute": minute, "cat": cat or "free", "seed": seed, "win": win,
            "started": bool(bot.cstate["started"]) if cat else None}


def counterfactual(a):
    S = json.load(open(os.path.join(ROOT, "data", f"stage6_late_situations{TAG}.json"), encoding="utf-8"))
    rng = np.random.default_rng(7)
    pick = rng.choice(len(S), min(a.sample, len(S)), replace=False)
    jobs = []
    for i in pick:
        s = S[int(i)]
        for r in range(a.repeats):
            seed = 900000 + int(i) * 10 + r
            for cat in [None] + CATS:
                jobs.append((s["mi"], s["team"], s["minute"], seed, cat))
    with Pool(initializer=_init) as pool:
        R = pool.map(_cf, jobs, chunksize=16)
    json.dump(R, open(os.path.join(ROOT, "data", f"stage6_late_cf{TAG}.json"), "w", encoding="utf-8"))
    print(len(R), "반사실")


def focus(a):
    """바론이 살아 있는 상황만(골드 상태별), 범주 몇 개를 여러 번 반복해 구간을 좁힌다 → data/stage6_late_focus{TAG}.json."""
    S = json.load(open(os.path.join(ROOT, "data", f"stage6_late_situations{TAG}.json"), encoding="utf-8"))
    S = [s for s in S if s["baron"] == "바론 있음"]
    jobs = []
    for i, s in enumerate(S):
        for r in range(a.repeats):
            seed = 700000 + i * 10 + r
            for cat in (None, "objective", "lane", "farm", "recall"):
                jobs.append((s["mi"], s["team"], s["minute"], seed, cat))
    with Pool(initializer=_init) as pool:
        R = pool.map(_cf, jobs, chunksize=16)
    json.dump(R, open(os.path.join(ROOT, "data", f"stage6_late_focus{TAG}.json"), "w", encoding="utf-8"))
    by = collections.defaultdict(dict)
    for r in R:
        by[(r["mi"], r["team"], r["minute"], r["seed"])][r["cat"]] = r
    sit = {(s["mi"], s["team"], s["minute"]): s for s in S}
    lines = ["| 상황 | 범주 | 쌍 | 차이(%p) | 95% 구간 |", "|---|---|---|---|---|"]
    for gs in ("앞섬", "비슷", "뒤짐"):
        for c in ("objective", "lane", "farm", "recall"):
            # 같은 상황의 반복은 묶어서(상황 단위 평균) 구간을 잰다
            per = collections.defaultdict(list)
            for k, v in by.items():
                if c in v and "free" in v and sit[k[:3]]["gold"] == gs:
                    per[k[:3]].append(v[c]["win"] - v["free"]["win"])
            d = [np.mean(x) for x in per.values()]
            if len(d) > 10:
                m, se = np.mean(d), np.std(d, ddof=1) / math.sqrt(len(d))
                lines.append(f"| 골드 {gs} · 바론 있음 | {CAT_KO[c]} | {len(d)} | {100 * m:+.1f} | {100 * (m - 1.96 * se):+.1f}~{100 * (m + 1.96 * se):+.1f} |")
    print("\n".join(lines))
    open(os.path.join(ROOT, "data", f"stage6_late_focus{TAG}.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------- 3. 보고서
def report(a):
    S = json.load(open(os.path.join(ROOT, "data", f"stage6_late_situations{TAG}.json"), encoding="utf-8"))
    C = json.load(open(os.path.join(ROOT, "data", f"stage6_late_cf{TAG}.json"), encoding="utf-8"))
    L = ["# 6단계 후반 비교 (18~30분, %d 상황)\n" % len(S), f"정책: `{os.path.relpath(POLICY, ROOT)}`, 35분 컷 시뮬(sim/late.py).\n",
         "## 다음 1분 범주 비율 (실제 천상계 / AI)\n", "| 범주 | 실제 | AI |", "|---|---|---|"]
    n = len(S)
    for c in CATS:
        L.append(f"| {CAT_KO[c]} | {sum(s['real'] == c for s in S) / n:.0%} | {sum(s['ai'] == c for s in S) / n:.0%} |")
    L.append(f"\n같은 범주를 고른 비율: {sum(s['real'] == s['ai'] for s in S) / n:.0%}\n")
    L += ["## 상황별 오브젝트 범주 비율 (실제 / AI)\n", "| 상황 | 상황 수 | 실제 | AI |", "|---|---|---|---|"]
    for gs in ("앞섬", "비슷", "뒤짐"):
        for bs in ("바론 있음", "바론 없음"):
            sub = [s for s in S if s["gold"] == gs and s["baron"] == bs]
            if sub:
                L.append(f"| 골드 {gs} · {bs} | {len(sub)} | {sum(s['real'] == 'objective' for s in sub) / len(sub):.0%} | "
                         f"{sum(s['ai'] == 'objective' for s in sub) / len(sub):.0%} |")
    # 반사실: 같은 상황·같은 시드에서 첫 1분 범주 묶기 vs 자유
    by = collections.defaultdict(dict)
    for r in C:
        by[(r["mi"], r["team"], r["minute"], r["seed"])][r["cat"]] = r
    sit = {(s["mi"], s["team"], s["minute"]): s for s in S}
    L += ["\n## 반사실: 첫 1분을 그 범주로 묶었을 때 실제 승패(넥서스·항복, 35분은 예측) − 자유 선택\n",
          "| 범주 | 쌍 | 차이(%p) | 95% 구간 | 그 행동을 실제로 시작한 비율 |", "|---|---|---|---|---|"]
    for c in CATS:
        d = [v[c]["win"] - v["free"]["win"] for v in by.values() if c in v and "free" in v]
        st = [v[c]["started"] for v in by.values() if c in v]
        if d:
            m, se = np.mean(d), np.std(d, ddof=1) / math.sqrt(len(d))
            L.append(f"| {CAT_KO[c]} | {len(d)} | {100 * m:+.1f} | {100 * (m - 1.96 * se):+.1f}~{100 * (m + 1.96 * se):+.1f} | {np.mean(st):.0%} |")
    d = []
    for k, v in by.items():
        s = sit.get(k[:3])
        if s and s["real"] in v and "free" in v:
            d.append(v[s["real"]]["win"] - v["free"]["win"])
    if d:
        m, se = np.mean(d), np.std(d, ddof=1) / math.sqrt(len(d))
        L.append(f"\n**실제 천상계 선택을 따르면(첫 1분을 실제 범주로)**: {100 * m:+.1f}%p (95% {100 * (m - 1.96 * se):+.1f}~{100 * (m + 1.96 * se):+.1f}, {len(d)}쌍)")
    for gs in ("앞섬", "비슷", "뒤짐"):
        dd = [v["objective"]["win"] - v["free"]["win"] for k, v in by.items() if "objective" in v and "free" in v and sit.get(k[:3], {}).get("gold") == gs
              and sit.get(k[:3], {}).get("baron") == "바론 있음"]
        if len(dd) > 10:
            m, se = np.mean(dd), np.std(dd, ddof=1) / math.sqrt(len(dd))
            L.append(f"- 골드 {gs} · 바론 있음에서 오브젝트로 묶기: {100 * m:+.1f}%p (95% {100 * (m - 1.96 * se):+.1f}~{100 * (m + 1.96 * se):+.1f}, {len(dd)}쌍)")
    open(os.path.join(ROOT, "reports", f"stage6_late{TAG}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["situations", "counterfactual", "report", "focus"])
    ap.add_argument("--sample", type=int, default=1200)
    ap.add_argument("--repeats", type=int, default=1)
    a = ap.parse_args()
    os.environ.setdefault("SIM_HORIZON", str(LATE_END_S))
    {"situations": situations, "counterfactual": counterfactual, "report": report, "focus": focus}[a.cmd](a)


if __name__ == "__main__":
    main()
