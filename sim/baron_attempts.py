"""바론 시도의 실제 위험: 천상계 리플레이 1초 동선(26.21, 경기 끝까지) vs 시뮬(35분 컷).

    python3 -m sim.baron_attempts [--root data] [--games 400] [--policy models/stage23_late/policy_latest.npz]
        → reports/baron_attempts.md, data/baron_attempts.json

시도 = 바론이 살아 있을 때 정글러가 바론 둥지 900 안에 5초 넘게 연속으로 머문 구간(15초 넘게 벗어나면 끝).
실제와 시뮬에 같은 정의를 쓴다(시뮬은 노드 사이 보간 좌표 Game.xy).
결과 창 = 시작 10초 전 ~ 구간 끝 30초 뒤:
- 가져감: 우리 팀 바론 처치 / 뺏김: 상대 팀 바론 처치(스틸·다툼 패배) / 없음
- 우리·상대 사망 수, 정글러 사망.
골드 상태는 시작 시각 팀 총골드 차(±3,000, 실제는 분 프레임 사이 직선 보간).
"""
import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from .data import ROOT

PIT = (5007, 10471)
R_PIT = 900
MIN_IN = 5
GAP = 15
PRE, POST = 10, 30
LEAD = 3000
BARON_FIRST, BARON_RE = 1200, 360
STATES = ("ahead", "even", "behind")
STATE_KO = {"ahead": "앞섬(+3천↑)", "even": "비슷(±3천)", "behind": "뒤짐(−3천↓)"}


def state_of(diff):
    return "ahead" if diff >= LEAD else "behind" if diff <= -LEAD else "even"


def alive_intervals(kills, end):
    """바론 처치 시각들 → 살아 있던 [생성, 처치) 구간."""
    t, out = BARON_FIRST, []
    for k in sorted(kills):
        out.append((t, k))
        t = k + BARON_RE
    if t < end:
        out.append((t, end))
    return out


def episodes(track, alive):
    """track {초: (x, y)} → [(시작, 끝)] 둥지 900 안 구간(바론 살아 있을 때만)."""
    eps = []
    for a, b in alive:
        cur, last_in, run = None, None, 0
        for t in range(int(a), int(b)):
            p = track.get(t)
            inside = p is not None and math.dist(p, PIT) <= R_PIT
            if inside:
                if cur is None:
                    cur = t
                last_in = t
            elif cur is not None and t - last_in > GAP:
                if last_in - cur + 1 >= MIN_IN:
                    eps.append((cur, last_in))
                cur = None
        if cur is not None and last_in - cur + 1 >= MIN_IN:
            eps.append((cur, last_in))
    return eps


def attempts(team, track, foe_track, alive, baron_kills, deaths, gold_diff, jg_pid):
    """baron_kills [(t, team)], deaths [(t, victim_team, victim_pid)], gold_diff(t) = 이 팀 − 상대."""
    out = []
    for s, e in episodes(track, alive):
        lo, hi = s - PRE, e + POST
        took = any(lo <= t <= hi and tm == team for t, tm in baron_kills)
        lost = any(lo <= t <= hi and tm != team for t, tm in baron_kills)
        own = sum(1 for t, tm, _ in deaths if lo <= t <= hi and tm == team)
        foe = sum(1 for t, tm, _ in deaths if lo <= t <= hi and tm != team)
        jdead = any(lo <= t <= hi and pid == jg_pid for t, _, pid in deaths)
        near = any(foe_track.get(t) is not None and math.dist(foe_track[t], PIT) <= 2000 for t in range(s, e + 1))
        # 먼저 들어감 = 시작 전 30초 동안 적 정글러가 둥지 900 안에 없었음(적이 치는 바론을 막으러 온 것과 구별)
        first = not any(foe_track.get(t) is not None and math.dist(foe_track[t], PIT) <= R_PIT for t in range(s - 30, s + 1))
        out.append({"t": s, "len": e - s + 1, "state": state_of(gold_diff(s)), "diff": round(gold_diff(s)),
                    "took": took, "lost": lost, "own_deaths": own, "foe_deaths": foe, "jg_dead": jdead, "foe_jg_near": near, "first": first})
    return out


def alive_seconds(alive, track):
    return sum(1 for a, b in alive for t in range(int(a), int(b)) if t in track)


# ---------- 실제 ----------

def load_track(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("valid", "1") == "1":
                out[int(float(r["time"]))] = (float(r["x"]), float(r["y"]))
    return out


def real_game(raw_path, tracks_dir):
    d = json.load(open(raw_path, encoding="utf-8"))
    mid = os.path.basename(raw_path)[:-5]
    info, frames = d["detail"]["info"], d["timeline"]["info"]["frames"]
    end = info["gameDuration"]
    parts = info["participants"]
    team_of = {p["participantId"]: p["teamId"] for p in parts}
    jg = {p["teamId"]: p for p in parts if p.get("teamPosition") == "JUNGLE"}
    if len(jg) != 2 or end < BARON_FIRST + 60:
        return None
    tracks = {}
    for T, p in jg.items():
        path = os.path.join(tracks_dir, f"{mid}_{p['championName']}.csv")
        if not os.path.exists(path):
            return None
        tracks[T] = load_track(path)
        if max(tracks[T], default=0) < end - 60:   # 20분까지만 기록된 경기는 뺀다
            return None
    # 죽어 있는 동안 카메라는 죽은 자리에 남는다 → 그 초를 지운다(시뮬 Game.xy도 죽으면 None). players.csv 5초 is_dead
    pp = os.path.join(tracks_dir, f"{mid}_players.csv")
    if not os.path.exists(pp):
        return None
    side = {"ORDER": 100, "CHAOS": 200}
    with open(pp, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["position"] == "JUNGLE" and r["is_dead"] == "1":
                t0 = int(float(r["time"]))
                for t in range(t0 - 2, t0 + 3):
                    tracks[side[r["team"]]].pop(t, None)
    ev = [e for fr in frames for e in fr["events"]]
    kills = [(e["timestamp"] / 1000, e["killerTeamId"]) for e in ev if e["type"] == "ELITE_MONSTER_KILL" and e["monsterType"] == "BARON_NASHOR"]
    deaths = [(e["timestamp"] / 1000, team_of[e["victimId"]], e["victimId"]) for e in ev if e["type"] == "CHAMPION_KILL"]
    tg = np.array([[sum(fr["participantFrames"][str(p["participantId"])]["totalGold"] for p in parts if p["teamId"] == T)
                    for T in (100, 200)] for fr in frames], float)
    ts = np.array([fr["timestamp"] / 1000 for fr in frames])

    def gd(T):
        return lambda t: float(np.interp(t, ts, tg[:, 0] - tg[:, 1])) * (1 if T == 100 else -1)

    alive = alive_intervals([k for k, _ in kills], end)
    win = {p["teamId"]: p["win"] for p in parts}
    out = []
    for T in (100, 200):
        A = attempts(T, tracks[T], tracks[300 - T], alive, kills, deaths, gd(T), jg[T]["participantId"])
        secs = defaultdict(int)
        for a, b in alive:
            for t in range(int(a), int(b)):
                if t in tracks[T]:
                    secs[state_of(gd(T)(t))] += 1
        for x in A:
            x["win"] = bool(win[T])
            x["match"] = mid
        out.append({"match": mid, "team": T, "attempts": A, "alive_s": dict(secs), "win": bool(win[T])})
    return out


def real_all(root):
    res = []
    for p in sorted(glob.glob(os.path.join(root, "replay_raw", "*.json"))):
        r = real_game(p, os.path.join(root, "replay_tracks"))
        if r:
            res += r
    return res


# ---------- 시뮬 ----------

_P = None


def _init(path):
    global _P
    from .ppo import Policy
    _P = Policy.from_file(path) if path else None


def sim_game(seed):
    from .agent import AgentJungler
    from .game import Game
    from .rollout import winprob
    agent_team = 100 if seed % 2 == 0 else 200
    override = None
    if _P is not None:
        wp = winprob()
        override = {agent_team: lambda g, c: AgentJungler(g, c, lambda o, m, mw, ms: _P.act(o, m, mw, ms, greedy=False), wp)}
    g = Game(seed=seed, jungler_override=override, horizon=2100)
    jg = {c.team: c for c in g.champs if c.role == "JUNGLE"}
    tracks = {100: {}, 200: {}}
    gold = []
    g.record_frame()
    while g.t < g.horizon and g.ended is None:
        g.step()
        for T, c in jg.items():
            p = g.xy(c)
            if p is not None:
                tracks[T][g.t] = p
        if g.t % 10 == 0:
            gold.append((g.t, sum(c.total_gold for c in g.champs if c.team == 100) - sum(c.total_gold for c in g.champs if c.team == 200)))
    end = g.t
    kills = [(e["t"], e["team"]) for e in g.events if e["type"] == "objective" and e["name"] == "baron"]
    team_of = {c.pid: c.team for c in g.champs}
    deaths = [(e["t"], team_of[e["victim"]], e["victim"]) for e in g.events if e["type"] == "kill"]
    gt = np.array([t for t, _ in gold], float)
    gv = np.array([v for _, v in gold], float)

    def gd(T):
        return lambda t: float(np.interp(t, gt, gv)) * (1 if T == 100 else -1)

    alive = alive_intervals([k for k, _ in kills], end)
    out = []
    for T in (100, 200):
        won = (g.ended == T) if g.ended is not None else None
        A = attempts(T, tracks[T], tracks[300 - T], alive, kills, deaths, gd(T), jg[T].pid)
        secs = defaultdict(int)
        for a, b in alive:
            for t in range(int(a), int(b)):
                if t in tracks[T]:
                    secs[state_of(gd(T)(t))] += 1
        for x in A:
            x["win"] = won
        out.append({"seed": seed, "team": T, "agent": _P is not None and T == agent_team, "attempts": A, "alive_s": dict(secs), "win": won})
    return out


def sim_all(policy, games, seed0):
    with Pool(initializer=_init, initargs=(policy,)) as pool:
        return [x for r in pool.map(sim_game, range(seed0, seed0 + games)) for x in r]


# ---------- 표 ----------

def wilson(k, n):
    if n == 0:
        return (float("nan"),) * 3
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def table(rows, label, first=True):
    L = [f"### {label}", "",
         "| 골드 상태 | 시도 | 바론 산 1분당 시도 | 가져감 | 뺏김 | 우리 사망/시도 | 상대 사망/시도 | 정글러 사망 | 적 정글러 2,000 안 | 시도 팀 승률 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for st in STATES:
        A = [a for r in rows for a in r["attempts"] if a["state"] == st and (first is None or a.get("first", True) == first)]
        secs = sum(r["alive_s"].get(st, 0) for r in rows)
        n = len(A)
        if n == 0:
            L.append(f"| {STATE_KO[st]} | 0 | 0 | - | - | - | - | - | - | - |")
            continue
        f = lambda key: wilson(sum(a[key] for a in A), n)
        tk, ls, jd, nr = f("took"), f("lost"), f("jg_dead"), f("foe_jg_near")
        ws = [a["win"] for a in A if a["win"] is not None]
        wr = wilson(sum(ws), len(ws)) if ws else (float("nan"),) * 3
        pc = lambda v: f"{v[0] * 100:.0f}% ({v[1] * 100:.0f}~{v[2] * 100:.0f})"
        L.append(f"| {STATE_KO[st]} | {n} | {n / max(secs, 1) * 60:.2f} | {pc(tk)} | {pc(ls)} | "
                 f"{np.mean([a['own_deaths'] for a in A]):.2f} | {np.mean([a['foe_deaths'] for a in A]):.2f} | {pc(jd)} | {pc(nr)} | {pc(wr)} |")
    L.append("")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "data"))
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--policy", default=os.path.join(ROOT, "models", "stage23_late", "policy_latest.npz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "baron_attempts.md"))
    a = ap.parse_args()
    os.environ["SIM_HORIZON"] = "2100"
    real = real_all(a.root)
    rule = sim_all(None, a.games, a.seed0)
    pol = sim_all(a.policy, a.games, a.seed0)
    json.dump({"real": real, "rule": rule, "policy": pol}, open(os.path.join(ROOT, "data", "baron_attempts.json"), "w"), ensure_ascii=False)
    n_real = len({r["match"] for r in real})
    L = [f"# 바론 시도의 실제 위험 (리플레이 {n_real}판 vs 시뮬 {a.games}판)", "", __doc__.split("\n\n", 2)[2].strip(), "",
         "괄호는 95% 구간(윌슨). 시뮬 승률은 35분 전에 끝난 경기만.", ""]
    L += ["## 먼저 들어간 시도(시작 전 30초 적 정글러가 둥지에 없음)", ""]
    L += table(real, f"실제 천상계 (26.21, 양 팀 정글러, {n_real}판)")
    L += table(rule, "시뮬: 규칙 봇끼리 (양 팀)")
    L += table([r for r in pol if r["agent"]], "시뮬: 학습 정글러 stage23_late 쪽")
    L += table([r for r in pol if not r["agent"]], "시뮬: 그 상대 규칙 봇 쪽")
    L += ["## 적이 먼저 와 있던 둥지에 들어간 경우(막으러 감)", ""]
    L += table(real, "실제 천상계", first=False)
    L += table(rule, "시뮬: 규칙 봇끼리", first=False)
    L += table([r for r in pol if r["agent"]], "시뮬: 학습 정글러 쪽", first=False)
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
