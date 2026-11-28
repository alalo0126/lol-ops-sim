"""정글러 체력 검수: 1,000판 1분 프레임(3~17분) vs 규칙 봇끼리 시뮬.

    python -m sim.jungler_hp_check [--games 100] ['{"jungler.hp_regen_per_s": 0.003}']
1) 분 단위 체력 변화 평균을 (교전 관여 여부 × 캠프 2개 이상) 칸으로 나눠 비교(구매·사망·기지 근처 분 제외).
2) 기지 밖 정글러 체력 분포(중앙·0.4 미만·0.7 미만).
"""

import functools
import json
import math
from multiprocessing import Pool

import numpy as np
from .stage6 import RealMatch, load_compact
from .game import Game
F = {100: (400, 400), 200: (14400, 14400)}
def cat(fight, camps):
    return ("fight" if fight else "quiet") + ("_farm" if camps >= 2 else "_nofarm")
def real():
    out = {}
    for m in load_compact():
        rm = RealMatch(m)
        if not rm.valid: continue
        for team in (100, 200):
            j = rm.jungler(team)
            for mi in range(3, 18):
                if len(rm.frames) <= mi + 1: break
                t0, t1 = mi * 60000, (mi + 1) * 60000
                if any(t0 - 5000 < t <= t1 and pid == j for t, pid, _ in rm.buys): continue
                if any(t0 - 15000 < k[0] <= t1 and k[2] == j for k in rm.kills): continue
                a, b = rm.pf(mi, j), rm.pf(mi + 1, j)
                if min(math.dist((a["x"], a["y"]), F[team]), math.dist((b["x"], b["y"]), F[team])) < 3000: continue
                fight = any(t0 < k[0] <= t1 and (j == k[1] or j in k[3]) for k in rm.kills) or any(t0 < e[0] <= t1 and (e[4] == j or j in e[5]) for e in rm.elite)
                out.setdefault(cat(fight, (b["jcs"] - a["jcs"]) / 4), []).append(b["hp"] - a["hp"])
    return out
def sim_one(seed, params=None):
    g = Game(seed=seed)
    for path, v in (params or {}).items():
        d = g.p; ks = path.split(".")
        for k in ks[:-1]: d = d[k]
        d[ks[-1]] = v
    snap = {}
    while g.t < 1080:
        g.step()
        if g.t % 60 == 0 and g.t >= 180:
            for c in g.champs:
                if c.role == "JUNGLE":
                    n = g.map.nodes[c.node]; snap[(g.t // 60, c.pid)] = (c.hp, c.jungle_cs, (n["x"], n["y"]), c.alive(g.t), c.team)
    out = {}
    for (mi, pid), (h, cs, xy, al, team) in snap.items():
        if (mi + 1, pid) not in snap: continue
        h2, cs2, xy2, al2, _ = snap[(mi + 1, pid)]
        t0, t1 = mi * 60, (mi + 1) * 60
        if not (al and al2): continue
        if any(t0 - 5 < e["t"] <= t1 and e["type"] in ("recall", "shop") and e.get("pid") == pid for e in g.events): continue
        if any(t0 - 15 < e["t"] <= t1 and e["type"] == "kill" and e["victim"] == pid for e in g.events): continue
        if min(math.dist(xy, F[team]), math.dist(xy2, F[team])) < 3000: continue
        fight = any(t0 < e["t"] <= t1 and ((e["type"] == "kill" and (pid == e["killer"] or pid in e["assists"])) or (e["type"] == "objective" and e["pid"] == pid)) for e in g.events)
        out.setdefault(cat(fight, (cs2 - cs) / 4), []).append(h2 - h)
    return out
def show(lab, d):
    print(lab, "  ".join(f"{k} n{len(v)} {np.mean(v):+.3f}" for k, v in sorted(d.items())))


def real_dist():
    h = []
    for m in load_compact():
        rm = RealMatch(m)
        if not rm.valid:
            continue
        for team in (100, 200):
            j = rm.jungler(team)
            for mi in range(3, 18):
                if len(rm.frames) <= mi:
                    break
                a = rm.pf(mi, j)
                if a["hp"] > 0 and math.dist((a["x"], a["y"]), F[team]) >= 3000:
                    h.append(a["hp"])
    return h


def sim_dist(seed, params=None):
    g = Game(seed=seed)
    for path, v in (params or {}).items():
        d = g.p
        ks = path.split(".")
        for k in ks[:-1]:
            d = d[k]
        d[ks[-1]] = v
    h = []
    while g.t < 1080:
        g.step()
        if g.t % 60 == 0 and g.t >= 180:
            for c in g.champs:
                n = g.map.nodes[c.node]
                if c.role == "JUNGLE" and c.alive(g.t) and math.dist((n["x"], n["y"]), F[c.team]) >= 3000:
                    h.append(c.hp)
    return h


def show_dist(lab, h):
    h = np.array(h)
    print(f"{lab}: n {len(h)} 중앙 {np.median(h):.2f} 평균 {h.mean():.2f} 0.4 미만 {np.mean(h < 0.4):.0%} 0.7 미만 {np.mean(h < 0.7):.0%}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("params", nargs="?", default=None)
    ap.add_argument("--games", type=int, default=100)
    a = ap.parse_args()
    params = json.loads(a.params) if a.params else None
    show("실제", real())
    show_dist("실제", real_dist())
    with Pool(4) as p:
        parts = p.map(functools.partial(sim_one, params=params), range(a.games))
        dist = [x for r in p.map(functools.partial(sim_dist, params=params), range(a.games)) for x in r]
    m = {}
    for x in parts:
        for k, v in x.items():
            m.setdefault(k, []).extend(v)
    show("시뮬", m)
    show_dist("시뮬", dist)


if __name__ == "__main__":
    main()
