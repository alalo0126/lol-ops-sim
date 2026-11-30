"""오브젝트 처치의 위험·시점: 실제 1,000판(타임라인) vs 시뮬(학습 정글러 vs 규칙 봇).

    python -m sim.objective_risk --policy models/stage20_a/policy_latest.npz --games 200
사건마다: 생성 뒤 지연, 처치 인원, ±30초 둥지 3,000 안 사망(처치 팀/상대 팀). 0~20분.
"""
import argparse, collections, gzip, json, math, os
from multiprocessing import Pool
import numpy as np
from .data import ROOT, Rules
from . import objective_check as OC

PIT = {"dragon": (9866, 4414), "grubs": (5007, 10471), "herald": (5007, 10471)}
NAME = {"DRAGON": "dragon", "HORDE": "grubs", "RIFTHERALD": "herald"}


def real_rows():
    rules = Rules()
    o = rules.objectives
    rows = []
    for m in json.load(gzip.open(os.path.join(ROOT, "data", "stage6_compact.json.gz"))):
        team_of = {p[0]: p[1] for p in m["parts"]}
        kills = m["events"]["kill"]
        prev = None
        for e in m["events"]["elite"]:
            nm = NAME.get(e[1])
            t = e[0] / 1000
            if nm is None or t >= 1200:
                continue
            T = e[3]
            if nm == "dragon":
                sp = prev + o["drake"]["respawn_s"] if prev else o["drake"]["first_spawn_s"]
                prev = t
            else:
                sp = {"grubs": o["voidgrubs"]["spawn_s"], "herald": o["rift_herald"]["spawn_s"]}[nm]
            px, py = PIT[nm]
            near = [k for k in kills if abs(k[0] / 1000 - t) <= 30 and math.hypot(k[4] - px, k[5] - py) < 3000]
            rows.append({"type": nm, "team": T, "first_dragon": nm == "dragon" and sp == o["drake"]["first_spawn_s"],
                         "delay": t - sp, "people": 1 + len(e[5]),
                         "deaths_own": sum(1 for k in near if team_of.get(k[2]) == T),
                         "deaths_opp": sum(1 for k in near if team_of.get(k[2]) not in (None, T))})
    return rows


def _sim(seed):
    out = OC._sim_one(seed)
    ai_team = 100 if seed % 2 == 0 else 200
    for r in out["events"]:
        pass
    return {"events": out["events"], "ai_team": ai_team}


def _sim_rows(seed):
    from .agent import AgentJungler
    from .ppo import Policy
    from .winprob import WinProb
    from .game import Game
    team = 100 if seed % 2 == 0 else 200
    pol = Policy.from_file(OC._POLICY)
    pol.rng = np.random.default_rng(seed)
    g = Game(seed=seed, jungler_override={team: lambda g, c: AgentJungler(g, c, lambda o, m, mw, ms: pol.act(o, m, mw, ms), WinProb())})
    while g.t < 1230:
        g.step()
    rows = OC.event_rows(g, g.rules)
    ev = [e for e in g.events if e["type"] == "objective" and e["t"] < 1200]
    for r, e in zip(rows, ev):
        r["who"] = "ai" if e["team"] == team else "rule"
    return rows


def summ(rows, label):
    out = []
    for nm in ("dragon", "grubs", "herald"):
        R = [r for r in rows if r["type"] == nm]
        if not R:
            continue
        fd = [r["delay"] for r in R if r.get("first_dragon")]
        out.append(f"| {label} | {nm} | {len(R)} | {np.median([r['delay'] for r in R]):.0f} | "
                   f"{(np.median(fd) if fd else float('nan')):.0f} | {np.mean([r['people'] for r in R]):.2f} | "
                   f"{np.mean([r['deaths_own'] for r in R]):.2f} | {np.mean([r['deaths_opp'] for r in R]):.2f} | "
                   f"{np.mean([r['deaths_own'] > 0 for r in R]):.0%} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=os.path.join(ROOT, "models", "stage20_a", "policy_latest.npz"))
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    real = real_rows()
    n_real = 1000
    with Pool(a.workers, initializer=OC._init, initargs=(a.policy,)) as p:
        sim = [r for part in p.map(_sim_rows, range(a.games)) for r in part]
    hdr = ["| 쪽 | 종류 | 건수 | 생성 뒤 지연 중앙(초) | 첫 용 지연 중앙 | 인원 | ±30초 처치 팀 사망 | 상대 사망 | 처치 팀 1명↑ 사망 |",
           "|---|---|---|---|---|---|---|---|---|"]
    lines = hdr + summ(real, "실제") + summ([r for r in sim if r["who"] == "ai"], "학습") + summ([r for r in sim if r["who"] == "rule"], "규칙 봇")
    per = lambda R, n: {nm: round(sum(r["type"] == nm for r in R) / n, 2) for nm in ("dragon", "grubs", "herald")}
    lines.append("")
    lines.append(f"판당(한 팀) 처치: 실제 {per(real, 2 * n_real)}, 학습 {per([r for r in sim if r['who']=='ai'], a.games)}, 규칙 봇 {per([r for r in sim if r['who']=='rule'], a.games)}")
    txt = "\n".join(lines)
    print(txt)
    json.dump({"real": real, "sim": sim}, open(os.path.join(ROOT, "data", "objective_risk.json"), "w"))


if __name__ == "__main__":
    main()
