"""용 교환: 한 팀이 용을 잡을 때(0~20분) 앞뒤 45초 안에 다른 팀이 포탑·킬로 무엇을 챙겼나. 실제 1,000판 vs 시뮬.

    python -m sim.dragon_trade --policy models/stage21_a/policy_latest.npz --games 300
"""
import argparse, os
from multiprocessing import Pool
import numpy as np
from .data import ROOT

W = 45


def real_rows():
    from .stage6 import RealMatch, load_compact
    rows = []
    for m in load_compact():
        rm = RealMatch(m)
        if not rm.valid:
            continue
        towers = [(e[0] / 1000, 300 - e[1]) for e in m["events"]["tower"]]      # 기록 팀 = 부서진 포탑 팀 → 깬 팀
        kills = [(k[0] / 1000, rm.team_of.get(k[1]), rm.team_of.get(k[2])) for k in rm.kills]
        for e in rm.elite:
            if e[1] != "DRAGON" or e[0] >= 1200000:
                continue
            t, D = e[0] / 1000, e[3]
            rows.append(row(t, D, towers, kills))
    return rows


def row(t, D, towers, kills):
    N = 300 - D
    tw = lambda T: sum(1 for x, a in towers if abs(x - t) <= W and a == T)
    kl = lambda T: sum(1 for x, k, v in kills if abs(x - t) <= W and k == T and v is not None and v != T)
    return {"t": t, "tower_N": tw(N), "tower_D": tw(D), "kill_N": kl(N), "kill_D": kl(D)}


_POL = None


def _init(p):
    global _POL
    _POL = p


def _sim(seed):
    from .agent import AgentJungler
    from .ppo import Policy
    from .winprob import WinProb
    from .game import Game
    team = 100 if seed % 2 == 0 else 200
    override = None
    if _POL:
        pol = Policy.from_file(_POL)
        pol.rng = np.random.default_rng(seed)
        override = {team: lambda g, c: AgentJungler(g, c, lambda o, m, mw, ms: pol.act(o, m, mw, ms), WinProb())}
    g = Game(seed=seed, jungler_override=override)
    while g.t < 1200 + W:
        g.step()
    team_of = {c.pid: c.team for c in g.champs}
    towers = [(e["t"], e["team"]) for e in g.events if e["type"] == "tower"]
    kills = [(e["t"], team_of[e["killer"]] if e["killer"] in team_of else None, team_of[e["victim"]]) for e in g.events if e["type"] == "kill"]
    out = []
    for e in g.events:
        if e["type"] == "objective" and e["name"] == "dragon" and e["t"] < 1200:
            r = row(e["t"], e["team"], towers, kills)
            r["who"] = ("ai" if e["team"] == team else "rule") if _POL else "rule"
            out.append(r)
    return out


def summ(R, lab):
    if not R:
        return f"| {lab} | 0 | | | | | |"
    return (f"| {lab} | {len(R)} | {np.mean([r['tower_N'] > 0 for r in R]):.0%} | {np.mean([r['tower_N'] for r in R]):.2f} / {np.mean([r['tower_D'] for r in R]):.2f} | "
            f"{np.mean([r['kill_N'] for r in R]):.2f} / {np.mean([r['kill_D'] for r in R]):.2f} | {np.mean([r['tower_N'] > 0 and r['kill_D'] == 0 for r in R]):.0%} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=os.path.join(ROOT, "models", "stage21_a", "policy_latest.npz"))
    ap.add_argument("--games", type=int, default=300)
    a = ap.parse_args()
    real = real_rows()
    with Pool(4, initializer=_init, initargs=(None,)) as p:
        rr = [r for x in p.map(_sim, range(a.games)) for r in x]
    with Pool(4, initializer=_init, initargs=(a.policy,)) as p:
        sm = [r for x in p.map(_sim, range(a.games)) for r in x]
    print(f"용 처치 앞뒤 {W}초. N = 용을 내준 팀, D = 용을 잡은 팀.\n")
    print("| 쪽 | 용 | 내준 팀이 포탑 깬 비율 | 포탑 N / D | 킬 N / D | 내준 팀만 포탑(킬 없이) |")
    print("|---|---|---|---|---|---|")
    for R, lab in ((real, "실제 1,000판"), (rr, "규칙 봇끼리"), ([r for r in sm if r["who"] == "ai"], "학습 정글러 팀이 잡음"),
                   ([r for r in sm if r["who"] == "rule"], "규칙 봇 팀이 잡음(학습 쪽이 내줌)")):
        print(summ(R, lab))
    for lab, f in (("14분 전", lambda r: r["t"] < 840), ("14분 후", lambda r: r["t"] >= 840)):
        print(f"\n{lab}")
        print(summ([r for r in real if f(r)], "실제"))
        print(summ([r for r in rr if f(r)], "규칙 봇끼리"))
        print(summ([r for r in sm if f(r) and r["who"] == "ai"], "학습 팀이 잡음"))


if __name__ == "__main__":
    main()
