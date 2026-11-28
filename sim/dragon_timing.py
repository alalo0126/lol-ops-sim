"""첫 용을 언제·어떤 상태에서 치나: 실제 1,000판(1분 프레임) vs 시뮬(학습 정글러 vs 규칙 봇).

    python -m sim.dragon_timing --policy models/stage21_a/policy_latest.npz --games 300
첫 용이 살아 있는 5~14분의 분 시작 프레임마다 팀 관점 상태를 만들고, 다음 1분 안에 그 팀이 첫 용을 잡았는지 본다.
상태: 상대 바텀 듀오(원딜·서폿) 살아 있는 수·기지 근처 수·평균 체력, 우리 바텀 듀오 같은 값, 두 정글러의 둥지 거리, 팀 골드 차, 살아 있는 인원 차.
"""
import argparse, gzip, json, math, os
from multiprocessing import Pool
import numpy as np
from .data import ROOT

PIT = (9861, 4447)
FOUNT = {100: (400, 400), 200: (14400, 14400)}
BOT = ("BOTTOM", "UTILITY")


def feats(P, team, t):
    """P: {pid: dict(team, role, x, y, hp, alive, gold)} → 팀 관점 특징."""
    me = [p for p in P.values() if p["team"] == team]
    op = [p for p in P.values() if p["team"] != team]
    def duo(side):
        d = [p for p in side if p["role"] in BOT]
        alive = [p for p in d if p["alive"]]
        base = [p for p in alive if math.dist((p["x"], p["y"]), FOUNT[p["team"]]) < 4500]
        return len(alive), len(base), float(np.mean([p["hp"] for p in alive])) if alive else 0.0
    jm = next(p for p in me if p["role"] == "JUNGLE")
    jo = next(p for p in op if p["role"] == "JUNGLE")
    jd = lambda j: math.dist((j["x"], j["y"]), PIT) if j["alive"] else 15000.0
    ma, mb, mh = duo(me)
    oa, ob, oh = duo(op)
    return {"t": t, "op_bot_alive": oa, "op_bot_base": ob, "op_bot_hp": oh, "my_bot_alive": ma, "my_bot_base": mb, "my_bot_hp": mh,
            "my_jg_dist": jd(jm), "op_jg_dist": jd(jo), "my_jg_hp": jm["hp"] if jm["alive"] else 0.0,
            "gold_diff": sum(p["gold"] for p in me) - sum(p["gold"] for p in op),
            "alive_diff": sum(p["alive"] for p in me) - sum(p["alive"] for p in op)}


def real_rows():
    from .stage6 import RealMatch, load_compact
    rows = []
    for m in load_compact():
        rm = RealMatch(m)
        if not rm.valid:
            continue
        drag = sorted((e[0] / 1000, e[3]) for e in rm.elite if e[1] == "DRAGON")
        if not drag:
            continue
        t_kill, killer = drag[0]
        for mi in range(5, 15):
            if mi * 60 >= t_kill or len(rm.frames) <= mi:
                break
            P = {}
            for pid in rm.team_of:
                f = rm.pf(mi, pid)
                P[pid] = {"team": rm.team_of[pid], "role": rm.role_of[pid], "x": f["x"], "y": f["y"], "hp": f["hp"],
                          "alive": f["hp"] > 0, "gold": f["total_gold"]}
            for team in (100, 200):
                r = feats(P, team, mi)
                r["take"] = int(killer == team and t_kill <= (mi + 1) * 60)
                rows.append(r)
    return rows


_POL = None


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
    while g.t < 900:
        g.step()
    kills = sorted((e["t"], e["team"]) for e in g.events if e["type"] == "objective" and e["name"] == "dragon")
    if not kills:
        return []
    t_kill, killer = kills[0]
    fr = {f["t"] // 60: f for f in g.frames}
    rows = []
    for mi in range(5, 15):
        if mi * 60 >= t_kill or mi not in fr:
            break
        P = {pid: {"team": q["team"], "role": q["role"], "x": q["xy"][0], "y": q["xy"][1], "hp": q["hp"] if q["alive"] else 0.0,
                   "alive": q["alive"], "gold": q["gold"]} for pid, q in fr[mi]["p"].items()}
        for T in (100, 200):
            if P and any(p["x"] is None for p in P.values()):
                for p in P.values():
                    if p["x"] is None:
                        p["x"], p["y"] = FOUNT[p["team"]]
            r = feats(P, T, mi)
            r["take"] = int(killer == T and t_kill <= (mi + 1) * 60)
            r["who"] = "ai" if (_POL and T == team) else "rule"
            rows.append(r)
    return rows


def _init(p):
    global _POL
    _POL = p


def table(rows, lab):
    """다음 1분 첫 용 처치 비율을 상태 칸별로."""
    out = [f"### {lab} (팀-분 {len(rows)}개, 다음 1분 첫 용 처치 {np.mean([r['take'] for r in rows]):.1%})", "",
           "| 상태 | 팀-분 | 처치 비율 |", "|---|---|---|"]
    cells = [
        ("상대 바텀 둘 다 살아 있고 라인에", lambda r: r["op_bot_alive"] == 2 and r["op_bot_base"] == 0),
        ("상대 바텀 1명 이상 죽었거나 기지", lambda r: r["op_bot_alive"] < 2 or r["op_bot_base"] > 0),
        ("상대 정글러 둥지 5,000 안", lambda r: r["op_jg_dist"] < 5000),
        ("상대 정글러 둥지 5,000 밖(또는 죽음)", lambda r: r["op_jg_dist"] >= 5000),
        ("우리 정글러 둥지 5,000 안", lambda r: r["my_jg_dist"] < 5000),
        ("살아 있는 인원 우리가 많음", lambda r: r["alive_diff"] > 0),
        ("살아 있는 인원 같음", lambda r: r["alive_diff"] == 0),
        ("팀 골드 +1,000 이상", lambda r: r["gold_diff"] >= 1000),
        ("팀 골드 −1,000 이하", lambda r: r["gold_diff"] <= -1000),
        ("5~6분", lambda r: r["t"] <= 6),
        ("7~8분", lambda r: 7 <= r["t"] <= 8),
        ("9분 이후", lambda r: r["t"] >= 9),
    ]
    for name, f in cells:
        s = [r["take"] for r in rows if f(r)]
        if s:
            out.append(f"| {name} | {len(s)} | {np.mean(s):.1%} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=os.path.join(ROOT, "models", "stage21_a", "policy_latest.npz"))
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "dragon_timing.md"))
    a = ap.parse_args()
    real = real_rows()
    with Pool(4, initializer=_init, initargs=(None,)) as p:
        rule = [r for x in p.map(_sim, range(a.games)) for r in x]
    with Pool(4, initializer=_init, initargs=(a.policy,)) as p:
        sim = [r for x in p.map(_sim, range(a.games)) for r in x]
    lines = ["# 첫 용 처치 시점과 상태", "", f"정책: `{os.path.relpath(a.policy, ROOT)}`", ""]
    lines += table(real, "실제 1,000판") + [""]
    lines += table(rule, "규칙 봇끼리") + [""]
    lines += table([r for r in sim if r["who"] == "ai"], "학습 정글러 팀") + [""]
    lines += table([r for r in sim if r["who"] == "rule"], "학습 정글러의 상대(규칙 봇) 팀") + [""]
    open(a.out, "w").write("\n".join(lines) + "\n")
    json.dump({"real": real, "rule": rule, "sim": sim}, open(os.path.join(ROOT, "data", "dragon_timing.json"), "w"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
