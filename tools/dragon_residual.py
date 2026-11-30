import sys, math, numpy as np, collections
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from sim.stage6 import RealMatch, load_compact
from sim.winprob import WinProb
from sim.dragon_timing import feats, PIT
wp = WinProb()
rows = []
for m in load_compact():
    rm = RealMatch(m)
    if not rm.valid: continue
    drag = sorted((e[0] / 1000, e[3]) for e in rm.elite if e[1] == "DRAGON")
    if not drag: continue
    tk, killer = drag[0]
    for mi in range(5, 15):
        if mi * 60 >= tk or len(rm.frames) <= mi: break
        P = {pid: {"team": rm.team_of[pid], "role": rm.role_of[pid], **{k: rm.pf(mi, pid)[k] for k in ("x", "y", "hp")}, "alive": rm.pf(mi, pid)["hp"] > 0, "gold": rm.pf(mi, pid)["total_gold"]} for pid in rm.team_of}
        pb = wp.blue_from_diffs(rm.diffs(mi), mi * 60)
        for T in (100, 200):
            r = feats(P, T, mi)
            if r["my_jg_dist"] >= 5000: continue
            phi = pb if T == 100 else 1 - pb
            win = m["win100"] if T == 100 else 1 - m["win100"]
            r.update(take=int(killer == T and tk <= (mi + 1) * 60), opp_take=int(killer != T and tk <= (mi + 1) * 60), res=win - phi)
            rows.append(r)
def boot(x, n=2000):
    x = np.array(x); rng = np.random.default_rng(0)
    b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
for lab, f in [("골드 −1,000 이하", lambda r: r["gold_diff"] <= -1000), ("−1,000~+1,000", lambda r: -1000 < r["gold_diff"] < 1000), ("+1,000 이상", lambda r: r["gold_diff"] >= 1000)]:
    R = [r for r in rows if f(r)]
    t = [r["res"] for r in R if r["take"]]; nt = [r["res"] for r in R if not r["take"] and not r["opp_take"]]; ot = [r["res"] for r in R if r["opp_take"]]
    print(lab, "n", len(R), "take %.0f%% opp-take %.0f%%" % (100 * len(t) / len(R), 100 * len(ot) / len(R)),
          "res took %+.3f (%+.3f~%+.3f)" % boot(t), "neither %+.3f (%+.3f~%+.3f)" % boot(nt), "opp took %+.3f" % np.mean(ot))
