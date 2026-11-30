"""바론 시작 순간(bots.py big_start 기록) 기준 시뮬 진단: 시작 때 모인 인원·막으러 온 인원·둥지 교전 여부와 결과.
학습 정글러 vs 규칙 봇.  python -m sim.baron_start_check"""
import os, sys, numpy as np
os.environ["SIM_HORIZON"]="2100"
from multiprocessing import Pool
from sim.ppo import Policy
P=None
def init(p):
    global P; P=Policy.from_file(p) if p else None
def run(seed):
    from sim.agent import AgentJungler
    from sim.game import Game
    from sim.rollout import winprob
    at=100 if seed%2==0 else 200
    ov=None
    if P is not None:
        wp=winprob(); ov={at: lambda g,c: AgentJungler(g,c,lambda o,m,mw,ms: P.act(o,m,mw,ms,greedy=False),wp)}
    g=Game(seed=seed,jungler_override=ov,horizon=2100)
    while g.t<g.horizon and g.ended is None: g.step()
    out=[]
    for e in g.events:
        if e["type"]=="big_start" and e["name"]=="baron":
            if P is not None and e["team"]!=at: continue
            t0,t1=e["t"],e["t"]+e["dur"]+5
            took=any(x["type"]=="objective" and x["name"]=="baron" and t0<=x["t"]<=t1+30 and x["team"]==e["team"] for x in g.events)
            lost=any(x["type"]=="objective" and x["name"]=="baron" and t0<=x["t"]<=t1+30 and x["team"]!=e["team"] for x in g.events)
            gf=[x for x in g.events if x["type"]=="group_fight" and x["node"]=="baron_pit" and t0<=x["t"]<=t1]
            st=g.late.state(e["team"]) if False else None
            out.append(dict(e, took=took, lost=lost, gf=len(gf)))
    return out
if __name__=="__main__":
    for nm,p in (("AI","models/stage25_late/policy_latest.npz"),("rule",None)):
        with Pool(initializer=init,initargs=(p,)) as pool:
            R=[x for r in pool.map(run, range(int(sys.argv[1]) if len(sys.argv) > 1 else 400)) for x in r]
        f=lambda k: np.mean([r[k] for r in R])
        print(nm, len(R), "took %.2f lost %.2f dur %.0f helpers %.2f seen %.2f resp %.2f foes_alive %.2f gf %.2f"%(f("took"),f("lost"),f("dur"),f("helpers"),f("seen"),f("resp"),f("foes_alive"),f("gf")))
        for fa in (5,4,3):
            S=[r for r in R if (r["foes_alive"]==fa if fa>3 else r["foes_alive"]<=3)]
            if S: print("  foes_alive",fa, len(S), "took %.2f resp %.2f gf %.2f dur %.0f"%(np.mean([r["took"] for r in S]),np.mean([r["resp"] for r in S]),np.mean([r["gf"] for r in S]),np.mean([r["dur"] for r in S])))
