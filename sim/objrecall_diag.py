"""학습 정글러가 오브젝트를 많이 고르고 귀환을 적게 하는 장면 진단.

    STAGE6_POLICY=models/stage20_a/policy_latest.npz python -m sim.objrecall_diag --n 1200
실제 상황(data/stage6_situations.json)에서 고른 표본을 1분 돌리며 고른 행동·체력·남은 골드·시뮬 오브젝트 상태를 기록한다.
"""
import argparse, collections, json, os, random
from multiprocessing import Pool
import numpy as np
from .data import ROOT
from .agent import ACTION_NAMES
from .stage6 import RealMatch, label, reconstruct, sim_window
from . import compare as C

def _one(row):
    m = C._S["matches"][row["mi"]]
    rm = RealMatch(m)
    team, minute = row["team"], row["minute"]
    seed = row["mi"] * 1000 + team + minute
    acts = []
    base = C._fn(seed)
    holder = {}
    def fn(o, mk, mw, ms):
        a, w, s, rec = base(o, mk, mw, ms)
        g = holder.get("g")
        if g is not None:
            j = holder["j"]
            acts.append((round(g.t), ACTION_NAMES[a], round(j.hp, 2), int(j.unspent)))
        return a, w, s, rec
    g, bot = reconstruct(rm, team, minute, fn, C._S["wp"], seed=seed)
    j = bot.c
    holder["g"], holder["j"] = g, j
    obj0 = {k: bool(v["alive"]) for k, v in g.objectives.items()}
    hp0, un0 = j.hp, j.unspent
    cs0, t0 = j.jungle_cs, g.t
    while g.t < t0 + 60:
        g.step()
    w = sim_window(g, team, t0, g.t, cs0)
    w["obj_live"] = any(rm.objective_live(k, t0 * 1000, (t0 + 60) * 1000) for k in ("dragon", "grubs", "herald"))
    lab = label(w, team, g.map.nodes)
    return {"mi": row["mi"], "team": team, "minute": minute, "phase": row["phase"], "need": row["need"],
            "dragon": row["dragon"], "real": row["real"], "lab": lab, "elite": w["elite"], "died": w["died"],
            "end": g.map.nodes[j.node]["kind"] if j.alive(g.t) else None, "obj_sim0": obj0,
            "hp0": hp0, "unspent0": un0, "acts": acts}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rows = json.load(open(os.path.join(ROOT, "data", "stage6_situations.json")))
    random.Random(0).shuffle(rows)
    rows = rows[:a.n]
    with Pool(a.workers, initializer=C._init) as p:
        out = p.map(_one, rows, chunksize=8)
    dst = os.path.join(ROOT, "data", "objrecall_diag.json")
    json.dump(out, open(dst, "w"), ensure_ascii=False)
    print(len(out), "->", dst)

if __name__ == "__main__":
    main()
