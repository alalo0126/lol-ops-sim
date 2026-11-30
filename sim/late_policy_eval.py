"""후반 확장 6단계 평가: 정책 정글러 vs 규칙 봇(35분 컷) 실제 승률·경기 지표. 같은 시드에서 규칙 봇끼리와 비교.

    SIM_HORIZON=2100 python3 -m sim.late_policy_eval --policy models/stage23_late/policy_latest.npz --games 600
"""
import argparse, json, math, os
from multiprocessing import Pool
import numpy as np

from .ppo import Policy
from .rollout import play

_P = None


def _init(path):
    global _P
    _P = Policy.from_file(path) if path else None


def _one(seed):
    team = 100 if seed % 2 == 0 else 200
    r = play(seed, team, (lambda o, m, mw, ms: _P.act(o, m, mw, ms, greedy=False)) if _P else None)
    s = r["stats"]
    return {"seed": seed, "phi": r["phi"], "won": s["won"], "minutes": s["minutes"], "barons": s["barons"], "enemy_barons": s["enemy_barons"],
            "dragons": s["dragons"], "enemy_dragons": s["enemy_dragons"], "cs10": s["cs10"], "gold10": s["gold10"],
            "counts": r["counts"].tolist()}


def run(path, games, seed0):
    with Pool(initializer=_init, initargs=(path,)) as pool:
        return pool.map(_one, range(seed0, seed0 + games))


def summary(R):
    phi = np.array([r["phi"] for r in R])
    m = lambda k: round(float(np.mean([r[k] for r in R])), 3)
    se = float(phi.std(ddof=1) / math.sqrt(len(phi)))
    return {"n": len(R), "win": round(float(phi.mean()), 3), "win_ci": [round(float(phi.mean() - 1.96 * se), 3), round(float(phi.mean() + 1.96 * se), 3)],
            "minutes": m("minutes"), "barons": m("barons"), "enemy_barons": m("enemy_barons"), "dragons": m("dragons"),
            "enemy_dragons": m("enemy_dragons"), "cs10": m("cs10"), "gold10": m("gold10")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", default=[])
    ap.add_argument("--games", type=int, default=600)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.environ.setdefault("SIM_HORIZON", "2100")
    res = {"rule_bot": summary(run(None, a.games, a.seed0))}
    for p in a.policy:
        R = run(p, a.games, a.seed0)
        res[p] = summary(R)
        from .agent import ACTION_NAMES
        cnt = np.sum([r["counts"] for r in R], axis=0)
        res[p]["action_share"] = {ACTION_NAMES[i]: round(float(c / cnt.sum()), 4) for i, c in enumerate(cnt) if c}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
