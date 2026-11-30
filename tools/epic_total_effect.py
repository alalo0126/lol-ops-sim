"""바론·영혼·장로의 '전체 효과': 처치 직전 분 프레임의 골드·경험치 차가 같을 때 처치 팀 승률 (실제 6,000판).

    python3 -m tools.epic_total_effect → sim/epic_effect.json (sim/late_eval.py가 목표로 읽음)

로짓(승) = a + b·골드차(천) + c·경험치차(천), 처치 팀 기준. a의 95% 구간 → 승률 구간. 경험치·골드는 처치 직전 분 프레임.
"""
import json, math, os
import numpy as np
from tools.fit_winprob import fit_logistic
from tools.fit_winprob_late import all_games

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rows(G, which):
    X, y = [], []
    for g in G:
        parts = {str(p[0]): p[1] for p in g["parts"]}
        if which == "soul":
            ev = [(e[0], e[1]) for e in g["events"].get("soul", []) if e[1] in (100, 200)][:1]
        else:
            mt = {"baron": "BARON_NASHOR", "elder": "DRAGON"}[which]
            ev = [(e[0], e[3]) for e in g["events"]["elite"] if e[1] == mt and (which != "elder" or e[2] == "ELDER_DRAGON")]
            ev = ev[:1] if which == "baron" else ev
        for t, team in ev:
            m = int(t // 60000)
            if m >= len(g["frames"]) or m < 1:
                continue
            fr = g["frames"][m]
            gd = sum(r[6] * (1 if parts[p] == team else -1) for p, r in fr.items() if p in parts) / 1000
            xd = sum(r[5] * (1 if parts[p] == team else -1) for p, r in fr.items() if p in parts) / 1000
            X.append([1.0, gd, xd])
            y.append(float(bool(g["win100"]) == (team == 100)))
    return np.array(X), np.array(y)


def main():
    G = all_games()
    out = {"_doc": __doc__.strip().splitlines()[0], "games": len(G)}
    for which in ("baron", "soul", "elder"):
        X, y = rows(G, which)
        w = fit_logistic(X, y, l2=1e-6)
        p = 1 / (1 + np.exp(-X @ w))
        H = (X * (p * (1 - p))[:, None]).T @ X
        se = math.sqrt(np.linalg.inv(H)[0, 0])
        sig = lambda z: 1 / (1 + math.exp(-z))
        out[which] = {"n": len(y), "taker_wins": round(float(y.mean()), 3), "gold_diff_median_k": round(float(np.median(X[:, 1])), 2),
                      "equal_win": round(sig(w[0]), 3), "equal_ci": [round(sig(w[0] - 1.96 * se), 3), round(sig(w[0] + 1.96 * se), 3)],
                      "coef": [round(float(v), 3) for v in w]}
        print(which, out[which])
    json.dump(out, open(os.path.join(ROOT, "sim", "epic_effect.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
