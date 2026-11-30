"""후반 확장 5단계: 항복 위험(분당) 맞춤. 전체 길이 1,000판 → sim/surrender.json.

    python3 -m tools.surrender_fit

항복 판정(대리): 진 팀이 억제기를 하나도 안 잃었거나, 넥서스 포탑을 1개 이하만 잃고 끝난 경기(넥서스는 억제기·넥서스 포탑 2개를
깨야 칠 수 있음). 15분부터 매 분, 골드가 뒤진 팀이 다음 1분 안에 항복할 확률을
logistic(a + b·골드 열세(천) + d·(분−15))로 맞춘다. 포탑 열세를 넣으면 계수가 음수(포탑을 많이 잃은 판은 넥서스까지 가서 '항복 아님'으로 분류되는 선택 효과)라 뺐다(뒤진 팀이 진 항복만 사건, 앞선 팀 항복은 드물어 무시).
"""
import gzip, json, os
import numpy as np
from tools.fit_winprob import fit_logistic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def all_games():
    """1단계 1,000판 + (있으면) 추가 5,000판(26.21~26.23, collect_apex_multi). 2026-11-30부터 6,000판."""
    import sys
    sys.path.insert(0, ROOT)
    from sim.baron_minute import load_games
    srcs = ("stage1", "apex") if os.path.exists(os.path.join(ROOT, "data", "apex_multi_full.jsonl.gz")) else ("stage1",)
    return [g for s in srcs for g in load_games(s)]


def main():
    G = all_games()
    X, y, ahead_surr, surr = [], [], 0, 0
    for g in G:
        win = 100 if g["win100"] else 200
        los = 300 - win
        inh = sum(1 for b in g["events"]["tower"] if b[3] == "INHIBITOR_BUILDING" and b[1] == los)
        nx = sum(1 for b in g["events"]["tower"] if b[4] == "NEXUS_TURRET" and b[1] == los)
        is_surr = inh == 0 or nx <= 1
        surr += is_surr
        team = {str(p[0]): p[1] for p in g["parts"]}
        end_m = g["duration"] / 60
        for m in range(15, len(g["frames"])):
            if m >= end_m:
                break
            fr = g["frames"][m]
            gd = sum((1 if team[k] == 100 else -1) * v[6] for k, v in fr.items())
            behind = 200 if gd > 0 else 100
            tw = sum((1 if b[1] == behind else -1) for b in g["events"]["tower"] if b[0] <= m * 60000 and b[3] == "TOWER_BUILDING")
            ev = int(is_surr and end_m <= m + 1 and los == behind)
            if is_surr and end_m <= m + 1 and los != behind:
                ahead_surr += 1
            X.append([1.0, abs(gd) / 1000, m - 15]); y.append(ev)
    X, y = np.array(X), np.array(y, float)
    w = fit_logistic(X, y, l2=0.1)
    out = {"_doc": __doc__.strip().splitlines()[0], "coef": {"intercept": round(float(w[0]), 4), "gold_deficit_k": round(float(w[1]), 4),
           "minute_after_15": round(float(w[2]), 4)},
           "level": "calibrated", "surrender_games": int(surr), "ahead_team_surrenders": ahead_surr, "rows": len(y), "events": int(y.sum())}
    json.dump(out, open(os.path.join(ROOT, "sim", "surrender.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(out)
    for gdk in (0, 3, 6, 10):
        for m in (16, 20, 28):
            p = 1 / (1 + np.exp(-(w[0] + w[1] * gdk + w[2] * (m - 15))))
            print(f"{m}분 골드 −{gdk}천: 분당 {p:.3f}")


if __name__ == "__main__":
    main()
