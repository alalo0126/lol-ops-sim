"""후반 확장 4단계: 0~35분 승률 모델. 전체 길이 1,000판(data/stage6_full.json.gz) → sim/winprob_late.json.

    python3 -m tools.fit_winprob_late
    python3 -m tools.fit_winprob_late --sim    :: 보상용: 시뮬이 만드는 5개 특징(골드·경험치·용·유충·전령)만, 1~35분 → sim/winprob35.json

기존 sim/winprob.json(0~20분)과 같은 형식(분별 로지스틱, 블루−레드 차이). 특징:
골드·경험치(천), 드래곤(원소 용), 유충, 전령, 영혼(있으면 ±1), 바론 버프 중(처치 뒤 180초, ±1),
장로 버프 중(150초, ±1), 포탑, 억제기 다운(파괴 뒤 300초 안, 깨진 개수 차).
분 m 모델은 m분 넘게 이어진 경기만 쓴다. 비교용으로 골드·경험치만 쓴 모델의 교차검증 정확도도 저장한다.
계수 95% 구간은 헤세 행렬(규제 포함)의 역행렬로 근사.
"""
import gzip, json, os
import numpy as np
from tools.fit_winprob import fit_logistic, cv_score, design

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def all_games():
    """1단계 1,000판 + (있으면) 추가 5,000판(26.21~26.23, collect_apex_multi). 2026-11-30부터 6,000판."""
    import sys
    sys.path.insert(0, ROOT)
    from sim.baron_minute import load_games
    srcs = ("stage1", "apex") if os.path.exists(os.path.join(ROOT, "data", "apex_multi_full.jsonl.gz")) else ("stage1",)
    return [g for s in srcs for g in load_games(s)]
MINUTES = list(range(1, 36))
DRAKES = {"EARTH_DRAGON", "FIRE_DRAGON", "HEXTECH_DRAGON", "AIR_DRAGON", "WATER_DRAGON", "CHEMTECH_DRAGON"}
ALL = ["gold", "xp", "dragons", "grubs", "heralds", "soul", "baron_buff", "elder_buff", "towers", "inhib_down"]
FEATS = ALL
BASE = ["gold", "xp"]
SCALE = {"gold": 1000.0, "xp": 1000.0}


def rows_of(g):
    team = {str(p[0]): p[1] for p in g["parts"]}
    ev = g["events"]
    out = []
    for m in MINUTES:
        if m >= len(g["frames"]) or g["duration"] <= m * 60:
            break
        T = m * 60000
        d = {k: 0.0 for k in ALL}
        for pid, f in g["frames"][m].items():
            s = 1 if team[pid] == 100 else -1
            d["gold"] += s * f[6]; d["xp"] += s * f[5]
        for e in ev["elite"]:
            if e[0] > T:
                continue
            s = 1 if e[3] == 100 else -1
            if e[1] == "DRAGON" and e[2] in DRAKES:
                d["dragons"] += s
            elif e[1] == "DRAGON" and e[2] == "ELDER_DRAGON" and T - e[0] <= 150000:
                d["elder_buff"] += s
            elif e[1] == "HORDE":
                d["grubs"] += s
            elif e[1] == "RIFTHERALD":
                d["heralds"] += s
            elif e[1] == "BARON_NASHOR" and T - e[0] <= 180000:
                d["baron_buff"] += s
        for so in ev.get("soul", []):
            if so[0] <= T and so[1] in (100, 200):
                d["soul"] += 1 if so[1] == 100 else -1
        for b in ev["tower"]:
            if b[0] > T:
                continue
            s = 1 if b[1] == 200 else -1          # b[1] = 잃은 팀
            if b[3] == "TOWER_BUILDING":
                d["towers"] += s
            elif b[3] == "INHIBITOR_BUILDING" and T - b[0] <= 300000:
                d["inhib_down"] += s
        d["baron_buff"] = max(-1, min(1, d["baron_buff"])); d["elder_buff"] = max(-1, min(1, d["elder_buff"]))
        out.append({"match": g["match"], "m": m, "win": g["win100"], **d})
    return out


def main():
    import sys
    global FEATS
    sim = "--sim" in sys.argv
    if sim:
        FEATS = ["gold", "xp", "dragons", "grubs", "heralds"]
    G = all_games()
    rows = [r for g in G for r in rows_of(g)]
    import tools.fit_winprob as fw
    fw.SCALE = SCALE
    res = {"features": FEATS, "scale": SCALE, "matches": len(G), "minutes": {},
           "_doc": "분 m 시점 블루 승리 확률 = logistic(intercept + Σ coef·(블루−레드 차이 ÷ scale)). tools/fit_winprob_late.py, 전체 길이 1,000판."}
    for m in MINUTES:
        rm = [r for r in rows if r["m"] == m]
        if len(rm) < 40:
            continue
        X, y = design(rm, FEATS)
        w = fit_logistic(X, y)
        p = 1 / (1 + np.exp(-X @ w))
        R = np.eye(X.shape[1]); R[0, 0] = 0
        H = (X * (p * (1 - p))[:, None]).T @ X + R
        se = np.sqrt(np.diag(np.linalg.inv(H)))
        acc, ll = cv_score(rm, FEATS)
        bacc, bll = cv_score(rm, BASE)
        res["minutes"][m] = {"n": len(rm), "blue_win_rate": round(float(y.mean()), 4), "intercept": round(float(w[0]), 5),
                             "coef": {k: round(float(c), 5) for k, c in zip(FEATS, w[1:])},
                             "ci95": {k: [round(float(c - 1.96 * s), 3), round(float(c + 1.96 * s), 3)] for k, c, s in zip(FEATS, w[1:], se[1:])},
                             "nonzero": {k: int(sum(1 for r in rm if r[k] != 0)) for k in FEATS[2:]},
                             "cv_accuracy": acc, "cv_logloss": ll, "base_cv_accuracy": bacc, "base_cv_logloss": bll}
        c = res["minutes"][m]
        print(f"{m:2d}분 n={len(rm):4d} 정확도 {acc:.3f} (골드·경험치만 {bacc:.3f}) 로그손실 {ll:.3f}/{bll:.3f} "
              + " ".join(f"{k} {v:+.2f}" for k, v in c["coef"].items()))
    json.dump(res, open(os.path.join(ROOT, "sim", "winprob35.json" if sim else "winprob_late.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
