"""실제 1,000판 관찰 대조: 같은 상황 칸(시기·드래곤·골드·정글러 상태·윗쪽 오브젝트)에서 범주 a를 한 1분과 b를 한 1분의
(최종 승리 − 그 분 예측 승률) 차이. 게임 단위 부트스트랩. 교전(정글러 킬 관여) 있던 1분/없던 1분으로 나눠 결과 조건 편향을 본다.

    python tools/choice_residual.py        (data/stage6_situations.json, data/stage6_compact.json.gz 필요)
"""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sim.data import ROOT
from sim.stage6 import RealMatch, load_compact

KEY = lambda r: (r["phase"], r["dragon"], r["gold"], r["need"], r["top_obj"])


def contrast(R, a, b):
    cells = collections.defaultdict(lambda: {a: [], b: []})
    for r in R:
        if r["real"] in (a, b):
            cells[KEY(r)][r["real"]].append(r["win"] - r["phi"])
    num = den = 0
    for c in cells.values():
        if c[a] and c[b]:
            w = min(len(c[a]), len(c[b]))
            num += w * (np.mean(c[a]) - np.mean(c[b]))
            den += w
    return num / den if den else float("nan")


def main():
    ms = load_compact()
    rows = json.load(open(os.path.join(ROOT, "data", "stage6_situations.json")))
    cache = {}
    for r in rows:
        rm = cache.setdefault(r["mi"], RealMatch(ms[r["mi"]]))
        j = rm.jungler(r["team"])
        t0, t1 = r["minute"] * 60000, (r["minute"] + 1) * 60000
        r["fought"] = any(t0 < k[0] <= t1 and (j in (k[1], k[2]) or j in k[3]) for k in rm.kills)
    rng = np.random.default_rng(0)
    games = sorted(set(r["mi"] for r in rows))
    for lab, sel in (("전체", lambda r: True), ("교전 없는 1분", lambda r: not r["fought"]), ("교전 있던 1분", lambda r: r["fought"])):
        R = [r for r in rows if sel(r)]
        by = collections.defaultdict(list)
        for r in R:
            by[r["mi"]].append(r)
        print(lab, len(R))
        for a, b in (("invade", "farm"), ("recall", "farm"), ("lane", "farm"), ("objective", "farm"), ("river", "farm")):
            est = contrast(R, a, b)
            bs = [contrast([r for g in rng.choice(games, len(games)) for r in by.get(g, [])], a, b) for _ in range(200)]
            print(f"   {a} − {b}: {est * 100:+.1f}%p ({np.nanpercentile(bs, 2.5) * 100:+.1f}~{np.nanpercentile(bs, 97.5) * 100:+.1f})")


if __name__ == "__main__":
    main()
