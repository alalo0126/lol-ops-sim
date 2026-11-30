"""6,000판 실제 기준: 1단계 1,000판(26.20) + 추가 5,000판(26.21~26.23, collect_apex_multi)의 요약 파일에서
sim/targets_stage1.json과 같은 형식의 양 팀 정글러·라이너 기준을 다시 만든다 → sim/targets_apex.json, reports/targets_apex.md

    python3 -m tools.targets_apex

요약 파일(data/stage6_full.json.gz, data/apex_multi_full.jsonl.gz)만 쓴다: 프레임 [x, y, hp, hpmax, level, xp, totalGold, currentGold, jungleCS, laneCS, ms].
같은 코드로 1,000판 값을 다시 만들어 기존 targets_stage1.json(원본 타임라인으로 만든 값)과 맞는지 먼저 확인한다.
"""
import collections, json, os, statistics, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sim.baron_minute import load_games  # noqa: E402

KEYS = (("jungle_cs", 8), ("lane_cs", 9), ("gold", 6), ("level", 4), ("xp", 5))


def pct(values):
    if not values:
        return None
    v = sorted(values)
    q = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    return {"n": len(v), "p10": q(0.1), "p25": q(0.25), "median": statistics.median(v), "p75": q(0.75), "p90": q(0.9),
            "mean": round(statistics.fmean(v), 1)}


def build(games):
    by_min = collections.defaultdict(lambda: collections.defaultdict(list))
    kda = collections.defaultdict(list)
    first24 = []
    lan = collections.defaultdict(lambda: collections.defaultdict(list))
    n = 0
    for g in games:
        jgs = [str(p[0]) for p in g["parts"] if p[2] == "JUNGLE"]
        if len(jgs) != 2 or len(g["frames"]) < 11:
            continue
        n += 1
        pos = {str(p[0]): p[2] for p in g["parts"]}
        for m, fr in enumerate(g["frames"][:21]):
            for j in jgs:
                for k, i in KEYS:
                    by_min[m][k].append(fr[j][i])
        for j in jgs:
            h = next((m for m, fr in enumerate(g["frames"]) if fr[j][8] >= 24), None)
            if h is not None:
                first24.append(h)
            ks = [e for e in g["events"]["kill"] if e[0] <= 600000]
            kda["kills"].append(sum(str(e[1]) == j for e in ks))
            kda["deaths"].append(sum(str(e[2]) == j for e in ks))
            kda["assists"].append(sum(int(j) in e[3] for e in ks))
        for pid, r in g["frames"][10].items():
            if pos.get(pid) in ("TOP", "MIDDLE", "BOTTOM", "UTILITY"):
                lan[pos[pid]]["gold"].append(r[6])
                lan[pos[pid]]["cs"].append(r[8] + r[9])
                lan[pos[pid]]["level"].append(r[4])
    return {"matches": n,
            "both_junglers_by_minute": {str(m): {k: pct(v) for k, v in s.items()} for m, s in sorted(by_min.items())},
            "both_junglers_kda_by_10min": {k: pct(v) for k, v in kda.items()},
            "both_first_minute_jungle_cs_ge_24": pct(first24),
            "both_first_minute_jungle_cs_ge_24_hist": {str(k): v for k, v in sorted(collections.Counter(first24).items())},
            "laners_at_10min": {p: {k: pct(v) for k, v in s.items()} for p, s in lan.items()}}


def main():
    old = json.load(open(os.path.join(ROOT, "sim", "targets_stage1.json"), encoding="utf-8"))
    s1 = build(load_games("stage1"))
    ap = build(load_games("apex"))
    both = build(g for src in ("stage1", "apex") for g in load_games(src))
    L = ["# 실제 기준 6,000판 (1단계 1,000판 26.20 + 추가 5,000판 26.21~26.23)", "",
         "1,000판 열은 같은 코드로 요약 파일에서 다시 만든 값(기존 targets_stage1.json과 맞는지 확인용). 칸 = 중앙값 (p25~p75).", ""]
    rows = [("both_junglers_by_minute", m, k) for m in ("2", "3", "5", "8", "10", "15", "20") for k in ("jungle_cs", "gold", "level", "xp")]
    L += ["| 지표 | 기존 targets_stage1 | 1,000판 다시 | 추가 5,000판 | 6,000판 | 중앙값 변화 |", "|---|---|---|---|---|---|"]
    f = lambda d: f"{d['median']:g} ({d['p25']:g}~{d['p75']:g})" if d else "-"
    for sec, m, k in rows:
        o = old[sec].get(m, {}).get(k)
        a, b, c = s1[sec].get(m, {}).get(k), ap[sec].get(m, {}).get(k), both[sec].get(m, {}).get(k)
        ch = (c["median"] - o["median"]) / o["median"] * 100 if o and c and o["median"] else 0
        L.append(f"| 정글러 {m}분 {k} | {f(o)} | {f(a)} | {f(b)} | {f(c)} | {ch:+.0f}% |")
    for k in ("kills", "deaths", "assists"):
        o, a, b, c = (x["both_junglers_kda_by_10min"][k] for x in (old, s1, ap, both))
        L.append(f"| 정글러 10분 {k} 평균 | {o['mean']} | {a['mean']} | {b['mean']} | {c['mean']} | {(c['mean'] - o['mean']) / max(o['mean'], 0.01) * 100:+.0f}% |")
    o, a, b, c = (x["both_first_minute_jungle_cs_ge_24"] for x in (old, s1, ap, both))
    L.append(f"| 정글 CS 24 첫 도달(분) | {f(o)} | {f(a)} | {f(b)} | {f(c)} | |")
    for p in ("TOP", "MIDDLE", "BOTTOM", "UTILITY"):
        for k in ("gold", "cs"):
            o, a, b, c = (x["laners_at_10min"][p][k] for x in (old, s1, ap, both))
            L.append(f"| {p} 10분 {k} | {f(o)} | {f(a)} | {f(b)} | {f(c)} | {(c['median'] - o['median']) / o['median'] * 100:+.0f}% |")
    out = dict(both, _doc="6,000판 기준(tools/targets_apex.py). 형식은 targets_stage1.json의 both_*·laners_at_10min과 같음",
               sources={"stage1": s1["matches"], "apex": ap["matches"]})
    json.dump(out, open(os.path.join(ROOT, "sim", "targets_apex.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(ROOT, "reports", "targets_apex.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
