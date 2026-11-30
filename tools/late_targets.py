"""후반 확장 3단계 실제 목표: 전체 길이 1,000판(data/stage6_full.json.gz) → sim/targets_late.json.

    python3 -m tools.late_targets

지표마다 n, 중앙값, p25/p75(분포형) 또는 비율과 95% 구간(비율형). 시뮬 비교는 '시뮬 중앙값이 p25~p75 안이면 OK'.
"""
import gzip, json, math, os, random, statistics as st
import collections as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRAKES = {"EARTH_DRAGON", "FIRE_DRAGON", "HEXTECH_DRAGON", "AIR_DRAGON", "WATER_DRAGON", "CHEMTECH_DRAGON"}


def dist(xs):
    xs = sorted(xs)
    if not xs:
        return {"n": 0}
    q = st.quantiles(xs, n=4) if len(xs) > 1 else [xs[0]] * 3
    return {"n": len(xs), "median": round(st.median(xs), 3), "p25": round(q[0], 3), "p75": round(q[2], 3),
            "p10": round(st.quantiles(xs, n=10)[0], 3) if len(xs) > 9 else None,
            "p90": round(st.quantiles(xs, n=10)[-1], 3) if len(xs) > 9 else None}


def rate(k, n):
    if n == 0:
        return {"n": 0}
    p = k / n
    h = 1.96 * math.sqrt(p * (1 - p) / n) if 0 < p < 1 else 0.0
    return {"n": n, "rate": round(p, 3), "ci": [round(max(0, p - h), 3), round(min(1, p + h), 3)]}


def team_gold(g, minute, team):
    if minute >= len(g["frames"]):
        return None
    fr = g["frames"][minute]
    return sum(fr[str(p[0])][6] for p in g["parts"] if p[1] == team)


def main():
    import sys
    sys.path.insert(0, ROOT)
    from sim.baron_minute import load_games
    srcs = ("stage1", "apex") if os.path.exists(os.path.join(ROOT, "data", "apex_multi_full.jsonl.gz")) else ("stage1",)
    G = [g for s in srcs for g in load_games(s)]
    T = {"_doc": __doc__.strip().splitlines()[0],
         "_source": f"{' + '.join(srcs)} = {len(G)}판 (stage1: data/stage6_full.json.gz 16.20, apex: data/apex_multi_full.jsonl.gz 16.21~16.23, 2026-11-30부터)"}
    dur = [g["duration"] / 60 for g in G]
    T["game_minutes"] = dist(dur)
    T["game_over_35"] = rate(sum(d >= 35 for d in dur), len(G))
    T["game_end_by_20"] = rate(sum(d < 20 for d in dur), len(G))

    fb, nb, b_struct_own, b_struct_opp, b_win, soul_t, soul_win, elder_n, elder_win = [], [], [], [], [], [], [], [], []
    elder35 = []
    b_behind = [0, 0]   # [바론 먹은 팀이 20분 골드 뒤진 경우 수, 그중 승]
    comeback = C.defaultdict(lambda: [0, 0, 0, 0])  # 골드차 칸 → [뒤진 팀 판 수, 뒤진 팀 승, 그중 뒤진 팀이 첫 바론 판 수, 그중 승]
    for g in G:
        el = sorted(g["events"]["elite"])
        win = 100 if g["win100"] else 200
        bar = [e for e in el if e[1] == "BARON_NASHOR"]
        nb.append(len(bar))
        if bar:
            fb.append(bar[0][0] / 60000)
        for e in bar:
            t0, tm = e[0], e[3]
            own = sum(1 for b in g["events"]["tower"] if t0 < b[0] <= t0 + 180000 and b[1] != tm)
            opp = sum(1 for b in g["events"]["tower"] if t0 < b[0] <= t0 + 180000 and b[1] == tm)
            b_struct_own.append(own); b_struct_opp.append(opp); b_win.append(tm == win)
        for s in g["events"].get("soul", []):
            if s[1] in (100, 200):
                soul_t.append(s[0] / 60000); soul_win.append(s[1] == win)
        eld = [e for e in el if e[2] == "ELDER_DRAGON"]
        elder_n.append(len(eld))
        elder35.append(sum(1 for e in eld if e[0] < 2100000))
        elder_win += [e[3] == win for e in eld]
        g100, g200 = team_gold(g, 20, 100), team_gold(g, 20, 200)
        if g100 is None:
            continue
        diff = g100 - g200
        behind = 200 if diff > 0 else 100
        k = min(int(abs(diff) // 2000) * 2, 8)  # 0-2k,2-4k,...,8k+
        c = comeback[k]
        c[0] += 1; c[1] += behind == win
        if bar and bar[0][3] == behind:
            c[2] += 1; c[3] += behind == win
            b_behind[0] += 1; b_behind[1] += behind == win
    T["first_baron_min"] = dist(fb)
    T["games_with_baron"] = rate(len(fb), len(G))
    T["barons_per_game"] = dist(nb)
    T["baron_structures_3min_taker"] = dist(b_struct_own)
    T["baron_structures_3min_other"] = dist(b_struct_opp)
    T["baron_taker_wins"] = rate(sum(b_win), len(b_win))
    T["baron_by_gold_behind_team_wins"] = rate(b_behind[1], b_behind[0])
    T["soul_min"] = dist(soul_t)
    T["games_with_soul"] = rate(len(soul_t), len(G))
    T["soul_team_wins"] = rate(sum(soul_win), len(soul_win))
    T["elder_per_game"] = {"total": sum(elder_n), "games": sum(1 for x in elder_n if x)}
    r35 = sum(elder35) / len(G)
    se35 = (sum((x - r35) ** 2 for x in elder35) / len(G)) ** 0.5 / len(G) ** 0.5
    T["elder_before_35"] = {"games": len(G), "total": sum(elder35), "rate": round(r35, 4), "ci": [round(r35 - 1.96 * se35, 4), round(r35 + 1.96 * se35, 4)]}   # 시뮬은 35분 컷
    T["elder_taker_wins"] = rate(sum(elder_win), len(elder_win))
    T["comeback_by_gold20"] = {f"{k}-{k+2}k" if k < 8 else "8k+": {"behind_wins": rate(v[1], v[0]),
                               "behind_took_first_baron": rate(v[2], v[0]), "behind_wins_if_first_baron": rate(v[3], v[2])}
                               for k, v in sorted(comeback.items())}
    dst = os.path.join(ROOT, "sim", "targets_late.json")
    json.dump(T, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(T, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
