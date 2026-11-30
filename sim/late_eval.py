"""후반 확장 5단계 검증: 규칙 봇끼리 N판(35분 컷) → sim/targets_late.json과 비교 → reports/late_eval.md.

    python3 -m sim.late_eval --games 300

판정은 지금까지와 같음: 분포형은 시뮬 중앙값이 실제 p25~p75 안이면 OK, 비율형은 실제 95% 구간 안이면 OK,
2배 넘게 벗어나면 불일치, 그 사이는 주의. 35분까지 안 끝난 판은 그 시점 골드가 앞선 팀을 승자로 친다(실제 35분+ 4%).
"""
import argparse, json, math, os
from multiprocessing import Pool
import numpy as np

from .game import Game
from .late import LATE_END_S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def one(seed):
    g = Game(seed=seed, horizon=LATE_END_S).run()
    gold = lambda T: sum(c.total_gold for c in g.champs if c.team == T)
    win = g.ended if g.ended is not None else (100 if gold(100) >= gold(200) else 200)
    end = [e for e in g.events if e["type"] == "game_end"]
    fr = {f["t"] // 60: f for f in g.frames}
    def tg(m, T):
        f = fr.get(m)
        return None if f is None else sum(p["gold"] for p in f["p"].values() if p["team"] == T)
    struct = [(e["t"], e["team"], 2 if e["type"] == "nexus_turrets" else 1) for e in g.events if e["type"] in ("tower", "inhibitor", "nexus_turrets")]
    barons = [(e["t"], e["team"]) for e in g.events if e["type"] == "objective" and e["name"] == "baron"]
    elders = [(e["t"], e["team"]) for e in g.events if e["type"] == "objective" and e["name"] == "elder"]
    souls = [(e["t"], e["team"]) for e in g.events if e["type"] == "soul"]
    b_rows = []
    for t0, T in barons:
        own = sum(n for t, a, n in struct if t0 < t <= t0 + 180 and a == T)
        opp = sum(n for t, a, n in struct if t0 < t <= t0 + 180 and a != T)
        b_rows.append((own, opp, T == win))
    first = None
    if barons:
        t0, T = barons[0]
        m = int(t0 // 60)
        g0 = tg(m, T), tg(m, 300 - T)
        xp = [sum(p["xp"] for p in fr[m]["p"].values() if p["team"] == X) for X in (T, 300 - T)] if m in fr else [0, 0]
        first = ((g0[0] - g0[1]) / 1000, (xp[0] - xp[1]) / 1000, m - 22, T == win, T)
    def at_kill(t0, T):   # 처치 직전 분 프레임의 골드·경험치 차(처치 팀 기준), 실제 tools/epic_total_effect.py와 같은 정의
        m = int(t0 // 60)
        if m not in fr:
            return None
        gd = (tg(m, T) - tg(m, 300 - T)) / 1000
        xd = sum(p["xp"] * (1 if p["team"] == T else -1) for p in fr[m]["p"].values()) / 1000
        return (gd, xd, T == win)
    soul_eq = at_kill(*souls[0]) if souls else None
    elder_eq = [x for x in (at_kill(t, T) for t, T in elders) if x]
    g20 = (tg(20, 100), tg(20, 200)) if g.t >= 1200 else None
    return {"seed": seed, "minutes": g.t / 60, "how": end[0]["how"] if end else "cap", "win": win,
            "b_rows": b_rows, "n_baron": len(barons), "first_baron": barons[0][0] / 60 if barons else None, "first": first,
            "soul": (souls[0][0] / 60, souls[0][1] == win) if souls else None, "elders": [(t, T == win) for t, T in elders],
            "g20": g20, "soul_eq": soul_eq, "elder_eq": elder_eq}


def dist(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return float(np.median(xs))


def judge_dist(v, t):
    if v is None or not t.get("n"):
        return "표본 없음"
    if t["p25"] <= v <= t["p75"]:
        return "OK"
    span = max(1e-9, t["p75"] - t["p25"])
    return "주의" if abs(v - (t["p25"] if v < t["p25"] else t["p75"])) <= span else "불일치"


def judge_rate(v, t, n_sim=None):
    """실제 95% 구간과 시뮬 표본 잡음을 합친 구간 안이면 OK, 그 두 배 안이면 주의(2026-11-30: 실제가 6,000판이 되며
    실제 구간만으로는 시뮬 600판의 잡음보다 좁아짐)."""
    if v is None or not t.get("n"):
        return "표본 없음"
    p = t["rate"]
    se_r = (t["ci"][1] - t["ci"][0]) / (2 * 1.96)
    se_s = math.sqrt(max(v * (1 - v), 1e-6) / n_sim) if n_sim else 0.0
    h = 1.96 * math.sqrt(se_r ** 2 + se_s ** 2)
    h = max(h, min(0.01, 0.1 * p))
    d = abs(v - p)
    return "OK" if d <= h else ("주의" if d <= 2 * h else "불일치")


def fit_even(firsts):
    from tools.fit_winprob import fit_logistic
    X = np.array([[1, a, b, c] for a, b, c, _, _ in firsts], float)
    y = np.array([w for *_, w, _ in firsts], float)
    w = fit_logistic(X, y, l2=0.1)
    return 1 / (1 + math.exp(-w[0]))


def fit_eq(rows):
    from tools.fit_winprob import fit_logistic
    X = np.array([[1, a, b] for a, b, _ in rows], float)
    y = np.array([w for *_, w in rows], float)
    w = fit_logistic(X, y, l2=0.1)
    return 1 / (1 + math.exp(-w[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default="reports/late_eval.md")
    a = ap.parse_args()
    with Pool() as pool:
        R = pool.map(one, range(a.seed0, a.seed0 + a.games))
    T = json.load(open(os.path.join(ROOT, "sim", "targets_late.json"), encoding="utf-8"))
    n = len(R)
    rows = []
    def add(name, v, judge, tgt, fmt="{:.2f}"):
        rows.append((name, None if v is None else fmt.format(v), tgt, judge))
    mins = [r["minutes"] for r in R]
    t = T["game_minutes"]; add("경기 길이(분) 중앙", dist(mins), judge_dist(dist(mins), t), f"{t['median']:.1f} ({t['p25']:.1f}~{t['p75']:.1f})", "{:.1f}")
    v = sum(m < 20 for m in mins) / n; t = T["game_end_by_20"]; add("20분 전 끝", v, judge_rate(v, t, n), f"{t['rate']:.3f}")
    v = sum(r["how"] == "cap" for r in R) / n; t = T["game_over_35"]; add("35분 넘김", v, judge_rate(v, t, n), f"{t['rate']:.3f}")
    v = sum(r["n_baron"] > 0 for r in R) / n; t = T["games_with_baron"]; add("바론 나온 판", v, judge_rate(v, t, n), f"{t['rate']:.3f}")
    fb = [r["first_baron"] for r in R if r["first_baron"]]; t = T["first_baron_min"]
    add("첫 바론(분) 중앙", dist(fb), judge_dist(dist(fb), t), f"{t['median']:.1f} ({t['p25']:.1f}~{t['p75']:.1f})", "{:.1f}")
    br = [x for r in R for x in r["b_rows"]]
    for k, key, lab in ((0, "baron_structures_3min_taker", "바론 뒤 3분 건물(처치 팀)"), (1, "baron_structures_3min_other", "바론 뒤 3분 건물(상대)")):
        v = dist([x[k] for x in br]); t = T[key]; add(lab, v, judge_dist(v, t), f"{t['median']} ({t['p25']}~{t['p75']})", "{:.1f}")
    v = sum(x[2] for x in br) / max(1, len(br)); t = T["baron_taker_wins"]; add("바론 팀 승률", v if br else None, judge_rate(v, t, len(br)) if br else "표본 없음", f"{t['rate']:.3f}")
    firsts = [r["first"] for r in R if r["first"] and None not in r["first"][:1]]
    ev = fit_even(firsts) if len(firsts) > 20 else None
    E = json.load(open(os.path.join(ROOT, "sim", "epic_effect.json"), encoding="utf-8"))["baron"]   # tools/epic_total_effect.py
    t = {"n": E["n"], "rate": E["equal_win"], "ci": E["equal_ci"]}
    add("같은 골드 첫 바론 팀 승률", ev, judge_rate(ev, t, len(firsts)) if ev is not None else "표본 없음", f"{E['equal_win']:.2f} ({E['equal_ci'][0]:.2f}~{E['equal_ci'][1]:.2f})")
    v = sum(r["soul"] is not None for r in R) / n; t = T["games_with_soul"]; add("영혼 나온 판", v, judge_rate(v, t, n), f"{t['rate']:.3f}")
    sm = [r["soul"][0] for r in R if r["soul"]]; t = T["soul_min"]
    add("영혼(분) 중앙", dist(sm), judge_dist(dist(sm), t), f"{t['median']:.1f} ({t['p25']:.1f}~{t['p75']:.1f})", "{:.1f}")
    sw = [r["soul"][1] for r in R if r["soul"]]; t = T["soul_team_wins"]
    add("영혼 팀 승률", sum(sw) / len(sw) if sw else None, judge_rate(sum(sw) / len(sw), t, len(sw)) if sw else "표본 없음", f"{t['rate']:.3f}")
    el = sum(len(r["elders"]) for r in R); t = T["elder_before_35"]
    add("장로 처치/판(35분 전)", el / n, judge_rate(el / n, {"n": t["games"], "rate": t["rate"], "ci": t["ci"]}, n), f"{t['rate']:.4f}", "{:.4f}")
    E2 = json.load(open(os.path.join(ROOT, "sim", "epic_effect.json"), encoding="utf-8"))
    for key, lab, rowsx in (("soul", "같은 골드 영혼 팀 승률", [r["soul_eq"] for r in R if r["soul_eq"]]),
                            ("elder", "같은 골드 장로 팀 승률", [x for r in R for x in r["elder_eq"]])):
        e = E2[key]
        ev2 = fit_eq(rowsx) if len(rowsx) > 20 else None
        add(f"{lab} ({len(rowsx)}번)", ev2, judge_rate(ev2, {"n": e["n"], "rate": e["equal_win"], "ci": e["equal_ci"]}, len(rowsx)) if ev2 is not None else "표본 부족",
            f"{e['equal_win']:.2f} ({e['equal_ci'][0]:.2f}~{e['equal_ci'][1]:.2f})")
    # 역전표
    cb = {}
    for r in R:
        if not r["g20"]:
            continue
        d = r["g20"][0] - r["g20"][1]
        behind = 200 if d > 0 else 100
        k = min(int(abs(d) // 2000) * 2, 8)
        lab = f"{k}-{k+2}k" if k < 8 else "8k+"
        c = cb.setdefault(lab, [0, 0, 0, 0])
        c[0] += 1; c[1] += r["win"] == behind
        if r["first"] and r["first"][4] == behind:
            c[2] += 1; c[3] += r["win"] == behind
    lines = ["# 후반 확장 5단계 검증: 규칙 봇끼리 %d판 (35분 컷)\n" % n, "| 지표 | 시뮬 | 실제 | 판정 |", "|---|---|---|---|"]
    lines += [f"| {a_} | {b_} | {c_} | {d_} |" for a_, b_, c_, d_ in rows]
    lines += ["", "끝난 방식: " + ", ".join(f"{h} {sum(r['how'] == h for r in R)}" for h in ("nexus", "surrender", "cap")), "",
              "## 20분 골드 뒤진 팀 승률 (시뮬 / 실제)", "", "| 20분 골드 차 | 판 | 뒤진 팀 승률 | 뒤진 팀 첫 바론 | 그때 승률 | 실제 뒤진 팀 승률 | 실제 그때 승률 |", "|---|---|---|---|---|---|---|"]
    for lab in ("0-2k", "2-4k", "4-6k", "6-8k", "8k+"):
        c = cb.get(lab, [0, 0, 0, 0]); rt = T["comeback_by_gold20"][lab]
        lines.append(f"| {lab} | {c[0]} | {c[1] / max(1, c[0]):.2f} | {c[2] / max(1, c[0]):.2f} | {c[3] / max(1, c[2]):.2f} ({c[2]}) | "
                     f"{rt['behind_wins']['rate']:.2f} | {rt['behind_wins_if_first_baron'].get('rate', 0):.2f} |")
    cnt = {k: sum(1 for r in rows if r[3] == k) for k in ("OK", "주의", "불일치")}
    lines.insert(1, f"OK {cnt['OK']} / 주의 {cnt['주의']} / 불일치 {cnt['불일치']}\n")
    open(os.path.join(ROOT, a.out), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
