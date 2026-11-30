"""바론 시도 근사(분 프레임): 1,000판(26.20) 전체 길이 타임라인 vs 시뮬. sim/baron_attempts.py(리플레이 64판 1초)의 표본을 늘린다.

    python3 -m sim.baron_minute [--games 1000] [--policy models/stage24_late/policy_latest.npz] → reports/baron_minute.md

근사 = 분 프레임(실제 타임라인 1분 간격 위치)에 바론이 살아 있고 정글러가 살아서 바론 둥지 900 안. 시뮬도 같은 분 시각의 좌표.
먼저 들어감 = 같은 프레임에 적 정글러는 둥지 900 안에 없음. 결과 창 = 그 분 −30초 ~ +60초.
분 간격이라 짧게 친 바론은 놓친다(실제·시뮬 똑같이 놓침). 비율·결과만 비교한다.
"""
import argparse, gzip, json, math, os
from multiprocessing import Pool
import numpy as np

from .data import ROOT
from .baron_attempts import PIT, R_PIT, STATES, STATE_KO, alive_intervals, state_of, wilson

PRE, POST = 30, 60
R_NEAR = 4000   # 바론 둥지에서 이 거리 안 살아 있는 선수 = 바로 싸움에 낄 수 있는 인원


def rows_for(team, pos, foe, alive, kills, deaths, gd, jg_pid, win, dead=None, near=None):
    """pos/foe {분: (x, y) 또는 None(죽음)} → 시도 근사 행, 바론 산 분 수."""
    out, mins = [], {s: 0 for s in STATES}
    for m, p in pos.items():
        t = m * 60
        if not any(a <= t < b for a, b in alive) or p is None:
            continue
        st = state_of(gd(t))
        mins[st] += 1
        if math.dist(p, PIT) > R_PIT:
            continue
        q = foe.get(m)
        if q is not None and math.dist(q, PIT) <= R_PIT:
            continue
        lo, hi = t - PRE, t + POST
        dd = (dead or {}).get(m, {})
        nn = (near or {}).get(m, {})
        out.append({"t": t, "state": st, "own_dead": dd.get(team), "foe_dead": dd.get(300 - team),
                    "foe_jg_d": None if q is None else math.dist(q, PIT), "own_near": nn.get(team), "foe_near": nn.get(300 - team), "took": any(lo <= k <= hi and tm == team for k, tm in kills),
                    "lost": any(lo <= k <= hi and tm != team for k, tm in kills),
                    "own_deaths": sum(1 for k, tm, _ in deaths if lo <= k <= hi and tm == team),
                    "foe_deaths": sum(1 for k, tm, _ in deaths if lo <= k <= hi and tm != team),
                    "jg_dead": any(lo <= k <= hi and v == jg_pid for k, _, v in deaths), "win": win})
    return out, mins


def load_games(source):
    """'stage1' = 1단계 1,000판(26.20), 'apex' = collect_apex_multi 5,000판(26.20~26.23, jsonl)."""
    if source == "stage1":
        for g in json.load(gzip.open(os.path.join(ROOT, "data", "stage6_full.json.gz"))):
            yield g
    else:
        with gzip.open(os.path.join(ROOT, "data", "apex_multi_full.jsonl.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def real_all(sources=("stage1",)):
    res = []
    for g in (g for s in sources for g in load_games(s)):
        parts = {p[0]: p for p in g["parts"]}
        jg = {p[1]: p[0] for p in g["parts"] if p[2] == "JUNGLE"}
        if len(jg) != 2 or g["duration"] < 1260:
            continue
        kills = [(e[0] / 1000, e[3]) for e in g["events"]["elite"] if e[1] == "BARON_NASHOR"]
        deaths = [(e[0] / 1000, parts[e[2]][1], e[2]) for e in g["events"]["kill"] if e[2] in parts]
        alive = alive_intervals([k for k, _ in kills], g["duration"])
        gold = np.array([sum(fr[str(p)][6] for p in parts if parts[p][1] == 100) - sum(fr[str(p)][6] for p in parts if parts[p][1] == 200)
                         for fr in g["frames"]], float)
        ts = np.arange(len(gold)) * 60.0

        def pos_of(pid):
            out = {}
            for m, fr in enumerate(g["frames"]):
                r = fr[str(pid)]
                dead = any(k[2] == pid and m * 60 - 45 <= k[0] / 1000 <= m * 60 for k in g["events"]["kill"])  # 막 죽은 자리 기록 제외
                out[m] = None if dead else (r[0], r[1])
            return out
        P = {T: pos_of(jg[T]) for T in (100, 200)}
        dead = {m: {T: sum(1 for p in parts if parts[p][1] == T and fr[str(p)][2] <= 2) for T in (100, 200)} for m, fr in enumerate(g["frames"])}
        near = {m: {T: sum(1 for p in parts if parts[p][1] == T and fr[str(p)][2] > 2 and math.dist(fr[str(p)][:2], PIT) <= R_NEAR) for T in (100, 200)}
                for m, fr in enumerate(g["frames"])}
        for T in (100, 200):
            gd = (lambda s: lambda t: float(np.interp(t, ts, gold)) * s)(1 if T == 100 else -1)
            win = bool(g["win100"]) == (T == 100)
            r, mins = rows_for(T, P[T], P[300 - T], alive, kills, deaths, gd, jg[T], win, dead, near)
            res.append({"attempts": r, "mins": mins, "version": g["version"][:5]})
    return res


_P = None


def _init(path):
    global _P
    from .ppo import Policy
    _P = Policy.from_file(path) if path else None


def sim_game(seed):
    from .agent import AgentJungler
    from .game import Game
    from .rollout import winprob
    at = 100 if seed % 2 == 0 else 200
    ov = None
    if _P is not None:
        wp = winprob()
        ov = {at: lambda g, c: AgentJungler(g, c, lambda o, m, mw, ms: _P.act(o, m, mw, ms, greedy=False), wp)}
    g = Game(seed=seed, jungler_override=ov, horizon=2100)
    jg = {c.team: c for c in g.champs if c.role == "JUNGLE"}
    P = {100: {}, 200: {}}
    D, N = {}, {}
    gold = []
    g.record_frame()
    while g.t < g.horizon and g.ended is None:
        g.step()
        if g.t % 60 == 0:
            for T, c in jg.items():
                P[T][g.t // 60] = g.xy(c)
            D[g.t // 60] = {T: sum(1 for c in g.champs if c.team == T and not c.alive(g.t)) for T in (100, 200)}
            N[g.t // 60] = {T: sum(1 for c in g.champs if c.team == T and c.alive(g.t) and math.dist(g.xy(c), PIT) <= R_NEAR) for T in (100, 200)}
            gold.append((g.t, sum(c.total_gold for c in g.champs if c.team == 100) - sum(c.total_gold for c in g.champs if c.team == 200)))
    if not gold:
        return []
    kills = [(e["t"], e["team"]) for e in g.events if e["type"] == "objective" and e["name"] == "baron"]
    team_of = {c.pid: c.team for c in g.champs}
    deaths = [(e["t"], team_of[e["victim"]], e["victim"]) for e in g.events if e["type"] == "kill"]
    alive = alive_intervals([k for k, _ in kills], g.t)
    gt, gv = np.array([a for a, _ in gold], float), np.array([b for _, b in gold], float)
    out = []
    for T in (100, 200):
        gd = (lambda s: lambda t: float(np.interp(t, gt, gv)) * s)(1 if T == 100 else -1)
        win = (g.ended == T) if g.ended is not None else None
        r, mins = rows_for(T, P[T], P[300 - T], alive, kills, deaths, gd, jg[T].pid, win, D, N)
        out.append({"attempts": r, "mins": mins, "agent": _P is not None and T == at})
    return out


def sim_all(policy, games, seed0=0):
    with Pool(initializer=_init, initargs=(policy,)) as pool:
        return [x for r in pool.map(sim_game, range(seed0, seed0 + games)) for x in r]


def table(rows, label):
    L = [f"### {label}", "", "| 골드 상태 | 시도 | 바론 산 분당 | 가져감 | 뺏김 | 우리 사망 | 상대 사망 | 정글러 사망 | 시도 팀 승률 |", "|---|---|---|---|---|---|---|---|---|"]
    pc = lambda v: f"{v[0] * 100:.0f}% ({v[1] * 100:.0f}~{v[2] * 100:.0f})"
    for st in STATES:
        A = [a for r in rows for a in r["attempts"] if a["state"] == st]
        n, mins = len(A), sum(r["mins"][st] for r in rows)
        if not n:
            continue
        f = lambda k: wilson(sum(a[k] for a in A), n)
        ws = [a["win"] for a in A if a["win"] is not None]
        L.append(f"| {STATE_KO[st]} | {n} | {n / max(mins, 1):.3f} | {pc(f('took'))} | {pc(f('lost'))} | {np.mean([a['own_deaths'] for a in A]):.2f} | "
                 f"{np.mean([a['foe_deaths'] for a in A]):.2f} | {pc(f('jg_dead'))} | {pc(wilson(sum(ws), len(ws)))} |")
    return L + [""]


def diff_table(real, agent):
    """뒤질 때·비슷할 때·앞설 때 시도당 결과: 실제 합계 − 학습 정글러 (95% 구간, 정규 근사)."""
    L = ["### 시도당 결과 차이: 학습 정글러 − 실제 6,000판 (95% 구간)", "",
         "| 골드 상태 | 가져감 %p | 뺏김 %p | 우리 사망 | 상대 사망 | 정글러 사망 %p |", "|---|---|---|---|---|---|"]
    for st in STATES:
        R = [a for r in real for a in r["attempts"] if a["state"] == st]
        A = [a for r in agent for a in r["attempts"] if a["state"] == st]
        if not R or not A:
            continue
        cells = []
        for k, pct in (("took", 1), ("lost", 1), ("own_deaths", 0), ("foe_deaths", 0), ("jg_dead", 1)):
            x, y = np.array([float(a[k]) for a in A]), np.array([float(a[k]) for a in R])
            d = x.mean() - y.mean()
            se = math.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
            m = 100 if pct else 1
            cells.append(f"{d * m:+.{0 if pct else 2}f} ({(d - 1.96 * se) * m:+.{0 if pct else 2}f}~{(d + 1.96 * se) * m:+.{0 if pct else 2}f})")
        L.append(f"| {STATE_KO[st]} | " + " | ".join(cells) + " |")
    return L + [""]


def strata(real, agent, rule):
    """뒤질 때·비슷할 때 시도를 그 분의 적 사망 수(0 / 1 / 2명 이상)로 나눠 성공률 비교: 같은 상황에서도 AI가 더 잘 되면 시뮬이 덜 막는 것."""
    L = ["### 같은 상황끼리: 그 분 적 사망 수별 시도 결과(가져감 / 뺏김)", "",
         "| 골드 상태 | 적 사망 | 실제 시도 | 실제 가져감 | 실제 뺏김 | AI 시도 | AI 가져감 | AI 뺏김 | 규칙 봇 시도 | 규칙 봇 가져감 |", "|---|---|---|---|---|---|---|---|---|---|"]
    pc = lambda A, k: f"{wilson(sum(a[k] for a in A), len(A))[0] * 100:.0f}% ({wilson(sum(a[k] for a in A), len(A))[1] * 100:.0f}~{wilson(sum(a[k] for a in A), len(A))[2] * 100:.0f})" if A else "-"
    for st in ("even", "behind"):
        for lab, f in (("0명", lambda d: d == 0), ("1명", lambda d: d == 1), ("2명+", lambda d: d is not None and d >= 2)):
            sel = lambda rows: [a for r in rows for a in r["attempts"] if a["state"] == st and f(a.get("foe_dead"))]
            R, A, B = sel(real), sel(agent), sel(rule)
            L.append(f"| {STATE_KO[st]} | {lab} | {len(R)} | {pc(R, 'took')} | {pc(R, 'lost')} | {len(A)} | {pc(A, 'took')} | {pc(A, 'lost')} | {len(B)} | {pc(B, 'took')} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--policy", default=os.path.join(ROOT, "models", "stage25_late", "policy_latest.npz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "baron_minute.md"))
    a = ap.parse_args()
    os.environ["SIM_HORIZON"] = "2100"
    real1, real2 = real_all(("stage1",)), real_all(("apex",))
    real = real1 + real2
    rule = sim_all(None, a.games)
    pol = sim_all(a.policy, a.games)
    pol += sim_all(a.policy, a.games, seed0=a.games)   # 학습 정글러 쪽 표본을 두 배로
    L = ["# 바론 시도 근사(분 프레임): 실제 6,000판 vs 시뮬", "", __doc__.split("\n\n", 2)[2].strip(), "", "괄호는 95% 구간. 시뮬 승률은 35분 전에 끝난 경기만.", ""]
    L += table(real1, "실제 1단계 1,000판(26.20, 양 팀)")
    L += table(real2, "실제 추가 5,000판(챌린저·GM 시드, 26.21~26.23)")
    L += table(real, "실제 합계 6,000판")
    L += table(rule, f"시뮬 규칙 봇끼리({a.games}판)")
    L += table([r for r in pol if r["agent"]], f"시뮬 학습 정글러 쪽({os.path.relpath(a.policy, ROOT)})")
    L += table([r for r in pol if not r["agent"]], "시뮬 그 상대 규칙 봇 쪽")
    L += diff_table(real, [r for r in pol if r["agent"]])
    L += strata(real, [r for r in pol if r["agent"]], rule)
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
