"""판 흐름에 따른 용 가치: 1,000판 분 m 상태로 승리 로지스틱 회귀, 용 차이에 판 흐름 상호작용을 넣는다.

    python tools/dragon_context_fit.py
기본: 골드·경험치·용·유충·전령 차(블루−레드). 상호작용: 용 차 × |골드 차|(천), 용 차 × 양 팀 킬 합(10킬 단위).
게임 단위 부트스트랩 95% 구간.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sim.stage6 import RealMatch, load_compact


def rows_at(m, ms):
    X, y, gid = [], [], []
    for gi, mm in enumerate(ms):
        rm = RealMatch(mm)
        if not rm.valid or len(rm.frames) <= m or mm["duration"] <= m * 60:
            continue
        d = rm.diffs(m)
        kills = sum(1 for k in rm.kills if k[0] <= m * 60000)
        g = d["gold"] / 1000
        X.append([1, g, d["xp"] / 1000, d["dragons"], d["grubs"], d["heralds"], d["dragons"] * abs(g), d["dragons"] * kills / 10])
        y.append(mm["win100"])
        gid.append(gi)
    return np.array(X, float), np.array(y, float), np.array(gid)


def logit(X, y, l2=1e-3):
    w = np.zeros(X.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) / len(y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def main():
    ms = load_compact()
    names = ["const", "gold", "xp", "dragons", "grubs", "heralds", "drag×|gold|", "drag×kills/10"]
    rng = np.random.default_rng(0)
    for m in (8, 10, 12, 14, 17, 20):
        X, y, gid = rows_at(m, ms)
        w = logit(X, y)
        B = []
        for _ in range(300):
            i = rng.integers(0, len(y), len(y))
            B.append(logit(X[i], y[i]))
        B = np.array(B)
        lo, hi = np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0)
        print(f"{m}분 n={len(y)}  " + "  ".join(f"{n} {a:+.3f}({l:+.2f}~{h:+.2f})" for n, a, l, h in zip(names[3:], w[3:], lo[3:], hi[3:])))
        # 칸별 용 계수: |골드 차| 0, 2, 4천 · 킬 10/20
        for ag in (0, 2, 4):
            for k in (10, 20):
                c = w[3] + w[6] * ag + w[7] * k / 10
                cs = B[:, 3] + B[:, 6] * ag + B[:, 7] * k / 10
                print(f"    |골드차| {ag}천, 킬 {k}: 용 1개 로그오즈 {c:+.3f} ({np.percentile(cs, 2.5):+.2f}~{np.percentile(cs, 97.5):+.2f}), 골드 환산 {1000 * c / w[1]:.0f}")


if __name__ == "__main__" and "--pooled" not in sys.argv:
    main()


def pooled(minutes=range(10, 21), boots=200):
    """분마다 따로 둔 기본 계수 + 분 공통 상호작용(용×|골드 차|, 용×킬/10). 게임 단위 부트스트랩."""
    ms = load_compact()
    blocks = []
    for m in minutes:
        X, y, gid = rows_at(m, ms)
        blocks.append((m, X, y, gid))
    nb = len(blocks)
    base_k = 6
    def build(sel=None):
        XX, YY = [], []
        for bi, (m, X, y, gid) in enumerate(blocks):
            idx = np.arange(len(y)) if sel is None else np.concatenate([np.where(gid == g)[0] for g in sel if (gid == g).any()] or [np.array([], int)])
            Z = np.zeros((len(idx), nb * base_k + 2))
            Z[:, bi * base_k:(bi + 1) * base_k] = X[idx, :6]
            Z[:, -2:] = X[idx, 6:8]
            XX.append(Z); YY.append(y[idx])
        return np.vstack(XX), np.concatenate(YY)
    X, y = build()
    w = logit(X, y)
    games = np.unique(np.concatenate([b[3] for b in blocks]))
    rng = np.random.default_rng(1)
    B = []
    for _ in range(boots):
        Xb, yb = build(rng.choice(games, len(games)))
        B.append(logit(Xb, yb)[-2:])
    B = np.array(B)
    print("분 공통 상호작용:", f"용×|골드 차|(천) {w[-2]:+.3f} ({np.percentile(B[:,0],2.5):+.3f}~{np.percentile(B[:,0],97.5):+.3f})",
          f"용×킬/10 {w[-1]:+.3f} ({np.percentile(B[:,1],2.5):+.3f}~{np.percentile(B[:,1],97.5):+.3f})")
    return w


if __name__ == "__main__" and "--pooled" in sys.argv:
    pooled()
