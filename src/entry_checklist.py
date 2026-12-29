#!/usr/bin/env python3
"""Stage 3: all signals together, and the user's own rules as a checklist.  entry_checklist.py a b c   (outputs of entry_signals.py harvest; use the same entry type in all three)"""
import sys, numpy as np, pandas as pd
rng = np.random.default_rng(0); cut = pd.Timestamp("2025-01-01"); E = [pd.read_pickle(p) for p in sys.argv[1:4]]; Q = []
for x in E: Q.append(x[x.place != "edge"].reset_index(drop=True))
A, B, C = Q; F = list(A.columns[list(A.columns).index("4H_body"):list(A.columns).index("is_long") + 1])
def ci(x, y=None, c="R"):
    g = x.groupby(x.date.dt.to_period("M"))[c].agg(["sum", "size"]).values
    if not len(g): return "none"
    b = g[rng.integers(0, len(g), (600, len(g)))].sum(1); return "%+.3f [%+.3f,%+.3f] n%5d" % (x[c].mean(), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5]), len(x))
tr = A[A.date < cut]; prep = lambda T: T[F].rank(pct=True).fillna(.5).values - .5; X, y = prep(tr), tr.R.clip(-1.2, 4).values; y = y - y.mean(); print("ALL 320 TOGETHER, learned on 2022-24: result of the 20% it likes best, and least")
for lam in (300, 3000):
    w = np.linalg.solve(X.T @ X + lam * np.eye(len(F)), X.T @ y)
    for n, T in (("same coins 25-26", A[A.date >= cut]), ("other coins 25-26", B[B.date >= cut]), ("2018-21", C)): s = prep(T) @ w; print(f"  strength {lam:5d} {n:18s} best {ci(T[s >= np.quantile(s, .8)])}   worst {ci(T[s <= np.quantile(s, .2)])}")
def rules(T):
    m = T.age % 30; m6 = T.age % 60; new = T.phase == "early"; db, de, hb, he = T.D_bressert, T.D_ehlers, T["4H_bressert"], T["4H_ehlers"]; f = lambda x, s: np.where(T.side > 0, x, x)
    return {"fresh level (0-1 earlier visits)": T.visits <= 1, "new range: only the 0.5, not the 0.69": ~(new & (T.place == "0.69")), "not within 5 days of a 30-day line": ~((T.age >= 25) & ((m >= 25) | (m <= 1))), "not within 10 days of a 60-day line": ~((T.age >= 50) & ((m6 >= 50) | (m6 <= 1))), "range not sloping against you": T.slope >= 0, "daily Bressert or Ehlers low": (db <= 30) | (de <= 30), "daily Bressert and Ehlers rising": (T.D_bressert_change > 0) & (T.D_ehlers_change > 0), "4H Bressert and Ehlers rising": (T["4H_bressert_change"] > 0) & (T["4H_ehlers_change"] > 0), "BTC 20-day trend with you": T.btc_20d > 0, "above the 200-day-ish trend (BTC)": T.btc_vs_200d > 0, "coin's 60-day trend with you": T.D_slope_60 > 0}
print("\nYOUR RULES one at a time: R when the rule is met minus when it is not (close-back entry), three data sets")
def dif(T, k):
    k = np.asarray(k); M = T.date.dt.to_period("M"); g = pd.DataFrame(dict(a=T.R * k, n=k * 1., b=T.R * ~k, z=(~k) * 1., m=M)).groupby("m").sum().values; b = g[rng.integers(0, len(g), (600, len(g)))].sum(1); f = lambda v: v[..., 0] / v[..., 1] - v[..., 2] / v[..., 3]; return "%+.3f [%+.3f,%+.3f]" % (f(g.sum(0)), *np.percentile(f(b), [2.5, 97.5]))
U = [rules(T) for T in Q]
for r in U[0]: print(f"  {r:40s}", " | ".join(dif(T, u[r]) for T, u in zip(Q, U)))
trio = ["fresh level (0-1 earlier visits)", "daily Bressert and Ehlers rising", "not within 10 days of a 60-day line"]
print("\nTHE THREE THAT POINT THE SAME WAY EVERYWHERE, stacked")
for n, T, u in zip(("109 coins 22-26", "207 coins 22-26", "97 coins 18-21"), Q, U):
    k = sum(np.asarray(u[r]) * 1 for r in trio); print(f"  {n:16s}", " | ".join(f"{j} met {ci(T[k == j])}" for j in range(4))); T["k"] = k
print("  by level, all three met:"); [print(f"    {pl:5s}", " | ".join(ci(T[(T.k == 3) & (T.place == pl)]) for T in Q)) for pl in ("0.31", "0.5", "0.69")]
print("  share of coins better off with all 3 than without (10+ of each):", " | ".join("%.0f%% of %d" % (100 * np.mean(v), len(v)) for v in [[g[g.k == 3].R.mean() > g[g.k < 3].R.mean() for _, g in T.groupby("sym") if (g.k == 3).sum() >= 10 and (g.k < 3).sum() >= 10] for T in Q]))
Bt = pd.concat([T[T.sym == "BTCUSDT"] for T in (A, C)]); print("  BTC: all three", len(Bt[Bt.k == 3]), "%+.3f" % Bt[Bt.k == 3].R.mean(), " rest", len(Bt[Bt.k < 3]), "%+.3f" % Bt[Bt.k < 3].R.mean())
yr = pd.concat([A, C], ignore_index=True); print("  by year, first and third sets:", " ".join(f"{y}:{g.R.mean():+.2f}" for y, g in yr[yr.k == 3].groupby(yr.date.dt.year)))
print("\nNEW RANGE, first swing's pullback only:  0.5 against 0.69"); [print("  ", n, "0.5", ci(T[f & (T.place == "0.5")]), "  0.69", ci(T[f & (T.place == "0.69")])) for n, T in zip("ABC", Q) for f in [(T.phase == "early") & T.swing]]
