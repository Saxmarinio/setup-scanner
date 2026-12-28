#!/usr/bin/env python3
"""Does break confidence mean anything, and is the one retest worth buying?

1. Day-k confidence -> move over the next 10 days, signed by break direction, in
   ATR, measured from that day's CLOSE (so 'already further away' is no help).
2. First retest: limit at the edge, stop 0.31 of the box back inside, target one
   box height, 60 bars, 0.15% costs.
Control for both: random days, same symbol, same side, same ATR geometry.
"""
import glob, os, sys, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from backtest_ranges import CFG, HOLD, exit_r
from detectors import ranges as rg
FWD = 10


def one(f):
    d = pd.read_csv(f).rename(columns=str.lower)
    if len(d) < 400 or d[["open", "high", "low", "close"]].isna().any().any() or (d.low <= 0).any(): return [], []
    d["datetime"] = pd.to_datetime(d["datetime"]); sym = os.path.basename(f).split(".")[0]
    rng = np.random.default_rng(zlib.crc32(sym.encode()))
    R = rg.run(d, rg.bounce_series(d, mult=CFG["bounce_atr_mult"], fixed=.08 if sym == "BTCUSDT" else None), **CFG["engine"])
    o, h, l, c = (d[k].values.astype(float) for k in ("open", "high", "low", "close"))
    a, n, mv, rt = R["atr"], len(c), [], []
    ctl = lambda s, m: [s * (c[q + FWD] - c[q]) / a[q] for q in rng.integers(60, n - FWD, m)]
    for r in R["ranges"]:
        for b in r["breaks"]:
            s = b["dir"]
            for k in (0, 2, 4):
                if len(b["path"]) > k:
                    i, cf = b["path"][k]
                    if i + FWD < n:
                        mv.append((sym, k, cf, s, "real", s * (c[i + FWD] - c[i]) / a[i], b["result"]))
                        mv += [(sym, k, cf, s, "random", x, None) for x in ctl(s, 4)]
        # EVERY break, with the edges as they stood that day. (Scoring only the
        # last break of each range silently drops most failures: it turned a
        # nothing into +0.4R when first written that way.)
        for b in r["breaks"]:
            s, i0 = b["dir"], b["i"]; e0 = b["hi"] if s > 0 else b["lo"]; H = b["hi"] - b["lo"]
            clear, conf = False, dict(map(tuple, b["path"]))
            for j in range(i0 + 1, min(i0 + 31, n - 1)):
                if j - 1 not in conf: break                # break already over
                x = l[j] if s > 0 else h[j]
                if clear and s * (x - e0) <= 0:
                    e = min(e0, o[j]) if s > 0 else max(e0, o[j]); sl, tp, A = e0 - s * .31 * H, e0 + s * H, a[j - 1]
                    if s * (e - sl) > .1 * A:
                        cf = conf[j - 1]
                        rt.append((sym, s, "real", cf, d.datetime[j], exit_r(o, h, l, c, j, s, e, sl, tp, True)))
                        for q in rng.integers(60, n - HOLD, 6):
                            rt.append((sym, s, "random", cf, d.datetime[j], exit_r(o, h, l, c, q, s, c[q], c[q] - (e - sl) / A * a[q], c[q] + (tp - e) / A * a[q], False)))
                    break
                clear = clear or s * (x - e0) > 0
    return mv, rt


def line(nm, X, col, rng=np.random.default_rng(1)):
    g = X.groupby(["sym", "arm"])[col].agg(["sum", "size"]).unstack(fill_value=0)
    S = [g.iloc[rng.integers(0, len(g), len(g))].sum() for _ in range(800)]
    q = np.percentile([s["sum", "real"] / s["size", "real"] - s["sum", "random"] / s["size", "random"] for s in S], [2.5, 97.5])
    re, ra = X[X.arm == "real"][col], X[X.arm == "random"][col]
    print(f"{nm:34s} n={len(re):5d}  real {re.mean():+.3f}  random {ra.mean():+.3f}  diff {re.mean() - ra.mean():+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]")


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: out = list(ex.map(one, sorted(glob.glob("data/spaghetti/1d/*.csv.gz")), chunksize=8))
    M = pd.DataFrame([r for x in out for r in x[0]], columns=["sym", "k", "conf", "side", "arm", "mv", "res"])
    T = pd.DataFrame([r for x in out for r in x[1]], columns=["sym", "side", "arm", "conf", "date", "R"])
    print("move over next 10 days, ATR")
    for k, nm in ((0, "first close"), (2, "3rd close"), (4, "5th close")):
        X = M[M.k == k]
        cuts = [(0, 100)] if k == 0 else [(0, 29), (30, 59), (60, 100)]
        for lo, hi in cuts:
            for s, w in ((1, "up"), (-1, "down")):
                line(f"{nm}, break {w}, conf {lo}-{hi}", X[(X.conf >= lo) & (X.conf <= hi) & (X.side == s)], "mv")
    print("first retest of the edge, R"); [line(w, T[T.side == s], "R") for s, w in ((1, "up"), (-1, "down"))]
    line("confidence under 50 beforehand", T[T.conf < 50], "R"); line("confidence 50+ beforehand", T[T.conf >= 50], "R")
    m = T[T.arm == "real"].date.median(); line("1st half", T[T.date <= m], "R"); line("2nd half", T[T.date > m], "R")
    f = M[(M.arm == "real") & M.res.notna()]
    print("break fails (%):", {(k, b): round(100 * (g.res == "failed").mean()) for (k, b), g in f.groupby(["k", pd.cut(f.conf, [-1, 29, 59, 100], labels=["low", "mid", "high"])], observed=True)})
