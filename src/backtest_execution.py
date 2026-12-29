#!/usr/bin/env python3
"""Same range setups, different trades: how much do entry, stop and exit matter?

A setup = price reaches the outer tenth of a live range (or 0.31 / 0.69). One per
visit; re-arms once price is back through the middle. Box edges are the ones
known the day before.
  entry  touch    limit at the level
         turn     first close in the trade's direction and above the last close, within 5 bars
         turn+dss the same, with DSS Bressert rolling out of its extreme
         break    stop order through the high (low) of the turn candle, next 3 bars
  stop   edge     0.5 ATR beyond the range edge
         wick     0.1 ATR beyond the low (high) made since the touch
         close    out at the first daily CLOSE beyond the edge (the user's break rule)
  exit   mid      all at the range middle
         far      all at 0.9 of the way across
         split    half at the middle, stop to entry, half at 0.9
         trail    no target: out on a close under the lowest low of the last 3 bars
Control: the same trade (same distances in ATR, same exit) from random days on the
same coin. Costs 0.15% round trip. R = distance to the stop; for `close`, to the
`edge` stop, so a bad close can cost more than 1R. 40 bars at most. A bar that
spans stop and target counts as the stop.
Everything is picked on trades before SPLIT and judged on trades after it.
"""
import glob, os, sys, zlib, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from backtest_ranges import CFG
from detectors import ranges as rg, oscillators as osc
HOLD, COST, SPLIT, NR = 40, .0015, "2025-01-01", 2
STOPS, EXITS = ("edge", "wick", "close"), ("mid", "far", "split", "trail")


def sim(o, h, l, c, j, s, e, sl, ce, t1, t2, ex, intrabar):
    """R multiple. sl = hard stop or None, ce = close-based edge or None; risk is set by the caller."""
    got, left, stop = 0., 1., sl
    for k in range(j if intrabar else j + 1, min(j + HOLD, len(c))):
        bad, good = (l[k], h[k]) if s > 0 else (h[k], l[k])
        if stop is not None and s * (bad - stop) <= 0:
            gap = k > j and s * (o[k] - stop) < 0
            return got + left * s * ((o[k] if gap else stop) - e)
        if k > j:
            if ex == "mid" and s * (good - t1) >= 0: return s * (t1 - e)
            if ex == "far" and s * (good - t2) >= 0: return s * (t2 - e)
            if ex == "split":
                if left == 1. and s * (good - t1) >= 0: got, left, stop = .5 * s * (t1 - e), .5, e
                if left == .5 and s * (good - t2) >= 0: return got + .5 * s * (t2 - e)
            if ex == "trail" and k >= j + 3:
                x = l[k - 3:k].min() if s > 0 else h[k - 3:k].max()
                if s * (c[k] - x) < 0: return s * (c[k] - e)
        if ce is not None and s * (c[k] - ce) < 0: return got + left * s * (c[k] - e)
    return got + left * s * (c[min(j + HOLD, len(c)) - 1] - e)


def one(f):
    d = pd.read_csv(f).rename(columns=str.lower)
    if len(d) < 400 or d[["open", "high", "low", "close"]].isna().any().any() or (d.low <= 0).any(): return []
    d["datetime"] = pd.to_datetime(d["datetime"]); sym = os.path.basename(f).split(".")[0]
    rng = np.random.default_rng(zlib.crc32(sym.encode()))
    R = rg.run(d, rg.bounce_series(d, mult=CFG["bounce_atr_mult"], fixed=.08 if sym == "BTCUSDT" else None), **CFG["engine"])
    o, h, l, c = (d[k].values.astype(float) for k in ("open", "high", "low", "close"))
    a, bl, bh, n, out = R["atr"], R["box_lo"], R["box_hi"], len(c), []
    D = np.asarray(osc.dss(d), float); T = d.datetime.values

    def trades(place, s, nm, j, e, wick, L, H, intrabar):
        A = a[j - 1] if intrabar else a[j]
        edge, W = (L, H - L) if s > 0 else (H, H - L)
        t1, t2 = edge + s * .5 * W, edge + s * .9 * W
        if s * (t1 - e) < .2 * A or j + 2 >= n: return
        for st in STOPS:
            if st == "wick" and wick is None: continue
            hard = wick - s * .1 * A if st == "wick" else edge - s * .5 * A
            risk = s * (e - hard)
            if risk < .15 * A: continue
            ce = edge if st == "close" else None
            for ex in EXITS:
                out.append((sym, place, s, nm, st, ex, "real", T[j], sim(o, h, l, c, j, s, e, None if ce is not None else hard, ce, t1, t2, ex, intrabar) / risk - COST * e / risk))
                for q in rng.integers(60, n - HOLD, NR):
                    z = a[q] / A; m = lambda x: c[q] + (x - e) * z
                    out.append((sym, place, s, nm, st, ex, "random", T[q], sim(o, h, l, c, q, s, c[q], None if ce is not None else m(hard), None if ce is None else m(ce), m(t1), m(t2), ex, False) / (risk * z) - COST * c[q] / (risk * z)))

    for r in R["ranges"]:
        stop_i = r["end_i"] if r["end_i"] is not None else n - 1
        for (place, u), s in itertools.product((("edge", 0.), ("0.31", .31)), (1, -1)):
            j, armed = r["est_i"] + 1, True
            while j < min(stop_i + 1, n - 2):
                L, H = bl[j - 1], bh[j - 1]
                if not np.isfinite(L): j += 1; continue
                edge = L if s > 0 else H; W = H - L
                lv, zone = edge + s * u * W, edge + s * (.1 if u == 0 else u) * W
                x = l[j] if s > 0 else h[j]
                if not armed:
                    armed = s * (c[j] - (L + H) / 2) > 0; j += 1; continue
                if s * (x - zone) > 0: j += 1; continue
                armed = False
                if s * (x - lv) <= 0:
                    trades(place, s, "touch", j, min(lv, o[j]) if s > 0 else max(lv, o[j]), None, L, H, True)
                for k in range(j, min(j + 5, n - 3)):
                    if s * (c[k] - edge) < 0: break           # closed out of the range: no trade
                    if s * (c[k] - o[k]) > 0 and s * (c[k] - c[k - 1]) > 0:
                        w = l[j:k + 1].min() if s > 0 else h[j:k + 1].max()
                        trades(place, s, "turn", k, c[k], w, L, H, False)
                        q = D[max(k - 4, 0):k + 1]
                        if s * (D[k] - D[k - 1]) > 0 and (q.min() <= 25 if s > 0 else q.max() >= 75):
                            trades(place, s, "turn+dss", k, c[k], w, L, H, False)
                        p = h[k] if s > 0 else l[k]
                        for m in range(k + 1, min(k + 4, n - 2)):
                            if s * ((h[m] if s > 0 else l[m]) - p) >= 0:
                                trades(place, s, "break", m, max(p, o[m]) if s > 0 else min(p, o[m]), w, L, H, True); break
                            if s * (c[m] - edge) < 0: break
                        break
                j += 1
    return out


if __name__ == "__main__":
    fs = sorted(glob.glob("data/spaghetti/1d/*.csv.gz"))
    with ProcessPoolExecutor(4) as ex: T = pd.DataFrame([r for x in ex.map(one, fs, chunksize=6) for r in x], columns="sym place side entry stop exit arm date R".split())
    T["R"] = T.R.clip(-5, 15); K = ["place", "entry", "stop", "exit"]
    T["late"] = T.date >= np.datetime64(SPLIT); T["month"] = T.date.dt.to_period("M")
    ctl = T[T.arm == "random"].groupby(K + ["side", "late"]).R.mean().rename("base")
    X = T[T.arm == "real"].join(ctl, on=K + ["side", "late"]); X["edge"] = X.R - X.base
    rng = np.random.default_rng(0)
    def ci(g):
        m = g.groupby("month").edge.agg(["sum", "size"]).values
        b = [m[rng.integers(0, len(m), len(m))].sum(0) for _ in range(800)]
        return np.percentile([v[0] / v[1] for v in b], [2.5, 97.5])
    row = lambda nm, g: print("%-34s n=%6d win %2.0f%%  R %+.3f  vs random %+.3f [%+.3f, %+.3f]" % (nm, len(g), 100 * (g.R > 0).mean(), g.R.mean(), g.edge.mean(), *ci(g)))
    print(T.sym.nunique(), "coins", T.date.min().date(), T.date.max().date(), "setups", len(X.drop_duplicates(["sym", "place", "side", "date"])))
    for k in K:
        print("--", k, "(averaged over the rest; stop excludes touch)")
        for v, g in (X if k != "stop" else X[X.entry != "touch"]).groupby(k): row("  " + v, g)
    g = X.groupby(K); E, Lt = X[~X.late].groupby(K), X[X.late].groupby(K)
    t = pd.DataFrame(dict(n=g.size(), early=E.R.mean(), late=Lt.R.mean(), e_edge=E.edge.mean(), l_edge=Lt.edge.mean(), n_late=Lt.size())).dropna()
    print("\nrange of results across %d trade designs: %+.2fR to %+.2fR" % (len(t), g.R.mean().min(), g.R.mean().max()))
    print("does a design good before 2025 stay good after? rank correlation %.2f" % t.e_edge.rank().corr(t.l_edge.rank()))
    print("\nbest 6 picked on pre-2025, then judged on 2025-26"); best = t.sort_values("e_edge", ascending=False).head(6); print(best.round(3).to_string())
    print("\nthe picks on unseen data")
    for q in best.index: row("  " + " / ".join(q), X[X.late & (X[K] == list(q)).all(axis=1)])
    print("\nworst 3 pre-2025"); print(t.sort_values("e_edge").head(3).round(3).to_string())
    print("\nedges only, best and worst entry/exit on all years"); z = t.loc["edge"].sort_values("e_edge"); print(pd.concat([z.tail(3), z.head(3)]).round(3).to_string())
    print("\nlong vs short, all designs"); [row("  " + w, X[X.side == s]) for s, w in ((1, "long"), (-1, "short"))]
