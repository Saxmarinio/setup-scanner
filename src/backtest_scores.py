#!/usr/bin/env python3
"""Does the 0-10 score say anything about what happens next?

Random past days on ~500 crypto pairs. The page's own code scores both sides
using only bars up to that day (no 4H, which the archive lacks); outcome is the
move over the next 10 days in ATR, signed by side. `edge` = the same less what
that side did on the average sampled day of the same month, so a falling market
does not flatter shorts. Intervals resample whole months, because coins move
together.

  python src/backtest_scores.py [days per coin]
"""
import glob, os, sys, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from backtest_ranges import CFG
from detectors import range_system as rs, ranges as rg
FWD = 10
C = dict(CFG)


def one(job):
    f, k = job
    d = pd.read_csv(f).rename(columns=str.lower)
    if len(d) < 450 or d[["open", "high", "low", "close"]].isna().any().any() or (d.low <= 0).any(): return []
    d["datetime"] = pd.to_datetime(d["datetime"]); sym = os.path.basename(f).split(".")[0]
    out = []
    for n in np.random.default_rng(zlib.crc32(sym.encode())).integers(400, len(d) - FWD, k):
        x = d.iloc[max(0, n - 1000):n].reset_index(drop=True)
        w = x.set_index("datetime").resample("W-SUN").agg(dict(open="first", high="max", low="min", close="last", volume="sum")).dropna().reset_index()
        b = rg.bounce_series(x, mult=C["bounce_atr_mult"], fixed=.08 if sym == "BTCUSDT" else None)
        A = rs.assess(sym, x, w.iloc[:-1], None, b, C, (x.datetime.iloc[-1] + pd.Timedelta(days=1)).date())
        mv = (d.close.iloc[n - 1 + FWD] - d.close.iloc[n - 1]) / A["atr"]
        for s, v, why in ((1, "long", "why_long"), (-1, "short", "why_short")):
            out.append((sym, x.datetime.iloc[-1], s, A["verdict"][v], A["verdict"]["side"] == s, s * mv, A["status"], [q[0] for q in A["verdict"][why] if q[1] > 0]))
    return out


def ci(g, rng):
    m = g.groupby("month").edge.agg(["sum", "size"]).values
    b = [m[rng.integers(0, len(m), len(m))].sum(0) for _ in range(1000)]
    return np.percentile([x[0] / x[1] for x in b], [2.5, 97.5])


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    with ProcessPoolExecutor(4) as ex:
        T = pd.DataFrame([r for x in ex.map(one, [(f, k) for f in sorted(glob.glob("data/spaghetti/1d/*.csv.gz"))], chunksize=6) for r in x],
                         columns=["sym", "date", "side", "score", "trade", "mv", "status", "why"])
    T["month"] = T.date.dt.to_period("M")
    T["mv"] = T.mv.clip(-8, 8)                         # one coin doing 40 ATR must not decide the answer
    T["edge"] = T.mv - T.groupby(["month", "side"]).mv.transform("mean")
    rng = np.random.default_rng(0)
    print(f"{T.sym.nunique()} coins, {len(T) // 2} days, {T.date.min():%Y-%m} to {T.date.max():%Y-%m}")
    show = lambda nm, g: len(g) > 30 and print("%-28s n=%5d  edge %+.2f [%+.2f, %+.2f] ATR  median %+.2f  right %.0f%%" % (nm, len(g), g.edge.mean(), *ci(g, rng), g.edge.median(), 100 * (g.mv > 0).mean()))
    for lo, hi in ((0, 1), (1, 3), (3, 5), (5, 7.5), (7.5, 10.1)): show(f"score {lo}-{min(hi, 10)}", T[(T.score >= lo) & (T.score < hi)])
    for s, w in ((1, "LONG calls (7.5+)"), (-1, "SHORT calls (7.5+)")): show(w, T[T.trade & (T.side == s)])
    print("by reason present:")
    for key in ("With the", "At the range", "At 0.", "Good side", "Holding", "Capped", "Broke up", "Broke down", "Range broke", "DSS", "Ehlers", "RSI div"):
        show("  " + key, T[T.why.map(lambda q: any(z.startswith(key) for z in q))])
