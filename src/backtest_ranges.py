#!/usr/bin/env python3
"""What are the raw range entries worth, before any confluence?

Every range the engine finds, traded as it was known at the time: limit at an
edge or at 0.31 / 0.69 on the first touch after the box is ESTABLISHED, stop
0.5 ATR beyond the extreme, out at the range midpoint. If a bar spans both stop
and target it counts as a stop. Costs 0.15% round trip.

`edge turn` is the same edge but WAITS: price reaches the outer tenth of the
box, then the first up-close (down-close for shorts) still inside the outer
third is bought at its close, stop 0.5 ATR beyond that wick.

`with bias` = side agrees with the weighted Y/M/W/D colour of the last closed
candles, as known that day.

Control: same symbol, side, stop distance and target distance (in ATR), entered
at the close of a random bar. Beating it means the LOCATION helped.

  python src/backtest_ranges.py [folder of daily csv.gz]
"""
import glob, os, sys, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.path.dirname(__file__))
from detectors import ranges as rg

HOLD, COST = 60, 0.0015
CFG = yaml.safe_load(open("config/ranges.yaml"))


def exit_r(o, h, l, c, j, side, e, sl, tp, same_bar):
    risk = side * (e - sl)
    for k in range(j if same_bar else j + 1, min(j + HOLD, len(c))):
        if side * ((l[k] if side > 0 else h[k]) - sl) <= 0: return -1 - COST * e / risk
        # on the fill bar the target may have printed BEFORE the fill: ignore it
        if k > j and side * ((h[k] if side > 0 else l[k]) - tp) >= 0:
            return side * (tp - e) / risk - COST * e / risk
    return side * (c[min(j + HOLD, len(c)) - 1] - e) / risk - COST * e / risk


def bias(d):
    s = np.zeros(len(d))
    for rule, w in (("Y", 5), ("M", 4), ("W-SUN", 3)):
        k = d.datetime.dt.to_period(rule)
        g = d.groupby(k).agg(o=("open", "first"), c=("close", "last"))
        s += w * k.map(np.sign(g.c - g.o).shift(1)).fillna(0).values.astype(float)
    return s + 2 * np.sign(d.close - d.open).shift(1).fillna(0).values   # + D, prior bar


def one(f):
    d = pd.read_csv(f).rename(columns=str.lower)
    if len(d) < 400 or d[["open", "high", "low", "close"]].isna().any().any() or (d.low <= 0).any(): return []
    d["datetime"] = pd.to_datetime(d["datetime"])
    sym = os.path.basename(f).split(".")[0]
    rng = np.random.default_rng(zlib.crc32(sym.encode()))
    R = rg.run(d, rg.bounce_series(d, mult=CFG["bounce_atr_mult"], fixed=.08 if sym == "BTCUSDT" else None), **CFG["engine"])
    o, h, l, c = (d[k].values.astype(float) for k in ("open", "high", "low", "close"))
    a, bl, bh, out = R["atr"], R["box_lo"], R["box_hi"], []
    B = bias(d)

    def record(nm, s, j, e, sl, tp, A, same_bar):
        x, y = s * (e - sl) / A, s * (tp - e) / A
        if x <= .1 or y <= .1: return
        out.append((sym, nm, s, "real", d.datetime[j], B[j] * s > 0, exit_r(o, h, l, c, j, s, e, sl, tp, same_bar)))
        for q in rng.integers(60, len(c) - HOLD, 6):
            out.append((sym, nm, s, "random", d.datetime[q], B[q] * s > 0,
                        exit_r(o, h, l, c, q, s, c[q], c[q] - s * x * a[q], c[q] + s * y * a[q], False)))
    for r in R["ranges"]:
        for nm, fr, s in (("edge", 0, 1), ("edge", 1, -1), ("0.31", .31, 1), ("0.31", .69, -1)):
            for j in range(r["est_i"] + 1, len(c) - 1):
                lo, hi = bl[j - 1], bh[j - 1]             # box as known the night before
                if not np.isfinite(lo): break
                e = lo + fr * (hi - lo)
                if s * (c[j - 1] - e) <= 0: continue      # must arrive from inside
                if s * ((l[j] if s > 0 else h[j]) - e) <= 0:
                    e = min(e, o[j]) if s > 0 else max(e, o[j])
                    A = a[j - 1]; sl = lo - .5 * A if s > 0 else hi + .5 * A; tp = (lo + hi) / 2
                    record(nm, s, j, e, sl, tp, A, True)
                    break
        for s in (1, -1):
            wick = None
            for j in range(r["est_i"] + 1, len(c) - 1):
                lo, hi = bl[j], bh[j]                      # acts at the close of j
                if not np.isfinite(lo): break
                H, x = hi - lo, l[j] if s > 0 else h[j]
                if wick is None and s * (x - (lo if s > 0 else hi)) <= .1 * H: wick = x
                if wick is None: continue
                wick = min(wick, x) if s > 0 else max(wick, x)
                depth = (c[j] - lo) / H if s > 0 else (hi - c[j]) / H
                if depth > .31: wick = None; continue
                if depth > 0 and s * (c[j] - o[j]) > 0 and s * (c[j] - c[j - 1]) > 0:
                    record("edge turn", s, j, c[j], wick - s * .5 * a[j], (lo + hi) / 2, a[j], False); break
    return out


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "data/spaghetti/1d"
    fs = sorted(glob.glob(os.path.join(src, "*.csv.gz")))
    with ProcessPoolExecutor(4) as ex:
        rows = [r for x in ex.map(one, fs, chunksize=8) for r in x]
    T = pd.DataFrame(rows, columns=["sym", "entry", "side", "arm", "date", "bias", "R"])
    T = T[np.isfinite(T.R)]
    print(f"{T.sym.nunique()} symbols, {T[T.arm == 'real'].date.min():%Y-%m} to {T.date.max():%Y-%m}")
    rng = np.random.default_rng(1)
    def line(nm, X):
        g = X.groupby(["sym", "arm"]).R.agg(["sum", "size"]).unstack(fill_value=0)
        S = [g.iloc[rng.integers(0, len(g), len(g))].sum() for _ in range(1000)]
        dif = [s["sum", "real"] / s["size", "real"] - s["sum", "random"] / s["size", "random"] for s in S]
        re, ra = X[X.arm == "real"].R, X[X.arm == "random"].R
        lo, hi = np.percentile(dif, [2.5, 97.5])
        print(f"{nm:22s} n={len(re):5d}  win {(re > 0).mean():5.1%}  mean {re.mean():+.3f}R   "
              f"random {ra.mean():+.3f}R   diff {re.mean() - ra.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for e in ("edge", "0.31", "edge turn"):
        for s, w in ((1, "long"), (-1, "short")):
            line(f"{e} {w}", T[(T.entry == e) & (T.side == s)])
        line(f"{e} with bias", T[(T.entry == e) & T.bias])
        line(f"{e} against bias", T[(T.entry == e) & ~T.bias])
    T = T[T.entry == "edge turn"]
    mid = T[T.arm == "real"].date.median()
    line("edge turn, 1st half", T[T.date <= mid]); line("edge turn, 2nd half", T[T.date > mid])


if __name__ == "__main__":
    main()
