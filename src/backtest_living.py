#!/usr/bin/env python3
"""The user's range system on the living range (detectors/living_range.py), 4H candles.
0 = range low, 1 = range high, log fibs. Long at 0 / 0.31 / 0.5 / 0.69, short at 1 / 0.69 / 0.5 / 0.31, or at an order block.
Targets: from an edge 0.69 (0.31), then 0.5, then the far side; inside, the next fib, the one after, the far side.
50 / 25 / 25, stop to entry after the first. Stop: at an edge 1.5% past the pivot, inside 1R = the far side.
  python src/backtest_living.py bars.pkl out.npz"""
import os, pickle, sys, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import backtest_plan as bp
from detectors import living_range as lr, oscillators as osc
N = bp.N
TG = {"edge": (.31, .5, 1.), "0.31": (.5, .69, 1.), "0.5": (.69, .75, 1.), "0.69": (.75, 1., 1.)}      # as seen by a long
COL = "sym place side arm date J e lo hi start phase age local shape lines into moved visits tags T1 T2 T3 S atrp bM bW bD dss4 ehl4 dssD ehlD tdss4 tehl4 tdssD tehlD".split()


def visits(h, l, y, s, W):
    """How many separate times price has already come to y from the trade's side."""
    n, away, near, off = 0, True, .04 * W, .15 * W
    for a in (l if s > 0 else h):
        g = s * np.log(a / y)
        if away and g <= near: n += 1; away = False
        elif not away and g > off: away = True
    return n


def one(job):
    sym, q = job; q = q.reset_index(drop=True); q["day"] = q.datetime.dt.floor("D")
    d = q.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")).reset_index().rename(columns=dict(day="datetime"))
    if len(d) < 400: return None
    B = bp.daily_book(d, sym); a, rng = B["a"], np.random.default_rng(zlib.crc32(sym.encode())); bounce = bp.rg.bounce_series(d, mult=bp.CFG["bounce_atr_mult"], fixed=.08 if sym == "BTCUSDT" else None)
    dh, dl = d.high.values, d.low.values; days, _ = lr.run(d.open.values, dh, dl, d.close.values, np.broadcast_to(bounce, len(d)))
    O, H, L, C = (q[k].values.astype(float) for k in ("open", "high", "low", "close")); m = len(C); di = np.searchsorted(d.datetime.values, q.day.values) - 1
    bias = bp.context(q)[0]; o4 = [np.asarray(f(q), float) for f in (osc.dss, osc.ehlers_stoch)]; oD = [np.asarray(f(d), float) for f in (osc.dss, osc.ehlers_stoch)]; t4, tD = [bp.turns(x) for x in o4], [bp.turns(x) for x in oD]
    rows, F, A, X, last, book, day0 = [], [], [], [], {}, [], -1

    def record(arm, k, s, J, e, first, at, T, S, z, v, tags, t):
        w = slice(J, J + N); f, u = ((H[w] - e), (e - L[w])) if s > 0 else ((e - L[w]), (H[w] - e)); f, u = f / at, u / at
        if first: f[0] = -9
        F.append(f.astype("f2")); A.append(u.astype("f2")); X.append((s * (C[w] - e) / at).astype("f2")); D = di[J]; g = lambda y: y if s > 0 else 100 - y
        rows.append((sym, k, s, arm, q.datetime.iloc[t], J, e, z["lo"], z["hi"], z["start"], z["phase"], z["age"], z["local"], z["shape"] * s, z["lines"], z["first"] * s, z["moved"], v, tags, *T, S, at / e,
                     *(bias[J][1:4] * s), *(g(x[J - 1]) for x in o4), *(g(x[D]) for x in oD), *(x[J - 1] * s for x in t4), *(x[D] * s for x in tD)))

    for t in range(12, m - N - 1):
        D = di[t]
        if D < 200: continue
        if D != day0:
            day0, book, z = D, [], days[D]
            if z is None or z["out"]: continue                                             # no range, or price is outside it
            lo, hi = z["lo"], z["hi"]; W = np.log(hi / lo); at = a[D]
            if hi - lo < 2 * at: continue
            live = [b for b in B["obs"] if b[3] <= D < b[4]]; wl, wh = dl[z["start"]:D + 1].min(), dh[z["start"]:D + 1].max()
            for s in (1, -1):
                px = (lambda f: lr.fib(lo, hi, f)) if s > 0 else (lambda f: lr.fib(lo, hi, 1 - f)); obs = [b[2] if s > 0 else b[1] for b in live if b[0] == s]
                obs = [y for y in obs if lo < y < hi]; lv = [("edge", px(.02)), ("0.31", px(.31)), ("0.5", px(.5)), ("0.69", px(.69))]
                u = lambda y: lr.pos(lo, hi, y) if s > 0 else 1 - lr.pos(lo, hi, y)
                far = [("ob", y) for y in obs if u(y) < .6 and all(abs(y - v) > .3 * at for _, v in lv)]; real = [v for _, v in lv + far]
                w = wl if s > 0 else wh; e0 = px(0.); piv = w if abs(np.log(w / e0)) < .15 * W else e0
                for k, y in lv + far:
                    tg = TG[k] if k != "ob" else next(TG[n] for n, f in (("edge", .2), ("0.31", .4), ("0.5", 1.)) if u(y) < f)
                    T = [s * (px(f) - y) for f in tg]; edge = u(y) < .1; S = s * (y - piv * (1 - s * .015)) if edge else T[2]
                    tags = "ob" if k == "ob" or any(abs(b - y) <= .3 * at for b in obs) else ""
                    book.append(("real", k, y, s, T, S, tags, at, z, dl[z["start"]:D + 1], dh[z["start"]:D + 1], W))
                    for _ in range(12):
                        v = y + rng.choice([-1, 1]) * rng.uniform(.35, 1.) * at
                        if not edge and .1 < u(v) < .8 and min(abs(v - r) for r in real) > .3 * at: book.append(("fake", k, v, s, T, S, tags, at, z, None, None, W)); break
        for arm, k, y, s, T, S, tags, at, z, ll, hh, W in book:
            if s * (C[t - 1] - y) <= 0 or s * ((L[t] if s > 0 else H[t]) - y) > 0 or t < last.get((arm, k, s), -99) + 18: continue
            if s * ((H[t - 12:t].max() if s > 0 else L[t - 12:t].min()) - y) < .4 * T[0]: continue
            last[(arm, k, s)] = t; e = min(y, O[t]) if s > 0 else max(y, O[t]); g = s * (y - e); T_ = [(v + g) / at for v in T]; S_ = (S - g) / at
            if S_ < .1: continue
            record(arm, k, s, t, e, True, at, T_, S_, z, visits(hh, ll, y, s, W) if arm == "real" else -1, tags, t)
            if arm == "real":
                j = int(rng.integers(max(80, t - 360), min(m - N - 1, t + 360))); record("random", k, s, j + 1, C[j], False, a[max(di[j], 20)], T_, S_, z, -1, tags, t)
    return rows, np.array(F), np.array(A), np.array(X)


class Bench(bp.Bench):
    def __init__(s, p):
        z = np.load(p); s.T = T = pd.read_pickle(p + ".pkl"); s.Z = [z[k] for k in z.files]; s.rng = np.random.default_rng(0); T["late"] = T.date >= "2025-01-01"; T["m"] = T.date.dt.to_period("M")
    def go(s, mask, stop=1., be=1, w=(.5, .25, .25), fee=bp.FEE):
        T = s.T[mask]; i = np.nonzero(mask.values)[0]
        return T.assign(R=bp.play([z[i] for z in s.Z] + [T.atrp.values], [T.T1.values, T.T2.values, T.T3.values], T.S.values * stop, be=be, w=w, fee=fee))
    def line(s, nm, X):
        r, b, f = (X[X.arm == k] for k in ("real", "random", "fake"))
        if len(r) < 40: return print(f"{nm:44s} n={len(r)} (too few)")
        v = s.vs(r, b); y = r.groupby(r.date.dt.year).R.mean()
        print(f"{nm:44s} n={len(r):5d} win {100 * (r.R > 0).mean():2.0f}% R {r.R.mean():+.3f} | vs random {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]" + (" | vs fake %+.3f [%+.3f,%+.3f]" % s.vs(r, f) if len(f) > 40 else " " * 33) + " | " + " ".join(f"{k % 100}:{x:+.2f}" for k, x in y.items()))


if __name__ == "__main__":
    o = pickle.load(open(sys.argv[1], "rb"))
    with ProcessPoolExecutor(int(os.environ.get("PROCS", 4))) as ex: Z = [z for z in ex.map(one, o.items()) if z and len(z[0])]
    T = pd.DataFrame([r for z in Z for r in z[0]], columns=COL); T.to_pickle(sys.argv[2] + ".pkl"); np.savez(sys.argv[2], *[np.concatenate([z[i] for z in Z]) for i in (1, 2, 3)]); print(len(o), "coins", T.arm.value_counts().to_dict())
