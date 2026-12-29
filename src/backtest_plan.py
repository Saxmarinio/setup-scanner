#!/usr/bin/env python3
"""The user's range trade, corrected against their two BTC trades of June 2026.

  range   the box once established; before that the live swing: last confirmed pivot
          to the furthest price since (59.1k low -> 67.3k high)
  entry   limit at 0.31 / 0.5 / 0.69, an order block, 200D / 50W average or fork
          median ("touch"), or the first 4H close within 3 days of the touch with DSS
          Bressert or Ehlers' stochastic rolling out of its extreme ("osc")
  stop    1R = the distance to the range high (low), so the stop is as far the other way
  exits   next fib, the one after, the range high (low)
  add     a second unit at the range low (high), same stop
At the range high / low itself the stop is a % past it. 60 days at most; a candle
spanning stop and target counts as the stop; 0.10% round trip per unit.
Controls: random = same trade at a random moment within 60 days, same coin and side.
          fake   = same orders moved 0.35 to 1 ATR off, clear of every real level.
  python src/backtest_plan.py harvest bars.pkl trades.npz
"""
import os, pickle, sys, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from backtest_ranges import CFG
from detectors import oscillators as osc, pitchfork as pf, range_system as rs, ranges as rg, zones as zn
from detectors.compression import fractal_pivots
N, FEE = 360, .0010
FAST = os.environ.get("FAST")          # only what the frozen rule needs: limit entries in fresh swings
LAD = np.array([.31, .5, .69, 1.])


def daily_book(d, sym):
    """What was known at each daily close."""
    b = rg.bounce_series(d, mult=CFG["bounce_atr_mult"], fixed=.08 if sym == "BTCUSDT" else None)
    R = rg.run(d, b, **CFG["engine"]); n, a = len(d), R["atr"]
    c, h, l = (d[k].values.astype(float) for k in ("close", "high", "low"))
    seen, sw = set(), []
    for t, K in enumerate(R["known"]):
        for i, p, k in K:
            if (i, k) not in seen: seen.add((i, k)); sw.append(dict(i=i, p=p, t=k, known=t))
    obs = []
    for s, lo, hi, i, born, r in zn.all_blocks(d, swings=sw):
        x = c[born + 1:]; dead = np.nonzero(x < lo if s > 0 else x > hi)[0]
        obs.append((s, lo, hi, born, born + 1 + dead[0] if len(dead) else n))
    macro = rs.zigzag(d, min(.6, CFG["macro_mult"] * float(np.median(b[:250]))))[0]
    fr = {k: [(i + 3, x[i]) for i in fractal_pivots(x, 3, 3, w)] for k, x, w in ((1, h, "high"), (-1, l, "low"))}
    ma = {200: pd.Series(c).rolling(200).mean().values, 350: pd.Series(c).rolling(350).mean().values}
    # how far this coin usually travels in 5 days, in ATR, from its own last year
    up = np.array([(h[t + 1:t + 6].max() - c[t]) / a[t] if t + 5 < n else np.nan for t in range(n)])
    dn = np.array([(c[t] - l[t + 1:t + 6].min()) / a[t] if t + 5 < n else np.nan for t in range(n)])
    return dict(R=R, a=a, n=n, c=c, obs=obs, macro=macro, fr=fr, ma=ma, reach={1: up, -1: dn})


def median_at(pts, x):
    g = pf.geometry(*pts, "modified schiff")
    return pf.at(g, "median", x) if g else np.nan


def context(q):
    """Per 4H bar, from CLOSED candles only: colour of the last year, month, week, day and 4H, and DSS."""
    t = q.datetime; out = []
    for f in ("Y", "M", "W-SUN", "D"):
        k = t.dt.to_period(f); g = q.groupby(k).agg(o=("open", "first"), c=("close", "last"))
        out.append(k.map(np.sign(g.c - g.o).shift(1)).astype(float).fillna(0).values)
    out.append(np.sign(q.close - q.open).shift(1).fillna(0).values)
    return np.array(out).T, np.r_[np.nan, np.asarray(osc.dss(q), float)[:-1]]


class Week:
    """Brighter Data's question on the weekly candle: of past weeks that had a similar low (high) at this
    point, how many went on to reach a price? Distances from the weekly open, scaled by recent volatility."""
    def __init__(s, q):
        k = q.datetime.dt.to_period("W-SUN"); s.w = k.astype("category").cat.codes.values.astype(int)
        s.b = ((q.datetime - k.dt.start_time).dt.total_seconds() // 14400).astype(int).values
        n = s.w.max() + 1; H, L = np.full((n, 42), np.nan), np.full((n, 42), np.nan); O = q.groupby(s.w).open.first().values
        H[s.w, s.b], L[s.w, s.b] = q.high.values, q.low.values
        with np.errstate(all="ignore"):
            up = pd.DataFrame((H - O[:, None]) / O[:, None]).cummax(axis=1).ffill(axis=1).values; dn = pd.DataFrame((O[:, None] - L) / O[:, None]).cummax(axis=1).ffill(axis=1).values
        s.vol = pd.Series(up[:, -1] + dn[:, -1]).rolling(8).mean().shift(1).values; s.O = O
        s.up, s.dn = up / s.vol[:, None], dn / s.vol[:, None]

    def ask(s, j, side, tp, sl):
        w, b = s.w[j], s.b[j] - 1
        if w < 40 or b < 1: return np.nan, np.nan
        a = slice(max(8, w - 156), w); G, B = (s.up, s.dn) if side > 0 else (s.dn, s.up); v = s.O[w] * s.vol[w]
        near = np.argsort(np.abs(B[a, b] - B[w, b]))[:max(25, (w - a.start) // 3)]
        return (G[a, -1][near] >= side * (tp - s.O[w]) / v).mean(), (B[a, -1][near] >= side * (s.O[w] - sl) / v).mean()


def turns(x, lo=25, hi=75, w=5):
    """+1 where x rolls up out of its low zone, -1 where it rolls down out of its high zone."""
    x = pd.Series(x); d = x.diff()
    return np.where((d > 0) & (x.rolling(w).min() <= lo), 1, np.where((d < 0) & (x.rolling(w).max() >= hi), -1, 0))


def one(job):
    sym, q = job
    q = q.reset_index(drop=True); q["day"] = q.datetime.dt.floor("D")
    d = q.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")).reset_index().rename(columns=dict(day="datetime"))
    if len(d) < 500: return None
    B = daily_book(d, sym); R, a, rng = B["R"], B["a"], np.random.default_rng(zlib.crc32(sym.encode()))
    O, H, L, C = (q[k].values.astype(float) for k in ("open", "high", "low", "close")); m = len(C); dh, dl = d.high.values, d.low.values
    di = np.searchsorted(d.datetime.values, q.day.values) - 1          # last CLOSED day for each 4H bar
    bias, wk = context(q)[0], Week(q)
    osc4 = [np.asarray(f(q), float) for f in (osc.dss, osc.ehlers_stoch, osc.rsi)]; oscD = [np.asarray(f(d), float) for f in (osc.dss, osc.ehlers_stoch, osc.rsi)]
    tu4, tuD = [turns(x) for x in osc4[:2]], [turns(x) for x in oscD[:2]]
    last, rows, F, A, X, book, day0 = {}, [], [], [], [], [], -1

    def path(t, e, s, at, first):
        z = slice(t, t + N)
        f, v = ((H[z] - e), (e - L[z])) if s > 0 else ((e - L[z]), (H[z] - e))
        f, v, x = f / at, v / at, s * (C[z] - e) / at
        if first: f[0] = -9
        return f.astype("f2"), v.astype("f2"), x.astype("f2")

    def record(arm, how, k, s, J, e, first, at, T, S1, Ad, nc, tags, ph, t, rng_):
        p = path(J, e, s, at, first); F.append(p[0]); A.append(p[1]); X.append(p[2]); D, sc = di[J], at / e
        g = (np.nan, np.nan) if FAST else wk.ask(J, s, e * (1 + s * T[0] * sc), e * (1 - s * T[2] * sc)); o = lambda v: v if s > 0 else 100 - v
        rows.append((sym, k, s, how, arm, q.datetime.iloc[t], ph, nc, tags, *T, S1, Ad, sc, *(bias[J] * s), *(o(x[J - 1]) for x in osc4), *(o(x[D]) for x in oscD), *(x[J - 1] * s for x in tu4), *(x[D] * s for x in tuD), *g, J, e, *rng_, di[t] - rng_[3]))

    for t in range(12, m - N - 1):
        D = di[t]
        if D < 250: continue
        if D != day0:
            day0, book = D, []
            lo, hi, ph = R["box_lo"][D], R["box_hi"][D], "established"; ends = (-1, -1); piv = [z for z in R["known"][D] if z[0] <= D]
            if not np.isfinite(lo):
                if not piv: continue
                i, p, w = piv[-1]; ph = "new swing"
                x = i + int(dh[i:D + 1].argmax() if w == "L" else dl[i:D + 1].argmin()); ends = (i, x)
                lo, hi = (p, dh[i:D + 1].max()) if w == "L" else (dl[i:D + 1].min(), p)
            W, at = hi - lo, a[D]
            if W < 1.5 * at or not lo < B["c"][D] < hi: continue
            meds = [median_at([z[:2] for z in piv[-3:]], D + 1)] if len(piv) >= 3 else []
            mp = [(z["i"], z["p"]) for z in B["macro"] if z["known"] <= D][-3:]
            if len(mp) == 3: meds.append(median_at(mp, D + 1))
            live = [z for z in B["obs"] if z[3] <= D < z[4]]
            for s in (1, -1):
                u = lambda y: np.log(y / lo) / np.log(hi / lo) if s > 0 else np.log(hi / y) / np.log(hi / lo)     # the user's fibs are on a LOG scale
                px = lambda f: lo * (hi / lo) ** f if s > 0 else hi * (lo / hi) ** f
                conf = [("ob", z[2] if s > 0 else z[1]) for z in live if z[0] == s] + [("ma", B["ma"][k][D]) for k in B["ma"]] + [("fork", y) for y in meds]
                conf = [(k, y) for k, y in conf if np.isfinite(y) and y > 0]
                near = lambda y: {k for k, v in conf if abs(v - y) <= .3 * at}
                lv = [("edge", px(0.)), ("0.31", px(.31)), ("0.5", px(.5))]
                lv += [(k, y) for k, y in conf if .04 < u(y) < .56 and all(abs(y - v) > .3 * at for _, v in lv)]
                real = [v for _, v in lv] + [v for _, v in conf]
                for k, y in lv:
                    f = LAD[LAD > max(u(y) + .1, .4 if k == "edge" else 0)]; f = [f[0], f[1], 1.]
                    T = [s * (px(z) - y) for z in f]; tg = near(y) - ({k} if k in ("ob", "ma", "fork") else set())
                    it = (s, T, s * (y - px(0.)), len(tg), "+".join(sorted(near(y))), at, ph, (lo, hi, *ends)); book.append(("real", k, y, *it))
                    if k != "edge":
                        for _ in range(12):
                            v = y + rng.choice([-1, 1]) * rng.uniform(.35, 1.) * at
                            if .04 < u(v) < .62 and min(abs(v - r) for r in real) > .3 * at: book.append(("fake", k, v, *it)); break
        for arm, k, y, s, T, Ad, nc, tags, at, ph, rng_ in book:
            if s * (C[t - 1] - y) <= 0 or s * ((L[t] if s > 0 else H[t]) - y) > 0 or t < last.get((arm, k, s), -99) + 18: continue
            if s * ((H[t - 12:t].max() if s > 0 else L[t - 12:t].min()) - y) < .4 * T[0]: continue     # must have come from somewhere
            last[(arm, k, s)] = t
            e = min(y, O[t]) if s > 0 else max(y, O[t]); ent = [("touch", t, e, True)]
            if FAST and ph != "new swing": continue
            for j in range(t, t if FAST else min(t + 18, m - N - 1)):
                if s * (C[j] - y) < -T[2]: break
                if any(x[j] == s for x in tu4):
                    if s * (C[j] - y) < .4 * T[0]: ent.append(("osc", j + 1, C[j], False))
                    break
            for how, J, e, first in ent:
                g = s * (y - e); T_, S1, Ad_ = [(z + g) / at for z in T], (.01 * y) / at, (Ad - g) / at
                record(arm, how, k, s, J, e, first, at, T_, S1, Ad_, nc, tags, ph, t, rng_)
                if arm == "real":
                    z = int(rng.integers(max(80, t - 360), min(m - N - 1, t + 360))); w = a[max(di[z], 20)]
                    record("random", how, k, s, z + 1, C[z], False, w, T_, S1, Ad_, nc, tags, ph, t, rng_)
    return rows, np.array(F), np.array(A), np.array(X)


COL = "sym place side how arm date phase conf tags T1 T2 T3 pct1 add atrp bY bM bW bD b4 dss4 ehl4 rsi4 dssD ehlD rsiD tdss4 tehl4 tdssD tehlD pTP pSL J e rlo rhi i0 i1 gap".split()


def harvest(src, dst):
    o = pickle.load(open(src, "rb"))
    with ProcessPoolExecutor(int(os.environ.get("PROCS", 5))) as ex: Z = [z for z in ex.map(one, o.items()) if z and len(z[0])]
    T = pd.DataFrame([r for z in Z for r in z[0]], columns=COL)
    T.to_pickle(dst + ".pkl"); np.savez(dst, *[np.concatenate([z[i] for z in Z]) for i in (1, 2, 3)])
    print(len(o), "coins", T.groupby(["arm", "how"]).size().to_dict(), T.date.min().date(), T.date.max().date())


def first(m):
    return np.where(m.any(1), m.argmax(1), 9999)


def play(P, T, S, w=(.5, .25, .25), be=1, add=None, fee=FEE):
    """R per trade on planned risk. T = three target distances, be = stop to entry after that many targets (0 never),
    add = distance of a second equal unit, only before the first target."""
    F, A, X, atrp = P; k = np.arange(F.shape[1])[None]; S = np.asarray(S, "f4")
    tk = [first(F >= t[:, None]) for t in T]; s0 = first(A >= S[:, None]); end, lvl = s0.copy(), -S
    if be:
        b = tk[be - 1]; s1 = first((A >= 0) & (k > b[:, None])); m = (b < s0) & (s1 <= s0) & (s1 < 9999); end = np.where(m, s1, s0); lvl = np.where(m, 0., -S)
    out = np.where(end == 9999, X[:, -1].astype("f4"), lvl)                       # where the unsold part goes out
    hit = [(t < end) for t in tk]; left = 1 - sum(h * v for h, v in zip(hit, w)); got = sum(h * v * t for h, v, t in zip(hit, w, T)) + left * out
    r, risk = got - fee / atrp, S
    if add is not None:
        a = first(A >= np.maximum(add, 0)[:, None]); ok = (a <= end) & (a < tk[0]) & (a < 9999) & (add > 0) & (add < S)
        r = r + np.where(ok, got + add - fee / atrp, 0.); risk = S + np.where((add > 0) & (add < S), S - add, 0.)
    return r / risk


class Bench:
    def __init__(s, p):
        z = np.load(p); s.T = T = pd.read_pickle(p + ".pkl"); s.Z = [z[k] for k in z.files]; s.rng = np.random.default_rng(0)
        T["late"] = T.date >= "2025-01-01"; T["m"] = T.date.dt.to_period("M")
        T["M+W+D"] = (T.bM > 0) & (T.bW > 0) & (T.bD > 0); T["agree"] = (T[["bY", "bM", "bW", "bD", "b4"]] > 0).sum(axis=1)

    def run(s, mask, stop=1., pct=1.5, edge_r=None, add=False, **kw):
        T = s.T[mask]; i = np.nonzero(mask.values)[0]; E = (T.place == "edge").values; T3 = T.T3.values
        S = np.where(E, T.pct1.values * pct + np.maximum(0, T["add"].values * -1) if edge_r is None else T3 * edge_r, T3 * stop)
        return T.assign(R=play([z[i] for z in s.Z] + [T.atrp.values], [T.T1.values, T.T2.values, T3], np.maximum(S, .1), add=T["add"].values if add else None, **kw))

    def vs(s, r, b):
        M = pd.concat([x.groupby("m").R.agg(["sum", "size"]) for x in (r, b)], axis=1).fillna(0).values
        B = np.array([M[s.rng.integers(0, len(M), len(M))].sum(0) for _ in range(500)]); return r.R.mean() - b.R.mean(), *np.percentile(B[:, 0] / B[:, 1] - B[:, 2] / B[:, 3], [2.5, 97.5])

    def say(s, nm, X):
        r, b, f = (X[X.arm == k] for k in ("real", "random", "fake"))
        if len(r) < 40: return print(f"{nm:36s} n={len(r)} (too few)")
        t = f"{nm:36s} n={len(r):6d} win {100 * (r.R > 0).mean():2.0f}% R {r.R.mean():+.3f} (to 2024 {r[~r.late].R.mean():+.3f}, 25-26 {r[r.late].R.mean():+.3f}) random {'%+.3f [%+.3f,%+.3f]' % s.vs(r, b)}"
        print(t + (" fake %+.3f [%+.3f,%+.3f]" % s.vs(r, f) if len(f) > 40 else ""))


if __name__ == "__main__": harvest(*sys.argv[2:4])
