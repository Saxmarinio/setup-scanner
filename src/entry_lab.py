#!/usr/bin/env python3
"""Stage 1: price tags one of the user's levels. Which way of entering is best?   entry_lab.py harvest bars.pkl out.pkl [every nth coin] [before] | report a b c
limit   resting order at the level              close   first 4H close back on the right side
turn    4H close back AND beyond the last bar   daily   first daily close back on the right side
sweep   goes 0.25 ATR through, then 4H close back       stoch   4H close back with 4H Bressert or Ehlers turning out of its extreme
Each with the 1R stop (wide) or just past the lowest wick since the tag (tight). Same targets. Stop never moved. Fees in.
Placebos: the same entry rule at a level the user would not use (fake), and the same distances from a random bar (random)."""
import os, pickle, sys, warnings, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import backtest_plan as bp, target_odds as to
from backtest_living import TG, visits
from detectors import living_range as lr, oscillators as osc
warnings.filterwarnings("ignore"); N, W3 = 360, (.5, .25, .25); HOW = ("limit", "close", "turn", "daily", "sweep", "stoch"); WAIT = dict(close=12, turn=12, daily=18, sweep=18, stoch=18)
COL = "sym arm place side how stop date t c J e S T1 T2 T3 at R phase age start visits slope swing lo hi".split()


def result(H, L, C, J, first, s, e, T, S):
    """R with a fixed stop. T, S are price distances. On the entry bar of a resting order only the stop can be hit."""
    a, b = (H[J:J + N] - e, e - L[J:J + N]) if s > 0 else (e - L[J:J + N], H[J:J + N] - e); x = b >= S; k = int(x.argmax()) if x[:].any() else N; got, left = 0., 1.
    f = a[:k].copy()
    if first and len(f): f[0] = -1e18
    m = f.max() if len(f) else -1e18
    for t, w in zip(T, W3):
        if m >= t: got += w * t; left -= w
    got += left * (-S if k < N else s * (C[J + N - 1] - e)); return (got - bp.FEE * e) / S


def one(job):
    sym, q, cap = job; q = q.reset_index(drop=True); d = to.frame(q)
    if len(d) < 400: return []
    b = np.broadcast_to(bp.rg.bounce_series(d, mult=bp.CFG["bounce_atr_mult"], fixed=.08 if sym == "BTCUSDT" else None), len(d)); dh, dl = d.high.values, d.low.values; Z, _ = lr.run(d.open.values, dh, dl, d.close.values, b); rng = np.random.default_rng(zlib.crc32(sym.encode()))
    pc = np.r_[np.nan, d.close.values[:-1]]; a = pd.Series(np.fmax(dh - dl, np.fmax(abs(dh - pc), abs(dl - pc)))).rolling(14).mean().values; O, H, L, C = (q[k].values.astype(float) for k in ("open", "high", "low", "close")); m = len(C); day = q.datetime.dt.floor("D"); di = np.searchsorted(d.datetime.values, day.values) - 1; eod = np.r_[di[1:] != di[:-1], False]
    tu = [bp.turns(np.asarray(f(q), float)) for f in (osc.dss, osc.ehlers_stoch)]; tags, last, book, day0 = [], {}, [], -1
    for t in range(1300, m - N - 20):
        D = di[t]
        if D != day0:
            day0, book, z = D, [], Z[D]
            if z is None or z["out"] or z["hi"] - z["lo"] < 2 * a[D]: continue
            lo, hi, at = z["lo"], z["hi"], a[D]; W = np.log(hi / lo); wl, wh = dl[z["start"]:D + 1].min(), dh[z["start"]:D + 1].max()
            for s in (1, -1):
                px = (lambda f: lr.fib(lo, hi, f)) if s > 0 else (lambda f: lr.fib(lo, hi, 1 - f)); real = [px(f) for f in (.02, .31, .5, .69)]; w = wl if s > 0 else wh; e0 = px(0.); piv = w if abs(np.log(w / e0)) < .15 * W else e0
                for k, y in zip(("edge", "0.31", "0.5", "0.69"), real):
                    P = [px(f) for f in TG[k]]; K = piv * (1 - s * .015) if k == "edge" else y - s * (s * (px(1.) - y)); book.append(("real", k, s, y, P, K, z, at))
                    if k == "edge": continue
                    for _ in range(8):
                        v = y + rng.choice([-1, 1]) * rng.uniform(.35, 1.) * at
                        if min(abs(v - r) for r in real) > .3 * at and s * (v - px(.08)) > 0 and s * (px(.8) - v) > 0: book.append(("fake", k, s, v, [p + v - y for p in P[:2]] + [P[2]], v - s * (s * (px(1.) - v)), z, at)); break
        for r in book:
            arm, k, s, y, P, K, z, at = r
            if s * (C[t - 1] - y) <= 0 or s * ((L[t] if s > 0 else H[t]) - y) > 0 or t < last.get((arm, k, s), -99) + 18 or s * ((H[t - 12:t].max() if s > 0 else L[t - 12:t].min()) - y) < .4 * s * (P[0] - y): continue
            last[(arm, k, s)] = t; tags.append((t, r))
    if len(tags) > cap: tags = [tags[i] for i in np.sort(rng.choice(len(tags), cap, replace=False))]
    out = []
    for t, (arm, k, s, y, P, K, z, at) in tags:
        D = di[t]; lo_, hi_, cl = (L, H, C) if s > 0 else (-H, -L, -C); Y, KK = s * y, s * K; v = visits(dh[z["start"]:D + 1], dl[z["start"]:D + 1], y, s, np.log(z["hi"] / z["lo"])) if arm == "real" else -1
        for how in HOW:
            if how == "limit": c, J, e, first, ext = t - 1, t, (min(y, O[t]) if s > 0 else max(y, O[t])), True, None
            else:
                c = None; ext = 1e18
                for i in range(t, t + WAIT[how]):
                    ext = min(ext, lo_[i])
                    if lo_[i] <= KK: break
                    ok = cl[i] > Y
                    if how == "turn": ok = ok and cl[i] > hi_[i - 1]
                    elif how == "daily": ok = ok and eod[i]
                    elif how == "sweep": ok = ok and ext < Y - .25 * at
                    elif how == "stoch": ok = ok and (tu[0][i] == s or tu[1][i] == s)
                    if ok: c = i; break
                if c is None: continue
                J, e, first = c + 1, C[c], False
            T = [s * (p - e) for p in P]
            if T[0] < .25 * at: T = [T[1], T[2], T[2]]                                      # first target already behind: use the next ones
            if T[0] < .25 * at: continue
            for st, S in (("wide", s * (e - K)), ("tight", None if ext is None else s * e - ext + .25 * at)):
                if S is None or S < .15 * at: continue
                B = (sym, arm, k, s, how, st, q.datetime.iloc[t], t, c, J, e, S, *T, at); tail = (z["phase"], z["age"], z["start"], v, z["shape"] * s, z["first"] * s < 0, z["lo"], z["hi"]); out.append(B + (result(H, L, C, J, first, s, e, T, S),) + tail)
                if arm == "real": j = int(rng.integers(max(80, t - 360), min(m - N - 2, t + 360))); g = a[max(di[j], 20)] / at; out.append((sym, "random") + B[2:] + (result(H, L, C, j + 1, False, s, C[j], [x * g for x in T], S * g),) + tail)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "harvest":
        o = pickle.load(open(sys.argv[2], "rb")); n = int(sys.argv[4]) if len(sys.argv) > 4 else 1; K = [k for i, k in enumerate(o) if i % n == 0 or k == "BTCUSDT"]; before = sys.argv[5] if len(sys.argv) > 5 else "2100-01-01"
        with ProcessPoolExecutor(int(os.environ.get("PROCS", 3))) as ex: T = pd.DataFrame([r for z in ex.map(one, [(k, o[k], int(os.environ.get("CAP", 350))) for k in K], chunksize=2) for r in z], columns=COL)
        T = T[T.date < before]; T.to_pickle(sys.argv[3]); print(len(K), "coins", len(T), "rows"); sys.exit()
    rng = np.random.default_rng(0); D = [(n, pd.read_pickle(p)) for n, p in zip("ABC", sys.argv[2:5])]
    def ci(r, b):
        M = pd.concat([x.groupby(x.date.dt.to_period("M")).R.agg(["sum", "size"]) for x in (r, b)], axis=1).fillna(0).values; B = M[rng.integers(0, len(M), (400, len(M)))].sum(1); return "%+.2f[%+.2f,%+.2f]" % (r.R.mean() - b.R.mean(), *np.percentile(B[:, 0] / B[:, 1] - B[:, 2] / B[:, 3], [2.5, 97.5]))
    for nm, pl in (("INSIDE LEVELS (0.31, 0.5, 0.69)", ("0.31", "0.5", "0.69")), ("THE 0.5 ONLY", ("0.5",)), ("RANGE EDGES", ("edge",))):
        print("\n" + nm + "   n, win%, R | minus random | minus fake level")
        for how in HOW:
            for st in ("wide", "tight"):
                r = []
                for n, T in D:
                    x = T[(T.how == how) & (T.stop == st) & T.place.isin(pl)]; a_, b_, c_ = (x[x.arm == k] for k in ("real", "random", "fake"))
                    if len(a_) > 50: r.append(f"{len(a_):6d} {100 * (a_.R > 0).mean():2.0f}% {a_.R.mean():+.3f} {ci(a_, b_)} {ci(a_, c_) if len(c_) > 50 else ''}".ljust(64))
                if r: print(f"  {how:6s}{st:6s}", " | ".join(r))
    print("\nBTC only (A 2022-26 + C before)"); T = pd.concat([t[t.sym == "BTCUSDT"] for n, t in D if n != "B"])
    for how in HOW: print(f"  {how:6s}", "  ".join(f"{st} {nm}: n={len(x)} {100 * (x.R > 0).mean():.0f}% {x.R.mean():+.3f}" for st in ("wide", "tight") for nm, pl in (("inside", ("0.31", "0.5", "0.69")), ("0.5", ("0.5",)), ("edge", ("edge",))) for x in [T[(T.arm == "real") & (T.how == how) & (T.stop == st) & T.place.isin(pl)]] if len(x) > 10))
