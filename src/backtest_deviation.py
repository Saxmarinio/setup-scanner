#!/usr/bin/env python3
"""Range high / low, the user's way: wicks beyond the edge are deviations. Enter at the DAILY CLOSE back inside.
  touch      came within 2% of the range of the edge, never beyond it, closed inside
  wick       traded beyond the edge, closed back inside the same day
  body       one or more daily closes beyond, now a close back inside (the failed break; edge moved to that close)
Stop 0.25 ATR beyond the furthest wick of the excursion. Targets 0.69 / 0.5 / far side (mirrored for longs), 50/25/25, stop to entry after the first.
  backtest_deviation.py a.pkl b.pkl c.pkl"""
import pickle, sys, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import backtest_plan as bp
from backtest_living import visits
from detectors import living_range as lr, oscillators as osc
COL = "sym side kind arm date phase age visits shape into tD dss ehl T1 T2 T3 S atrp hi lo e".split()

def one(job):
    sym, q = job; q = q.reset_index(drop=True); day = q.datetime.dt.floor("D"); d = q.groupby(day).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")).reset_index()
    n = len(d)
    if n < 400: return None
    b = np.broadcast_to(bp.rg.bounce_series(d, mult=bp.CFG["bounce_atr_mult"], fixed=.08 if sym == "BTCUSDT" else None), n); o, h, l, c = (d[k].values for k in ("open", "high", "low", "close")); Z, _ = lr.run(o, h, l, c, b)
    tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1]))); a = np.r_[np.nan, pd.Series(tr).rolling(14).mean()]
    x = [np.asarray(f(d), float) for f in (osc.dss, osc.ehlers_stoch)]; tu = [bp.turns(v) for v in x]; H, L, C = (q[k].values for k in ("high", "low", "close")); end = np.searchsorted(day.values, d.datetime.values, side="right"); rng = np.random.default_rng(zlib.crc32(sym.encode()))
    rows, F, A, X, last = [], [], [], [], {}
    def rec(arm, i, s, kind, z, T, S, v, at):
        J = end[i]; w = slice(J, J + bp.N); e = c[i]
        if J + bp.N > len(C): return
        f, u = ((H[w] - e), (e - L[w])) if s > 0 else ((e - L[w]), (H[w] - e)); F.append((f / at).astype("f2")); A.append((u / at).astype("f2")); X.append((s * (C[w] - e) / at).astype("f2"))
        rows.append((sym, s, kind, arm, d.datetime[i], z["phase"], z["age"], v, z["shape"] * s, z["first"], int(tu[0][i] == s) + int(tu[1][i] == s), *((y[i] if s > 0 else 100 - y[i]) for y in x), *T, S, at / e, z["hi"], z["lo"], e))
    for i in range(200, n - 1):
        z = Z[i - 1]
        if z is None or Z[i] is None or hi_lo(z) < 2 * a[i]: continue
        lo, hi = z["lo"], z["hi"]; W = np.log(hi / lo)
        for s in (1, -1):
            E = lo if s > 0 else hi; w = l[i] if s > 0 else h[i]; inside = s * (c[i] - E) > 0
            if not inside: continue
            if Z[i]["out"] == -s: continue                                     # still outside, sloping support or resistance included
            if z["out"] == -s: kind = "body"; k = z["out_i"]; far = l[k:i + 1].min() if s > 0 else h[k:i + 1].max(); E2 = c[k:i].min() if s > 0 else c[k:i].max(); lo2, hi2 = (min(lo, E2), hi) if s > 0 else (lo, max(hi, E2))
            elif s * (w - E) < 0: kind, far, lo2, hi2 = "wick", w, lo, hi
            elif s * np.log(w / E) < .02 * W: kind, far, lo2, hi2 = "touch", w, lo, hi
            else: continue
            if i - last.get(s, -9) < 3: continue
            p = (lambda f: lr.fib(lo2, hi2, f)) if s > 0 else (lambda f: lr.fib(lo2, hi2, 1 - f)); at = a[i]; T = [s * (p(f) - c[i]) / at for f in (.31, .5, 1.)]; S = s * (c[i] - far) / at + .25
            if T[0] < .3: continue
            last[s] = i; rec("real", i, s, kind, z, T, S, visits(h[z["start"]:i], l[z["start"]:i], E, s, W), at)
            for _ in range(2): j = int(rng.integers(max(30, i - 60), min(n - 1, i + 60))); rec("random", j, s, kind, z, T, S, -1, a[j])
    return (rows, np.array(F), np.array(A), np.array(X)) if rows else None

def hi_lo(z): return z["hi"] - z["lo"]

if __name__ == "__main__":
    G = []; rng = np.random.default_rng(0)
    for p in sys.argv[1:]:
        with ProcessPoolExecutor(4) as ex: Q = [z for z in ex.map(one, pickle.load(open(p, "rb")).items(), chunksize=4) if z]
        T = pd.DataFrame([r for z in Q for r in z[0]], columns=COL); P = [np.concatenate([z[i] for z in Q]) for i in (1, 2, 3)] + [T.atrp.values]
        T["R"] = bp.play(P, [T.T1.values, T.T2.values, T.T3.values], T.S.values); T["m"] = T.date.dt.to_period("M"); m30 = T.age % 30; T["near30"] = (T.age >= 25) & ((m30 >= 25) | (m30 <= 1)); G.append(T)
    pd.to_pickle(G, sys.argv[1] + ".dev")
    def cell(T, f):
        r, b = (T[(T.arm == k)] for k in ("real", "random")); r, b = r[f(r)], b[f(b) if "visits" not in f.__code__.co_names and "near30" not in f.__code__.co_names and "tD" not in f.__code__.co_names and "dss" not in f.__code__.co_names else b.kind != ""]
        if len(r) < 40: return f"{len(r):5d}  ..".ljust(47)
        M = pd.concat([v.groupby("m").R.agg(["sum", "size"]) for v in (r, b)], axis=1).fillna(0).values; B = np.array([M[rng.integers(0, len(M), len(M))].sum(0) for _ in range(300)]); q = np.percentile(B[:, 0] / B[:, 1] - B[:, 2] / B[:, 3], [2.5, 97.5])
        return f"{len(r):5d} {100 * (r.R > 0).mean():2.0f}% {r.R.mean():+.3f} vs rnd {r.R.mean() - b.R.mean():+.3f} [{q[0]:+.2f},{q[1]:+.2f}]".ljust(47)
    big = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT"]
    for nm, f in (("touch, never beyond", lambda x: x.kind == "touch"), ("wick deviation, closed back in", lambda x: x.kind == "wick"), ("failed body break, closed back in", lambda x: x.kind == "body"), ("  wick, established", lambda x: (x.kind == "wick") & (x.phase == "established")), ("  body, established", lambda x: (x.kind == "body") & (x.phase == "established")),
                  ("  wick or body: 1 or 2 visits before", lambda x: (x.kind != "touch") & (x.visits <= 2)), ("  wick or body: 3+ visits before", lambda x: (x.kind != "touch") & (x.visits > 2)), ("  wick or body: daily both turned", lambda x: (x.kind != "touch") & (x.tD == 2)), ("  wick or body: daily both stretched", lambda x: (x.kind != "touch") & (x.dss <= 25) & (x.ehl <= 25)),
                  ("  wick or body: near a 30-day multiple", lambda x: (x.kind != "touch") & x.near30), ("  wick or body: not near", lambda x: (x.kind != "touch") & ~x.near30), ("  wick or body: slope with", lambda x: (x.kind != "touch") & (x["shape"] > 0)), ("  wick or body: slope against", lambda x: (x.kind != "touch") & (x["shape"] < 0)), ("  longs at the low", lambda x: (x.kind != "touch") & (x.side > 0)), ("  shorts at the high", lambda x: (x.kind != "touch") & (x.side < 0)), ("  majors, wick or body", lambda x: (x.kind != "touch") & x.sym.isin(big)), ("  BTC, all three", lambda x: x.sym == "BTCUSDT")):
        print(f"{nm:40s}" + " | ".join(cell(T, f) for T in G))
