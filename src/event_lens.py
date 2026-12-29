#!/usr/bin/env python3
"""Brighter Data's method, properly, for the user's trades.  event_lens.py bars.pkl trades.pkl out.pkl
Idea: "this day's / week's low is the one I am buying". Take past days / weeks (same coin, before now) that at this same hour had gone a similar
distance below their open, and that had (or had not) already taken out the previous period's low, as this one has. Of those:
  in    how often the low was already in by now
  stop  how often price still went on to reach my stop before the period ended
  tp    how often it reached my first target before the period ended
All distances are from the period's OPEN in units of its recent usual range, as they do it. For shorts everything is mirrored."""
import os, pickle, sys, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

class Lens:
    def __init__(s, q, freq, n):
        k = q.datetime.dt.to_period(freq); s.w = k.astype("category").cat.codes.values.astype(int); s.b = ((q.datetime - k.dt.start_time).dt.total_seconds() // 14400).astype(int).values; m = s.w.max() + 1; s.n = n
        H, L = np.full((m, n), np.nan), np.full((m, n), np.nan); H[s.w, s.b], L[s.w, s.b] = q.high.values, q.low.values; s.O = q.groupby(s.w).open.first().values; C = np.full((m, n), np.nan); C[s.w, s.b] = q.close.values; C = pd.DataFrame(C).ffill(axis=1).values; H, L = np.fmax.accumulate(H, 1), np.fmin.accumulate(L, 1)
        s.full = np.bincount(s.w, minlength=m) >= n * .95; s.vol = pd.Series((H[:, -1] - L[:, -1]) / s.O).rolling(14 if n == 6 else 8).mean().shift(1).values; v = s.vol[:, None]; O = s.O[:, None]
        s.adv, s.fav = {1: (O - L) / O / v, -1: (H - O) / O / v}, {1: (H - O) / O / v, -1: (O - L) / O / v}; s.pos = {1: (O - C) / O / v, -1: (C - O) / O / v}; pl, ph = np.r_[np.nan, L[:-1, -1]][:, None], np.r_[np.nan, H[:-1, -1]][:, None]; s.took = {1: L < pl, -1: H > ph}; s.back = 730 if n == 6 else 260
    def ask(s, j, side, stop, tp, e):
        """j = first bar NOT yet known. Returns in, stop, tp, how many lookalikes."""
        w, b = s.w[j], s.b[j] - 1
        if b < 0 or w < 30 or not np.isfinite(s.vol[w]): return (np.nan,) * 4
        A, F, K = s.adv[side], s.fav[side], s.took[side]; a = np.arange(max(15, w - s.back), w); a = a[s.full[a] & np.isfinite(s.vol[a]) & (K[a, b] == K[w, b])]
        if len(a) < 25: return (np.nan,) * 4
        u = s.O[w] * s.vol[w]; now = max(A[w, b], side * (s.O[w] - e) / u); here = side * (s.O[w] - e) / u; k = a[np.argsort(abs(A[a, b] - now) + abs(s.pos[side][a, b] - here))[:max(25, len(a) // 5)]]           # the move so far INCLUDES the drop to my entry
        S, T = side * (s.O[w] - stop) / u, side * (tp - s.O[w]) / u; more = A[k, -1] - A[k, b]
        return (more < 1e-9).mean(), (more >= S - now).mean() if S > now else np.nan, (F[k, -1] >= T).mean() if T > F[w, b] else np.nan, len(k)          # already reached this period: the method has no answer

def one(job):
    q, T = job; q = q.reset_index(drop=True); D, W = Lens(q, "D", 6), Lens(q, "W-SUN", 42); t = q.datetime.values; H, L = q.high.values, q.low.values; out = []
    for r in T.itertuples():
        j = int(np.searchsorted(t, np.datetime64(r.when))); s = r.side; row = []
        if j >= len(q) - 1: out.append((np.nan,) * 14); continue
        for Z in (D, W):
            i, st, tp, n = Z.ask(j, s, r.sl, r.tp1, r.e); end = j + np.searchsorted(Z.w[j:j + 43], Z.w[j], side="right"); lo = L[j:end].min() if s > 0 else H[j:end].max(); hi = H[j:end].max() if s > 0 else L[j:end].min(); a0 = j - Z.b[j]; ext = (L[a0:j].min() if s > 0 else H[a0:j].max()) if j > a0 else np.nan
            row += [i, st, tp, n, float(s * (lo - (min(ext, r.e) if s > 0 else max(ext, r.e))) >= 0), float(s * (lo - r.sl) <= 0), float(s * (hi - r.tp1) >= 0)]
        out.append(tuple(row))
    X = pd.DataFrame(out, columns=[p + k for p in ("d_", "w_") for k in ("in", "stop", "tp", "n", "in_real", "stop_real", "tp_real")], index=T.index); return pd.concat([T, X], axis=1)

if __name__ == "__main__":
    o = pickle.load(open(sys.argv[1], "rb")); T = pd.read_pickle(sys.argv[2])
    with ProcessPoolExecutor(int(os.environ.get("PROCS", 3))) as ex: R = pd.concat(ex.map(one, [(o[k], g) for k, g in T.groupby("sym") if k in o], chunksize=3), ignore_index=True)
    R.to_pickle(sys.argv[3]); print(len(R))
