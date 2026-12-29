#!/usr/bin/env python3
"""Odds for the range-edge entry (daily close back inside), learned from its own history.  edge_odds.py out.pkl bars.pkl[:before-date] ..."""
import os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import backtest_deviation as bd, target_odds as to
F = ("lg", "dist", "frac", "stop", "dssD", "ehlD", "tD", "visits", "near30", "against", "body", "btc")

def feats(T, S, far, dss, ehl, tD, visits, age, slope, body, btc):
    m = age % 30; return dict(lg=np.log(S / T), dist=np.log(T), frac=T / far, stop=np.log(S), dssD=dss / 100 - .5, ehlD=ehl / 100 - .5, tD=tD / 2, visits=np.log1p(max(visits, 0)), near30=float(age >= 25 and (m >= 25 or m <= 1)), against=float(slope < 0), body=float(body), btc=float(btc))

def one(job):
    sym, q = job; z = bd.one((sym, q.reset_index(drop=True))); out = []
    if z is None: return out
    T = pd.DataFrame(z[0], columns=bd.COL)
    for n, r in enumerate(T.itertuples()):
        if r.arm != "real": continue
        fav = np.maximum.accumulate(z[1][n].astype(float)); bad = z[2][n] >= r.S; k0 = bad.argmax() if bad.any() else 9999
        for i, t in enumerate([r.T1, r.T2, r.T3] + [r.T3 * u for u in (.2, .4, .6, .69, .75, .85)]): h = fav >= t; out.append((sym, r.date, i, float(h.any() and h.argmax() < k0), *feats(t, r.S, r.T3, r.dss, r.ehl, r.tD, r.visits, r.age, r[9], r.kind == "body", sym == "BTCUSDT").values()))
    return out

def learn(T): return to.irls(to.mat(T, F), T.hit.values, l2=5.)

if __name__ == "__main__":
    R = []
    for a in sys.argv[2:]:
        p, b = a.rsplit("@", 1) if "@" in a else (a, "2100-01-01")
        with ProcessPoolExecutor(int(os.environ.get("PROCS", 5))) as ex: X = pd.DataFrame([x for y in ex.map(one, pickle.load(open(p, "rb")).items(), chunksize=4) for x in y], columns=("sym", "date", "tp", "hit") + F)
        R.append(X[X.date < b].assign(set=os.path.basename(p)))
    T = pd.concat(R, ignore_index=True); T.to_pickle(sys.argv[1]); w = learn(T[T.date < "2025-01-01"]); w0 = learn(T[(T.date >= "2021-06-15")]); print(len(T), "rows;", " ".join(f"{k} {v:+.2f}" for k, v in zip(F, w[1:])))
    for n, x, v in (("all coins 2025-26, unseen", T[T.date >= "2025-01-01"], w), ("BTC 2025-26, unseen", T[(T.date >= "2025-01-01") & (T.sym == "BTCUSDT")], w), ("2018-21, learned from later", T[T.date < "2021-06-15"], w0), ("BTC 2018-21, learned from later", T[(T.date < "2021-06-15") & (T.sym == "BTCUSDT")], w0)):
        p = to.prob(x, F, v); print(f"  {n:32s}", " ".join(f"TP{i + 1} {100 * p[x.tp == i].mean():.0f}>{100 * x.hit[x.tp == i].mean():.0f}" for i in range(3)), "|", " ".join(f"{100 * g.p.mean():.0f}>{100 * g.y.mean():.0f}" for _, g in pd.DataFrame(dict(p=p, y=x.hit.values)).groupby(pd.cut(p, [0, .15, .25, .35, .45, .55, .65, .75, 1]), observed=True) if len(g) >= 40))
