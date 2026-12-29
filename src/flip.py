#!/usr/bin/env python3
"""Fade the range edge; if a DAY then closes beyond that edge (the user's break rule), trade the break.   flip.py bars.pkl tickets.pkl
Break ticket: entry = that close, stop = the 0.69 fib (0.31 for a break down), targets = 0.31 / 0.5 / 1 range height beyond, sold 25/25/50. Each break is counted once."""
import sys
import numpy as np, pandas as pd, break_look as bl, liquid as lq, edge_ticket as et
from detectors import living_range as lr
TG, WT, WAIT = (.31, .5, 1.), (.25, .25, .5), 10

def bars(o): return {k: tuple(o[k][c].values for c in ("datetime", "high", "low", "close", "open")) for k in ("BTC", "ETH")}
def path(Q, d, i, s, e, S, H=90):
    t, h, l, c, op = Q; D0 = d.datetime.values[i]; j, m = (np.searchsorted(t, D0 + np.timedelta64(n, "D")) for n in (1, 1 + H)); return ((h[j:m] - e) if s > 0 else (e - l[j:m])) / S, ((e - l[j:m]) if s > 0 else (h[j:m] - e)) / S, s * (c[j:m] - e) / S, m >= len(t), s * (e - op[j:m]) / S
def breaks(D, G, Q, stop=.31, tg=TG, wt=WT, wait=WAIT):
    seen, out = {}, []
    for n, x in enumerate(D):
        r = x["r"]; k = r["name"]; d = G[k][0]; c = d.close.values; i, s, lo, hi = r["i"], r["side"], r["lo"], r["hi"]; E = lo if s > 0 else hi; F = lambda u: lr.fib(lo, hi, u if s > 0 else 1 - u)
        for j in range(i + 1, min(i + 1 + wait, len(c) - 1)):
            if s * (c[j] - E) < 0:
                if (k, j, -s) in seen: break
                b, e = -s, c[j]; sp = F(stop); S = b * (e - sp); ys = [F(-u) for u in tg]; ts = [b * (y - e) / S for y in ys]; p = path(Q[k], d, j, b, e, S); w = [v if t > 0 else 0 for v, t in zip(wt, ts)]
                if sum(w) == 0: break
                w = np.array(w) / sum(w); seen[k, j, b] = 1; out.append(dict(n=n, name=k, i=j, date=d.datetime[j], side=b, e=e, S=S, stop=sp, ys=ys, ts=ts, w=w, R=lq.result(p, ts, w, .001 * e / S), lo=lo, hi=hi, start=r["start"], open=p[3])); break
    return pd.DataFrame(out)
def rnd(B, G, Q, m=20, seed=0):
    g = np.random.default_rng(seed); z = []
    for r in B.itertuples():
        d = G[r.name][0]; c = d.close.values; js = g.integers(max(30, r.i - 90), min(len(c) - 2, r.i + 90), m); z.append(np.mean([lq.result(path(Q[r.name], d, j, r.side, c[j], r.S / r.e * c[j]), r.ts, r.w, .001 * r.e / r.S) for j in js]))
    return np.array(z)

if __name__ == "__main__":
    T, G, o, D = bl.load(*sys.argv[1:3]); Q = bars(o); D = [x for x in D if x["r"]["date"] < pd.Timestamp("2026-10-01")]; T = T[T.closed].reset_index(drop=True); g = np.random.default_rng(2); dd = lambda y: (lambda e: (np.maximum.accumulate(e) - e).max())(np.r_[0, np.cumsum(y)])
    B = breaks(D, G, Q); Z = rnd(B, G, Q); q = B.date.dt.to_period("Q"); A = np.array([[(q == p).sum(), B.R[q == p].sum(), (B.R - Z)[q == p].sum()] for p in q.unique()]); bs = np.array([A[g.integers(len(A), size=len(A))].sum(0) for _ in range(4000)]); f = lambda j: np.quantile(bs[:, j] / bs[:, 0], [.025, .975]).round(2)
    print(f"break trades (each once): n={len(B)} avg {B.R.mean():+.2f}R {f(1)} win {100 * (B.R > 0).mean():.0f}% total {B.R.sum():+.0f} best {B.R.max():.1f} worst stretch {dd(B.R):.0f} | same trade at random dates {Z.mean():+.2f}R, gap {(B.R - Z).mean():+.2f} {f(2)}")
    for lab, m in (("BTC", B["name"] == "BTC"), ("ETH", B["name"] == "ETH"), ("break up", B.side > 0), ("break down", B.side < 0), ("2017-21", B.date.dt.year < 2022), ("2022-26", B.date.dt.year >= 2022)): print(f"  {lab:11s} n={m.sum():3d} {B.R[m].mean():+.2f}R  random {Z[m].mean():+.2f}")
    print("  by year", B.groupby(B.date.dt.year).R.agg(["size", "sum"]).round(1).T.to_string())
    print("\nstop at fib x days waited for the break: avg R (n)"); [print(f"  stop {s:.2f} ", "  ".join(f"{w}d {(b := breaks(D, G, Q, stop=s, wait=w)).R.mean():+.2f} ({len(b)})" for w in (3, 5, 10, 20, 30))) for s in (.1, .2, .31, .5, 1.)]
    print("targets:", "  ".join(f"{l} {breaks(D, G, Q, tg=a, wt=b).R.mean():+.2f}" for l, a, b in (("all 0.31", (.31,), (1.,)), ("all 0.5", (.5,), (1.,)), ("all 1x", (1.,), (1.,)), ("all 1.5x", (1.5,), (1.,)), ("all 2x", (2.,), (1.,)))))
    y = pd.concat([T[["date", "R"]], B[["date", "R"]]]).sort_values("date").R.values; print(f"\nfade alone: {len(T)} trades total {T.R.sum():+.0f}R worst stretch {dd(T.R):.0f}R | fade + break: {len(y)} trades total {y.sum():+.0f}R worst stretch {dd(y):.0f}R")
    a = T.groupby(T.date.dt.year).R.sum(); b = B.groupby(B.date.dt.year).R.sum(); print(pd.DataFrame(dict(fade=a, brk=b)).fillna(0).assign(both=lambda t: t.fade + t.brk).round(1).T.to_string()); B.to_pickle(sys.argv[2] + ".flip")
    N = T.no.values; print("\nyour 12 with a break trade:", [(int(N[r.n]), r.name, str(r.date)[:10], round(r.R, 1)) for r in B.itertuples(index=False) if N[r.n]])
