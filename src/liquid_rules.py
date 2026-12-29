#!/usr/bin/env python3
"""Which rules matter on which asset?  liquid_rules.py bars.pkl"""
import pickle, sys, warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, liquid as lq
def one(a):
    k, q, m, pad = a; T, P, *_ = lq.book(k, q, m, pad); T["cost"] = lq.FEE[lq.ASSETS[k][0]] * T.e / T.S; T["R"] = [lq.result(p, (a, b, c), (.5, .25, .25), x) for p, a, b, c, x in zip(P, T.tp1, T.tp2, T.tp4, T.cost)]; return k, m, pad, T
if __name__ == "__main__":
    o = pickle.load(open(sys.argv[1], "rb")); K = list(lq.ASSETS); MS = (.5, .65, .8, 1., 1.25, 1.5, 2.); PD = (.1, .5, 1.)
    J = [(k, o[k], m, .25) for k in K for m in MS] + [(k, o[k], 1., p) for k in K for p in PD]
    with ProcessPoolExecutor(6) as ex: R = {(k, m, p): T for k, m, p, T in ex.map(one, J)}
    f = lambda T: (lambda r, b: f"{r.R.mean():+.2f}({b.R.mean():+.2f}) n{len(r):<4d}")(T[T.arm == "real"], T[T.arm == "random"])
    print("SWING SIZE  R per trade (random entries) count"); print(" " * 9 + "".join(f"x{m:<20g}" for m in MS)); [print(f"{k:9s}" + "  ".join(f(R[k, m, .25]).ljust(19) for m in MS)) for k in K]
    print("\nSTOP, ATR past the wick"); [print(f"{k:9s}" + "  ".join(f"{p}: " + f(R[k, 1., p]) for p in PD)) for k in K]
    print("\nRULES: R when met minus when not (trades met), swing x1"); r = {k: R[k, 1., .25][lambda T: T.arm == "real"] for k in K}
    U = {"month candle with you": lambda T: T.month > 0, "week candle with you": lambda T: T.week > 0, "year candle with you": lambda T: T.year > 0, "above/below 200D with you": lambda T: T.ma200 > 0, "above/below 50D with you": lambda T: T.ma50 > 0, "daily stochs turned (both)": lambda T: T.turned == 2, "daily stochs stretched (both)": lambda T: (T.dss <= 25) & (T.ehl <= 25), "level visited 0-2 times": lambda T: T.visits <= 2, "NOT near a 60-day line": lambda T: ~T.near60, "range 10+ days old": lambda T: T.age >= 10, "range 30+ days old": lambda T: T.age >= 30, "not sloping against you": lambda T: T.slope >= 0, "wick beyond the edge": lambda T: T.kind == "wick", "failed body break": lambda T: T.kind == "body", "tight stop (<0.75 ATR)": lambda T: T.stop_atr < .75, "tall range (2.5+ swings)": lambda T: T.height >= 2.5, "long": lambda T: T.side > 0}
    print(" " * 32 + "".join(f"{k:14s}" for k in K) + "ALL  [95% range]"); rng = np.random.default_rng(0); A = pd.concat(r.values(), ignore_index=True)
    def dif(T, m): return T.R[m].mean() - T.R[~m].mean()
    for n, u in U.items():
        m = u(A); g = pd.DataFrame(dict(a=A.R * m, n=m * 1., b=A.R * ~m, z=~m * 1., q=A.date.dt.to_period("Q"))).groupby("q").sum().values; v = g[rng.integers(0, len(g), (1000, len(g)))].sum(1); v = v[:, 0] / v[:, 1] - v[:, 2] / v[:, 3]
        print(f"  {n:30s}" + "".join(f"{dif(r[k], u(r[k])):+.2f} ({int(u(r[k]).sum()):3d})   " for k in K) + "%+.2f [%+.2f,%+.2f]" % (dif(A, m), *np.percentile(v, [2.5, 97.5])))
