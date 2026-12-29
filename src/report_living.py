#!/usr/bin/env python3
"""The user's rules, one at a time and stacked, on three separate data sets.  report_living.py a.npz b.npz c.npz"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from backtest_living import Bench
def rules(T):
    to60 = 60 - T.age % 60
    return {
        "R1 not in the 10 days before a 60-day multiple": (to60 > 10) | (T.age < 45),
        "R2 young range: not the first pullback level, wait for 0.5": ~((T.phase == "early") & (T.place == "0.69")),
        "R3 level not worn out (2 visits or fewer before)": T.visits <= 2,
        "R4 not against a sloping range": T["shape"] >= 0,
        "R5 4H Bressert + Ehlers both stretched your way": (T.dss4 <= 25) & (T.ehl4 <= 25),
        "R6 daily Bressert + Ehlers turned your way": (T.tdssD > 0) & (T.tehlD > 0),
        "R7 order block at the level": T.tags == "ob",
        "R8 last month + week candles your way": (T.bM > 0) & (T.bW > 0)}
B = [Bench(p) for p in sys.argv[1:]]; NM = ("109 coins 22-26", "201 other coins 22-26", "97 coins 18-22"); G = []
for b in B:
    X = b.go(b.T.J > 0); K = rules(X)
    for k, v in K.items(): X[k[:2]] = v
    X["score"] = sum(v.astype(int) for v in K.values()); X["edge"] = X["T3"] > 1.5 * X["S"]; X["inplace"] = X.place; G.append(X)
names = list(rules(G[0]))
def cell(x): return f"{len(x):6d} {x.R.mean():+.3f}" if len(x) >= 40 else f"{len(x):6d}   ..  "
def row(nm, f): print(f"{nm:62s}" + " | ".join(cell(x[(x.arm == 'real')][f(x[(x.arm == 'real')])]) for x in G))
print(f"{'':62s}" + " | ".join(f"{n:>13s}" for n in ("orig", "other", "2018-22")))
for w, sel in (("RANGE HIGH / LOW", lambda x: x.place == "edge"), ("INSIDE LEVELS", lambda x: x.place != "edge")):
    print("\n" + w); row("  all", sel)
    for p in (("early", "established") ): row("  " + p, lambda x: sel(x) & (x.phase == p))
    if w[0] == "I":
        for p in ("0.31", "0.5", "0.69", "ob"):
            for ph in ("early", "established"): row(f"  {p} (from the entry side), {ph}", lambda x: (x.place == p) & (x.phase == ph))
    for k in names:
        row("  " + k, lambda x: sel(x) & x[k[:2]]); row("       otherwise", lambda x: sel(x) & ~x[k[:2]])
    for a, z in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 99)): row(f"  visits before: {a}-{z}", lambda x: sel(x) & (x.visits >= a) & (x.visits <= z))
    for a, z in ((0, 20), (21, 49), (50, 60), (61, 109), (110, 120), (121, 999)): row(f"  range age {a}-{z} days", lambda x: sel(x) & (x.age >= a) & (x.age <= z))
    for v in (1, 0, -1): row(f"  slope {'with' if v > 0 else 'against' if v < 0 else 'flat'}", lambda x: sel(x) & (x["shape"] == v))
    for a, z in ((0, 3), (4, 4), (5, 5), (6, 6), (7, 8)): row(f"  STACKED: {a}-{z} of your 8 rules agree", lambda x: sel(x) & (x.score >= a) & (x.score <= z))
print("\nSTACK vs random entries with the same trade, by month")
for b, x, n in zip(B, G, NM):
    r = x[x.arm == "real"]
    for w, s in (("edge", r.place == "edge"), ("inside", r.place != "edge")):
        c = x[(x.arm == "random") & ((x.place == "edge") if w == "edge" else (x.place != "edge"))]
        for lo in (5, 6): 
            q = r[s & (r.score >= lo)]
            if len(q) > 40: v = b.vs(q, c); print(f"  {n:24s}{w:7s} {lo}+ rules n={len(q):5d} win {100*(q.R>0).mean():2.0f}% R {q.R.mean():+.3f} vs random {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]", " ".join(f"{k%100}:{y:+.2f}" for k, y in q.groupby(q.date.dt.year).R.mean().items()))
