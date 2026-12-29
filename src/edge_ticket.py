#!/usr/bin/env python3
"""BTC / ETH range-edge tickets: entry, stop 1% past the wick, four targets, chance of each, Brighter Data consult, % to sell, graded by risk.
edge_ticket.py fit bars.pkl tickets.pkl | draw bars.pkl tickets.pkl outdir
Every past ticket uses odds learnt WITHOUT that year (and three months either side)."""
import pickle, sys, warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, liquid as lq, liquid_ticket as lt
from target_odds import irls
from detectors import living_range as lr
LV = (.31, .5, 1., 1.5); NAME = {.31: "0.31", .5: "0.5", 1.: "far side", 1.5: "runner"}; STOP = .01
SPLIT = {"riskier": (.5, .25, .25, 0.), "normal": (.25, .25, .25, .25), "stronger": (.1, .2, .3, .4)}
COLS = lt.F0 + ("run_crypto", "far_crypto")
def feats(r, u, t, L): x = lt.feats(r, u, t, L); c = float(r["cls"] == "crypto"); return dict(x, run_crypto=c * (u > 1), far_crypto=c * (u == 1))

def harvest(a):
    k, q = a; T, P, d, Z, done = lq.book(k, q, lt.MULT, pct=STOP); Lw, Lm = lt.Lens(d, "W-SUN"), lt.Lens(d, "M"); out = []
    for r, p in zip(T.to_dict("records"), P):
        if r["arm"] != "real": continue
        L = lt.consult(r, Lw, Lm); r["cost"] = lq.FEE[r["cls"]] * r["e"] / r["S"]; ts = [lt.target(r, u)[1] for u in LV]; F, A = p[0], p[1]; k0 = int((A >= 1).argmax()) if (A >= 1).any() else 9999; hit = [bool((F >= t).any() and (F >= t).argmax() < k0) for t in ts]
        out.append(dict(r=r, L=L, ts=ts, hit=hit, days=[int((F >= t).argmax()) if h else None for t, h in zip(ts, hit)], stopped=k0, open=p[3], one=[lq.result(p, (t,), (1.,), r["cost"]) for t in ts], rows=[dict(feats(r, u, t, L), y=float(h), u=u) for u, t, h in zip(LV, ts, hit)]))
    return out
def chance(x, w): p = 1 / (1 + np.exp(-lt.mat(x["rows"], COLS) @ w)); return np.minimum.accumulate(p)
def grade(p1, cuts): return "riskier" if p1 < cuts[0] else "stronger" if p1 > cuts[1] else "normal"

def fit(o):
    with ProcessPoolExecutor(6) as ex: D = sorted([x for z in ex.map(harvest, [(k, o[k]) for k in lq.ASSETS]) for x in z], key=lambda x: x["r"]["date"])
    dt = np.array([x["r"]["date"].to_datetime64() for x in D]); C = np.array([x["r"]["cls"] == "crypto" for x in D])
    def learn(ok): R = [y for x, k in zip(D, ok) if k for y in x["rows"]]; w = irls(lt.mat(R, COLS), np.array([y["y"] for y in R]), l2=5.); return w, np.quantile([chance(x, w)[0] for x, k, c in zip(D, ok, C) if k and c], [1 / 3, 2 / 3])
    for y in range(2018, 2027):
        t = (dt >= np.datetime64(f"{y}-01-01")) & (dt < np.datetime64(f"{y + 1}-01-01")); w, cuts = learn((dt < np.datetime64(f"{y}-01-01") - np.timedelta64(95, "D")) | (dt > np.datetime64(f"{y + 1}-01-01") + np.timedelta64(95, "D")))
        for x, k in zip(D, t & C):
            if k: x["p"] = chance(x, w); x["grade"] = grade(x["p"][0], cuts)
    w, cuts = learn(np.ones(len(D), bool)); return [x for x in D if "p" in x], w, cuts

def report(D):
    D = [x for x in D if x["r"]["date"] < pd.Timestamp("2026-10-01")]; O = np.array([x["one"] for x in D]); H = np.array([x["hit"] for x in D]); P = np.array([x["p"] for x in D]); g = np.array([x["grade"] for x in D]); b = np.array([x["r"]["name"] == "BTC" for x in D]); n = len(D)
    print("chance said > what happened (year left out)"); [print(f"  {NAME[u]:9s}", "  ".join(f"{100 * P[m, j].mean():.0f}>{100 * H[m, j].mean():.0f} ({m.sum()})" for m in [np.isin(np.arange(n), z) for z in np.array_split(np.argsort(P[:, j]), 3)])) for j, u in enumerate(LV)]
    B = np.array([[x["L"]["w"].get(u, np.nan) for u in LV] for x in D], float); M = np.array([[x["L"]["m"].get(u, np.nan) for u in LV] for x in D], float); F = np.array([[(v is not None and v < s) for v in x["days"]] for x, s in zip(D, [42] * n)])
    for lab, Q in (("Brighter Data, this week", B), ("Brighter Data, this month", M)): ok = np.isfinite(Q[:, 0]); a = [z for z in np.array_split(np.where(ok)[0][np.argsort(Q[ok, 0])], 3)]; print(f"  {lab}: chance of 0.31 by period end, thirds; eventually hit before stop:", "  ".join(f"{100 * Q[z, 0].mean():.0f}% -> {100 * H[z, 0].mean():.0f}% (ticket said {100 * P[z, 0].mean():.0f}%)" for z in a))
    def show(lab, w): y = (O * w).sum(1); e = np.r_[0, np.cumsum(y)]; print(f"  {lab:46s}{y.mean():+.2f}R (BTC {y[b].mean():+.2f}, ETH {y[~b].mean():+.2f}) total {y.sum():+.0f}R, win {100 * (y > 0).mean():.0f}%, worst stretch {(np.maximum.accumulate(e) - e).max():.0f}R, halves {y[:n // 2].mean():+.2f} {y[n // 2:].mean():+.2f}"); return y
    print("\nsplits,", n, "trades"); [show(f"same for every trade {k}", np.tile(k, (n, 1))) for k in ((.5, .25, .25, 0), (.25,) * 4, (.1, .2, .3, .4), (0, 0, 0, 1))]; y = show("graded: riskier 50/25/25, stronger 10/20/30/40", np.array([SPLIT[k] for k in g])); show("the opposite way round", np.array([SPLIT[dict(riskier="stronger", stronger="riskier").get(k, k)] for k in g])); av = np.array([SPLIT[k] for k in g]).mean(0); show("same average split, not graded", np.tile(av, (n, 1)))
    for k in SPLIT: m = g == k; print(f"  {k:9s} n={m.sum():3d} reached:", " ".join(f"{NAME[u]} {100 * H[m, j].mean():.0f}%" for j, u in enumerate(LV)), " graded split %+.2fR" % y[m].mean())
    return y

if __name__ == "__main__":
    o = pickle.load(open(sys.argv[2], "rb"))
    if sys.argv[1] == "fit": D, w, cuts = fit(o); report(D); pickle.dump((D, w, cuts), open(sys.argv[3], "wb")); [print(str(x["r"]["date"])[:10], x["r"]["name"], x["r"]["side"], x["grade"], "%.1fR" % (np.array(x["one"]) @ SPLIT[x["grade"]]), x["hit"]) for x in D[-26:]]
