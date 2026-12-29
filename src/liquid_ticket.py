#!/usr/bin/env python3
"""Odds at each target, the Brighter Data consult, and the split that grows the account most.   liquid_ticket.py bars.pkl model.pkl
Targets: 0.31, 0.5, 0.69, the far side of the range, and a runner to 1.5 (half a range beyond). Ranges built on the bigger swing (x2)."""
import itertools, pickle, sys, warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, liquid as lq
from target_odds import irls
from detectors import living_range as lr
MULT, LV, RISK = 2., (.31, .5, .69, 1., 1.5), .02
W = np.array([w for w in itertools.product(np.arange(0, 1.01, .1).round(1), repeat=5) if abs(sum(w) - 1) < 1e-9 and sum(v > 0 for v in w) <= 4 and not (w[1] > 0 and w[2] > 0)])

class Lens:
    """Weeks / months that looked like this one at the same point: same distance from the open, same place now, previous low (high) swept or not."""
    def __init__(s, d, f):
        k = d.datetime.dt.to_period(f); s.w = k.astype("category").cat.codes.values.astype(int); s.b = (d.datetime - k.dt.start_time).dt.days.values; n = 7 if f[0] == "W" else 31; m = s.w.max() + 1; g = {}
        for x in ("high", "low", "close"): Q = np.full((m, n), np.nan); Q[s.w, s.b] = d[x].values; g[x] = Q
        s.O = d.groupby(s.w).open.first().values; H, L = np.fmax.accumulate(g["high"], 1), np.fmin.accumulate(g["low"], 1); C = pd.DataFrame(g["close"]).ffill(axis=1).values; s.vol = pd.Series((H[:, -1] - L[:, -1]) / s.O).rolling(8 if n == 7 else 6).mean().shift(1).values; v, O = s.vol[:, None], s.O[:, None]; s.n, s.last = n, d.groupby(s.w).size().values
        s.A = {1: (O - L) / O / v, -1: (H - O) / O / v}; s.F = {1: s.A[-1], -1: s.A[1]}; s.C = {1: (O - C) / O / v, -1: (C - O) / O / v}; s.K = {1: L < np.r_[np.nan, L[:-1, -1]][:, None], -1: H > np.r_[np.nan, H[:-1, -1]][:, None]}
    def ask(s, i, side, e, ys, stop):
        """i = the day whose close I enter on. Share of lookalikes that went on to each price, and to the stop, before the period closed."""
        w, b = s.w[i], s.b[i]; a = np.arange(8, w); a = a[np.isfinite(s.vol[a]) & np.isfinite(s.C[side][a, b])]
        if len(a) < 20 or not np.isfinite(s.vol[w]): return None
        q = a[s.K[side][a, b] == s.K[side][w, b]]; a = q if len(q) >= 20 else a; k = a[np.argsort(abs(s.A[side][a, b] - s.A[side][w, b]) + abs(s.C[side][a, b] - s.C[side][w, b]))[:max(20, len(a) // 5)]]; u = s.O[w] * s.vol[w]
        g = s.F[side][k, -1] - np.maximum(s.F[side][k, b], 0); base = -s.C[side][w, b]; more = s.A[side][k, -1] - s.A[side][k, b]; now = s.A[side][w, b]
        T = np.array([side * (y - s.O[w]) / u for y in ys]); r = np.where(T > s.F[side][w, b], (s.F[side][k, -1][:, None] >= T[None]).mean(0), np.nan); S = side * (s.O[w] - stop) / u; return r, float((more >= max(S - now, 1e-9)).mean()), len(k)

F0 = ("lg", "dist", "frac", "stop", "height", "young", "far_u", "stretched", "slope", "metals", "energy", "indices", "eth"); BD = ("bw", "bm", "bws", "bms")
def feats(r, u, t, L):
    lo = lambda p: float(np.log(np.clip(p, .03, .97) / (1 - np.clip(p, .03, .97)))) if p is not None and np.isfinite(p) else 0.
    return dict(lg=np.log(1 / t), dist=np.log(t * r["stop_atr"]), frac=u, stop=np.log(r["stop_atr"]), height=np.log(r["height"]), young=float(r["phase"] == "early"), far_u=float(u > 1), stretched=float(r["dss"] <= 25 and r["ehl"] <= 25), slope=float(r["slope"] < 0), metals=float(r["cls"] == "metals"), energy=float(r["cls"] == "energy"), indices=float(r["cls"] == "indices"), eth=float(r["name"] == "ETH"),
                bw=lo(L["w"][u]), bm=lo(L["m"][u]), bws=lo(L["ws"]), bms=lo(L["ms"]))
def target(r, u): s = r["side"]; y = lr.fib(r["lo"], r["hi"], u if s > 0 else 1 - u); return y, s * (y - r["e"]) / r["S"]
def consult(r, Lw, Lm):
    s = r["side"]; ys = [target(r, u)[0] for u in LV]; stop = r["e"] - s * r["S"]; a, b = (Z.ask(r["i"], s, r["e"], ys, stop) for Z in (Lw, Lm)); nan = dict.fromkeys(LV, np.nan); return dict(w=dict(zip(LV, a[0])) if a else nan, m=dict(zip(LV, b[0])) if b else nan, ws=a[1] if a else np.nan, ms=b[1] if b else np.nan, n=(a[2] if a else 0, b[2] if b else 0))

def mat(R, cols): return np.column_stack([np.ones(len(R))] + [np.array([x[c] for x in R], float) for c in cols])
def odds(r, L, w, cols):
    q, out = 1., {}
    for u in LV:
        t = target(r, u)[1]
        if t < .2: out[u] = (t, 1.); continue
        x = feats(r, u, t, L); q = min(q, 1 / (1 + np.exp(-(w[0] + sum(a * x[c] for a, c in zip(w[1:], cols)))))); out[u] = (t, q)
    return out
def split(O, cost=0., risk=RISK):
    """Weights over LV with the best expected log growth. Targets already behind get nothing."""
    t = np.array([O[u][0] for u in LV]); p = np.array([O[u][1] for u in LV]); ok = W[(W[:, t < .3] == 0).all(1)] if (t < .3).any() else W; got = np.cumsum(ok * t, 1); left = 1 - np.cumsum(ok, 1); P = np.r_[1 - p[0], p[:-1] - p[1:], p[-1]]; E = np.log1p(risk * np.maximum(-1 - cost, -40)) * P[0]
    for i in range(5): E = E + P[i + 1] * np.log1p(risk * (got[:, i] - left[:, i].clip(0) - cost))
    w = ok[E.argmax()]; return w, float((w * (p * (t + 1) - 1)).sum() - cost)

def harvest(a):
    k, q = a; T, P, d, Z, done = lq.book(k, q, MULT); Lw, Lm = Lens(d, "W-SUN"), Lens(d, "M"); out = []; n = len(d)
    for r, p in zip(T.to_dict("records"), P):
        if r["arm"] != "real": continue
        L = consult(r, Lw, Lm); c = lq.FEE[r["cls"]] * r["e"] / r["S"]; ts = [target(r, u)[1] for u in LV]; one = [lq.result(p, (t,), (1.,), c) for t in ts]; F, A = p[0], p[1]; k0 = int((A >= 1).argmax()) if (A >= 1).any() else 9999; hit = [bool((F >= t).any() and (F >= t).argmax() < k0) for t in ts]; out.append(dict(r=dict(r, cost=c), L=L, one=one, hit=hit, rows=[dict(feats(r, u, t, L), y=float(h)) for u, t, h in zip(LV, ts, hit) if t >= .2]))
    return out

if __name__ == "__main__":
    o = pickle.load(open(sys.argv[1], "rb"))
    with ProcessPoolExecutor(6) as ex: D = [x for z in ex.map(harvest, o.items()) for x in z]
    pickle.dump(D, open(sys.argv[2] + ".all", "wb")); cut = pd.Timestamp("2018-01-01"); rng = np.random.default_rng(0); loss = lambda p, y: -1000 * np.mean(y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1)))
    tr, te = [x for x in D if x["r"]["date"] < cut], [x for x in D if x["r"]["date"] >= cut]; f = lambda Q: [y for x in Q for y in x["rows"]]; Y = lambda R: np.array([x["y"] for x in R]); print(len(tr), "trades before 2018,", len(te), "since")
    print("prediction error on trades since 2018, lower is better"); M = {}
    for nm, cols in (("distance and range", F0), ("+ Brighter Data, week and month", F0 + BD)):
        w = M[nm] = irls(mat(f(tr), cols), Y(f(tr)), l2=10.); s = []
        for lab, Q in (("all", te), ("BTC+ETH", [x for x in te if x["r"]["cls"] == "crypto"]), ("metals", [x for x in te if x["r"]["cls"] == "metals"])): R = f(Q); s.append(f"{lab} {loss(1 / (1 + np.exp(-mat(R, cols) @ w)), Y(R)):.1f}")
        print(f"  {nm:34s}", "  ".join(s))
    cols = F0 + BD; w = M["+ Brighter Data, week and month"]; R = f(te); p = 1 / (1 + np.exp(-mat(R, cols) @ w)); print("  said > happened since 2018:", " ".join(f"{100 * g.p.mean():.0f}>{100 * g.y.mean():.0f}" for _, g in pd.DataFrame(dict(p=p, y=Y(R))).groupby(pd.cut(p, [0, .05, .1, .2, .3, .4, .5, .7, 1]), observed=True)))
    print("  Brighter Data weights:", " ".join(f"{c} {v:+.2f}" for c, v in zip(cols, w[1:]) if c in BD))
    print("\nsplits on trades since 2018: avg R | deepest losing stretch | growth risking 2%"); FX = {"50/25/25 to the far side": (.5, .25, 0, .25, 0), "25/25/25/25 with a runner": (.25, .25, 0, .25, .25), "all to the far side": (0, 0, 0, 1, 0)}
    for lab, G in (("BTC+ETH", ("BTC", "ETH")), ("BTC", ("BTC",)), ("gold+silver", ("GOLD", "SILVER")), ("all nine", tuple(lq.ASSETS))):
        Q = sorted([x for x in te if x["r"]["name"] in G], key=lambda x: x["r"]["date"]); one = np.array([x["one"] for x in Q]); S = [split(odds(x["r"], x["L"], w, cols), x["r"]["cost"]) for x in Q]; w_ = np.array([s[0] for s in S]); ev = np.array([s[1] for s in S])
        def show(n, y): e = np.cumsum(y); print(f"  {lab:12s}{n:34s} n={len(y):4d} {y.mean():+.2f}R | {(np.maximum.accumulate(np.r_[0, e])[1:] - e).max():.0f}R | {100 * (np.exp(np.log1p(RISK * y).sum()) - 1):+.0f}%")
        for n, v in FX.items(): show(n, one @ np.array(v))
        show("ticket's own split", (one * w_).sum(1)); 
        if (ev > 0).sum() > 9: show("ticket's split, only where it expects a profit", (one * w_).sum(1)[ev > 0])
        print("               average split", dict(zip(LV, w_.mean(0).round(2))))
    pickle.dump(dict(cols=cols, w=irls(mat(f(D), cols), Y(f(D)), l2=10.), w_past=w), open(sys.argv[2], "wb"))
