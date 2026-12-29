#!/usr/bin/env python3
"""How likely is a target to be hit before the stop?  Learned from every past trade on the living ranges.
For each entry, targets are laid on a grid from the entry to the far side of the range, and each is described by
what is there (fib, order block, stacked wicks, equal highs / lows, average, noodle, open) and what is in the way.
  target_odds.py harvest bars.pkl trades.npz.pkl out.pkl [max trades per coin]
  target_odds.py fit a.pkl b.pkl c.pkl model.json"""
import json, os, pickle, sys, warnings, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import backtest_plan as bp
from detectors import living_range as lr, noodle, oscillators as osc
warnings.filterwarnings("ignore"); N = 360
KINDS = ("fib", "ob", "wicks", "equal", "ma", "noodle", "open")


class Levels:
    """Everything a coin's chart holds at a daily close, for either direction."""
    def __init__(s, d, sym):
        s.d, s.B = d, bp.daily_book(d, sym); s.h, s.l, s.c, s.o = (d[k].values for k in ("high", "low", "close", "open")); s.a = s.B["a"]; t = d.datetime
        nd = noodle.money_noodle(d); s.nd = nd[["upper", "main", "lower"]].values; s.opens = np.array([d.open.groupby(t.dt.to_period(f)).transform("first").values for f in ("W-SUN", "M", "Y")]).T

    def at(s, D, lo, hi, start, side):
        """[(kind, price)] between lo and hi that a trade in direction `side` would run into."""
        at = s.a[D]; out = [("fib", lr.fib(lo, hi, f)) for f in (.31, .5, .69, .75)]
        out += [("ob", z[1] if side > 0 else z[2]) for z in s.B["obs"] if z[0] == -side and z[3] <= D < z[4]]
        out += [("ma", s.B["ma"][k][D]) for k in s.B["ma"]] + [("noodle", s.nd[D, 2 if side > 0 else 0])] + [("open", y) for y in s.opens[D]]
        w = np.sort((s.h if side > 0 else s.l)[max(start, D - 180):D + 1]); i = 0                 # stacked wicks: 4+ daily extremes inside 0.2 ATR
        while i < len(w):
            j = np.searchsorted(w, w[i] + .2 * at, side="right")
            if j - i >= 4: out.append(("wicks", w[i:j].mean())); i = j
            else: i += 1
        f = [p for k, p in s.B["fr"][side] if start - 5 <= k <= D and side * (p - (s.h[k - 3:D + 1].max() if side > 0 else s.l[k - 3:D + 1].min())) >= -.02 * at]
        f = sorted(f); out += [("equal", (x + y) / 2) for x, y in zip(f, f[1:]) if y - x < .15 * at]          # equal highs / lows nobody has taken yet
        return [(k, y) for k, y in out if np.isfinite(y) and lo * .999 <= y <= hi * 1.001]


class Day:
    """Brighter Data's daily candle: of past days with a similar adverse move by this hour, how many went on to reach this far from the open."""
    def __init__(s, q):
        k = q.datetime.dt.floor("D"); s.w = k.astype("category").cat.codes.values.astype(int); s.b = (q.datetime.dt.hour // 4).values; n = s.w.max() + 1; H, L = np.full((n, 6), np.nan), np.full((n, 6), np.nan); O = q.groupby(s.w).open.first().values
        H[s.w, s.b], L[s.w, s.b] = q.high.values, q.low.values; up = np.fmax.accumulate((H - O[:, None]) / O[:, None], axis=1); dn = np.fmax.accumulate((O[:, None] - L) / O[:, None], axis=1)
        s.vol = pd.Series(up[:, -1] + dn[:, -1]).rolling(14).mean().shift(1).values; s.O = O; s.up, s.dn = up / s.vol[:, None], dn / s.vol[:, None]
    def near(s, j, side):
        w, b = s.w[j], s.b[j]; a = slice(max(20, w - 400), w); G, B = (s.up, s.dn) if side > 0 else (s.dn, s.up)
        x = B[w, b - 1] if b else 0.; past = B[a, b - 1] if b else np.zeros(w - a.start); k = np.argsort(np.abs(past - x))[:max(60, (w - a.start) // 4)]; return np.sort(G[a, -1][k]), s.O[w], s.vol[w]
    @staticmethod
    def share(z, side, y): g, O, v = z; return 1 - np.searchsorted(g, side * (y - O) / O / v) / len(g)


def frame(q): return q.groupby(q.datetime.dt.floor("D")).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")).reset_index()

BASE = ("lg", "dist", "frac", "stop"); CTX = ("p0.31", "p0.5", "p0.69", "pedge", "pob", "young", "swing", "visits", "near30", "near60", "slope", "slope_against"); STO = ("dss4", "ehl4", "dssD", "ehlD", "t4", "tD"); HERE = tuple("at_" + k for k in KINDS); WAY = tuple("way_" + k for k in KINDS if k != "fib"); BD = ("bd_day",)
ALL = BASE + CTX + STO + HERE + WAY + BD

def describe(tr, y, lv, bd, at):
    """Features of one target price y for trade tr (a dict)."""
    s, e, S = tr["side"], tr["e"], tr["stop_dist"]; T = s * (y - e); m = tr["age"] % 30; m6 = tr["age"] % 60; old = tr["age"] >= 25; f = dict.fromkeys(ALL, 0.)
    f.update(lg=np.log(S / T), dist=np.log(T / at), frac=T / tr["far_dist"], stop=np.log(S / at)); f["p" + tr["place"]] = 1.
    f.update(young=float(tr["phase"] == "early"), swing=float(tr["swing"]), visits=np.log1p(tr["visits"]), near30=float(old and (m >= 25 or m <= 1)), near60=float(old and (m6 >= 50 or m6 <= 2)), slope=float(tr["slope"] > 0), slope_against=float(tr["slope"] < 0))
    f.update({k: tr[k] / 100 - .5 for k in ("dss4", "ehl4", "dssD", "ehlD")}, t4=tr["t4"] / 2, tD=tr["tD"] / 2)
    for k, p in lv:
        if abs(p - y) <= .25 * at: f["at_" + k] = 1.
        elif k != "fib" and s * (p - e) > .1 * at and s * (y - p) > 0: f["way_" + k] = min(f["way_" + k] + .5, 1.5)
    b = np.clip(Day.share(bd, s, y), .01, .99); f["bd_day"] = np.log(b / (1 - b)); return f


def trade(r): return dict(side=r.side, e=r.e, stop_dist=r.S * r.atrp * r.e, far_dist=r.T3 * r.atrp * r.e, age=r.age, phase=r.phase, swing=r["into"] < 0, visits=max(r.visits, 0), slope=r["shape"], place=r.place, dss4=r.dss4, ehl4=r.ehl4, dssD=r.dssD, ehlD=r.ehlD, t4=(r.tdss4 > 0) + (r.tehl4 > 0) + 0., tD=(r.tdssD > 0) + (r.tehlD > 0) + 0.)


def one(job):
    sym, q, T, cap = job; q = q.reset_index(drop=True); d = frame(q); Lv, bd = Levels(d, sym), Day(q); H, L = q.high.values, q.low.values; day = np.searchsorted(d.datetime.values, q.datetime.dt.floor("D").values) - 1; out = []
    if len(T) > cap: T = T.sample(cap, random_state=zlib.crc32(sym.encode()) % 2 ** 31)
    for _, r in T.iterrows():
        D = day[r.J]; at = r.atrp * r.e; tr = trade(r); s, e = r.side, r.e; lv = Lv.at(D, r.lo, r.hi, int(r.start), s); z = slice(r.J, r.J + N); fav, adv = ((H[z] - e), (e - L[z])) if s > 0 else ((e - L[z]), (H[z] - e)); fav = fav.copy(); fav[0] = -9e9
        k0 = np.argmax(adv >= tr["stop_dist"]) if (adv >= tr["stop_dist"]).any() else N; run = np.maximum.accumulate(fav); g = bd.near(r.J, s)
        ys = [e + s * tr["far_dist"] * u for u in np.linspace(.12, 1, 8)] + [p for k, p in lv if s * (p - e) > .12 * tr["far_dist"]][:6]
        for y in ys:
            hit = run >= s * (y - e); k1 = int(np.argmax(hit)) if hit[-1] else N; f = describe(tr, y, lv, g, at); out.append((sym, r.date, float(k1 < k0), k1 if k1 < k0 else -1, *(f[k] for k in ALL)))
    return pd.DataFrame(out, columns=("sym", "date", "hit", "bars") + ALL).astype({k: "f4" for k in ALL + ("hit",)})


def irls(X, y, l2=20.):
    w = np.zeros(X.shape[1]); R = np.eye(X.shape[1]) * l2; R[0, 0] = 0
    for _ in range(12):
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (y - p) - R @ w; H = (X * (p * (1 - p) + 1e-6)[:, None]).T @ X + R; w += np.linalg.solve(H, g)
    return w
def mat(T, cols): return np.column_stack([np.ones(len(T))] + [T[k].values.astype(float) for k in cols])
def prob(T, cols, w): return 1 / (1 + np.exp(-mat(T, cols) @ w))


if __name__ == "__main__":
    if sys.argv[1] == "harvest":
        o = pickle.load(open(sys.argv[2], "rb")); T = pd.read_pickle(sys.argv[3]); T = T[T.arm == "real"]; cap = int(sys.argv[5]) if len(sys.argv) > 5 else 250; J = [(k, o[k], g, cap) for k, g in T.groupby("sym")]
        if len(sys.argv) > 6: J = J[::int(sys.argv[6])]
        with ProcessPoolExecutor(int(os.environ.get("PROCS", 3))) as ex: R = pd.concat(ex.map(one, J), ignore_index=True)
        R.to_pickle(sys.argv[4]); print(len(J), "coins", len(R), "targets, hit %.0f%%" % (100 * R.hit.mean())); sys.exit()
    A, Bx, C = (pd.read_pickle(p) for p in sys.argv[2:5]); cut = pd.Timestamp("2025-01-01"); tr = A[A.date < cut]; sets = (("same coins 2025-26", A[A.date >= cut]), ("other coins 2025-26", Bx[Bx.date >= cut]), ("2018-22", C[C.date < "2021-12-01"]))
    def loss(p, y): p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    print("learning on", len(tr), "targets before 2025. Error on unseen data, lower is better (x1000), and change from adding each group")
    G = (("distance only", BASE), ("+ range context", BASE + CTX), ("+ stochastics", BASE + STO), ("+ what is at the target", BASE + HERE), ("+ what is in the way", BASE + WAY), ("+ Brighter Data daily", BASE + BD), ("everything", ALL)); ref = {}
    for nm, cols in (("random walk, stop/(stop+target)", None),) + G:
        r = []
        for sn, S in sets:
            p = 1 / (1 + np.exp(-S.lg.values)) if cols is None else prob(S, cols, irls(mat(tr, cols), tr.hit.values)); v = 1000 * loss(p, S.hit.values); ref.setdefault(sn, None)
            if nm == "distance only": ref[sn] = v
            r.append("%6.1f%s" % (v, " (%+.1f)" % (v - ref[sn]) if ref[sn] and nm != "distance only" else "       "))
        print(f"  {nm:34s}", " | ".join(r))
    w = irls(mat(tr, ALL), tr.hit.values); ms = tr.date.dt.to_period("M"); um = ms.unique(); rng = np.random.default_rng(0); ix = {m: np.nonzero((ms == m).values)[0] for m in um}; Xt, yt = mat(tr, ALL), tr.hit.values
    bs = np.array([irls(Xt[k], yt[k]) for k in (np.concatenate([ix[m] for m in rng.choice(um, len(um))])[::4] for _ in range(24))]); se = bs.std(0) / 1.0; other = irls(mat(sets[1][1], ALL), sets[1][1].hit.values); old = irls(mat(sets[2][1], ALL), sets[2][1].hit.values)
    print("\nweights (odds change), t, and the same weight learned separately on other coins 25-26 and on 2018-22"); [print(f"  {k:14s} {w[i + 1]:+.2f}  t {w[i + 1] / se[i + 1]:+.1f}   other {other[i + 1]:+.2f}  old {old[i + 1]:+.2f}" + ("   <- same sign everywhere" if abs(w[i + 1] / se[i + 1]) > 2 and w[i + 1] * other[i + 1] > 0 and w[i + 1] * old[i + 1] > 0 else "")) for i, k in enumerate(ALL)]
    print("\ncalibration, everything model"); 
    for sn, S in sets: p = prob(S, ALL, w); b = pd.cut(p, [0, .3, .4, .5, .6, .7, .8, .9, 1]); g = pd.DataFrame(dict(p=p, y=S.hit.values)).groupby(b, observed=True); print("  " + sn, " ".join(f"{100 * x.p.mean():.0f}>{100 * x.y.mean():.0f}" for _, x in g))
    full = pd.concat([A, Bx, C]); json.dump(dict(cols=ALL, w=irls(mat(full, ALL), full.hit.values).tolist(), n=len(full), made=str(pd.Timestamp.now())[:10]), open(sys.argv[5], "w"))
