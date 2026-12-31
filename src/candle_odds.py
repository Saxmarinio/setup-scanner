"""Live candle odds for the page, Brighter Data style.   candle_odds.py check bars.pkl
Past days / weeks / months that looked like this one at the same point: same distance from the open, same high so far, same low so far, all in units of the
candle's recent usual range. What they went on to do is the answer. The page does the sum in the browser with the live price; this file packs the history and checks the sum on the past."""
import json, os, sys, numpy as np, pandas as pd
H4, FRAMES = pd.Timedelta(hours=4), {"D": ("D", 6, 14), "W": ("W-SUN", 42, 8), "M": ("M", 186, 6)}

def table(q, f):
    """One row per finished or forming candle; columns are 4H steps. c, h, l = close / high / low so far, from the open, in usual ranges."""
    p, n, back = FRAMES[f]; k = q.datetime.dt.to_period(p); t0 = k.dt.start_time; w = k.astype("category").cat.codes.values.astype(int); b = ((q.datetime - t0) // H4).values.astype(int); m = w.max() + 1; A = {}
    for x in ("high", "low", "close"): Z = np.full((m, n), np.nan); Z[w, b] = q[x].values; A[x] = Z
    O = q.groupby(w).open.first().values; size = np.array([len(pd.date_range(s, e, freq="4h", inclusive="left")) for s, e in zip(t0.groupby(w).first(), (k.groupby(w).first() + 1).dt.start_time)]); full = np.bincount(w, minlength=m) >= .97 * size
    H, L = np.fmax.accumulate(A["high"], 1), np.fmin.accumulate(A["low"], 1); C = pd.DataFrame(A["close"]).ffill(axis=1).values; r = np.log(H[:, -1] / L[:, -1]); vol = pd.Series(np.where(full, r, np.nan)).rolling(back, min_periods=back - 1).mean().shift(1).values; u = lambda X: np.log(X / O[:, None]) / vol[:, None]
    # months differ in length: step g of n is the same SHARE of the month gone, so a 31-day month near its end is not matched with one already finished
    at = np.maximum(np.round((np.arange(n)[None] + 1) / n * size[:, None]).astype(int) - 1, 0) if f == "M" else np.tile(np.arange(n), (m, 1)); s = lambda X: np.take_along_axis(u(X), at, 1)
    return dict(O=O, vol=vol, c=s(C), h=s(H), l=s(L), full=full, size=size, start=t0.groupby(w).first().values, b=b, w=w, hi=H[:, -1], lo=L[:, -1])

def alike(T, use, j, c, h, l):
    """The fifth (at least 40) of past candles nearest to now at step j. j = -1: nothing has happened yet, use them all."""
    if j < 0: return use
    s = lambda X: max(np.nanstd(X[use, j]), 1e-9); d = abs(T["c"][use, j] - c) / s(T["c"]) + .5 * abs(T["h"][use, j] - h) / s(T["h"]) + .5 * abs(T["l"][use, j] - l) / s(T["l"]); return use[np.argsort(d, kind="stable")[:max(40, len(use) // 5)]]

def odds(T, k, j, c, h, l):
    """What those candles did from here: their further move is added to where price is NOW."""
    end = lambda X: X[k, -1]; at = (lambda X: X[k, j]) if j >= 0 else (lambda X: 0. * X[k, 0]); C, up, dn = c + end(T["c"]) - at(T["c"]), end(T["h"]), end(T["l"]); newh, newl = up > at(T["h"]) + 1e-9, dn < at(T["l"]) - 1e-9
    reach_up = np.where(newh, up - at(T["c"]), -np.inf); reach_dn = np.where(newl, at(T["c"]) - dn, -np.inf); return dict(green=float((C > 0).mean()), high_in=float((~newh).mean()), low_in=float((~newl).mean()), C=C, up=reach_up, dn=reach_dn)

def pack(q, f, keep=1400):
    """Integers, a hundredth of a usual range; the page needs only finished candles."""
    T = table(q, f); ok = np.where(T["full"] & np.isfinite(T["vol"]))[0][-keep:]; z = lambda X: np.where(np.isfinite(X[ok]), np.round(X[ok] * 100), 0).astype(int).tolist(); r = np.log(T["hi"] / T["lo"]); back = FRAMES[f][2]; done = np.where(T["full"])[0]
    return dict(n=FRAMES[f][1], c=z(T["c"]), h=z(T["h"]), l=z(T["l"]), vol=round(float(r[done[-back:]].mean()), 5), first=str(T["start"][ok[0]])[:10], count=len(ok))

def refresh(sym, q, out, today):
    """The history file is big and hardly changes, so it is rewritten on Mondays only. The usual range moves daily and goes in the coin's own file."""
    K = {k: pack(q, k) for k in FRAMES}
    if today.weekday() == 0 or not os.path.exists(out):
        with open(out, "w") as f: json.dump(dict(sym=sym, frames=K), f, separators=(",", ":"))
    return {k: v["vol"] for k, v in K.items()}

def check(q, since="2020-01-01"):
    """Walk forward: each candle is judged only from candles finished before it."""
    R = []
    for f, (_, n, _) in FRAMES.items():
        T = table(q, f); steps = {"D": (0, 1, 2, 3, 4), "W": (2, 5, 11, 17, 23, 29, 35), "M": (5, 17, 41, 65, 89, 113, 143, 165, 180)}[f]
        for i in np.where(T["full"] & np.isfinite(T["vol"]) & (T["start"] >= np.datetime64(since)))[0]:
            use = np.arange(i); use = use[T["full"][use] & np.isfinite(T["vol"][use])]
            if len(use) < 40: continue
            for j in steps:
                c, h, l = T["c"][i, j], T["h"][i, j], T["l"][i, j]; o = odds(T, alike(T, use, j, c, h, l), j, c, h, l); H, L, C = T["h"][i, -1], T["l"][i, -1], T["c"][i, -1]
                R += [(f, j, "closes green", o["green"], C > 0), (f, j, "high already in", o["high_in"], H <= h + 1e-9), (f, j, "low already in", o["low_in"], L >= l - 1e-9)]
                for x in (.25, .5): R += [(f, j, "touches a level", float(((o["up"] >= x) if c + x > h else np.ones(1)).mean()), H >= c + x), (f, j, "touches a level", float(((o["dn"] >= x) if c - x < l else np.ones(1)).mean()), L <= c - x)] if c + x > h and c - x < l else []
    return pd.DataFrame(R, columns="f j q p y".split())

if __name__ == "__main__":
    import pickle; o = pickle.load(open(sys.argv[2], "rb"))
    for k in ("BTC", "ETH"):
        D = check(o[k][["datetime", "open", "high", "low", "close"]].reset_index(drop=True))
        for (f, q), g in D.groupby(["f", "q"]): g = g.assign(y=g.y.astype(float)); b = pd.cut(g.p, [-.01, .1, .3, .5, .7, .9, 1.01]); print(k, f, f"{q:16s} n={len(g):5d}", "said>happened", " ".join(f"{100 * z.p.mean():.0f}>{100 * z.y.mean():.0f}({len(z)})" for _, z in g.groupby(b, observed=True)), "| error %.3f, always saying the average %.3f" % (((g.p - g.y) ** 2).mean(), g.y.var()))
