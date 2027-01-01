"""Runs the plan in PREREG_2027-01-01.md.   test.py crypto|rep [surrogates]  ->  data/regime_out_<which>.pkl"""
import pickle, sys, time, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "src")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, liquid as lq, liquid_ticket as lt, vol_regime as vr
from detectors import living_range as lr
SPLIT, BURN, BLOCK = (.25,) * 4, 365, 40; LV = (.31, .5, 1., 1.5)
SET = dict(crypto=dict(names=("BTC", "ETH"), rank=365, mn=180, rv=30, yr=365, start="2021-03-25"), rep=dict(names=("S&P 500", "NASDAQ", "GOLD", "OIL"), rank=252, mn=126, rv=21, yr=252, start=None))

def visits(d, Z, tol=.04, target=.5):
    """(day, side, held) for each edge visit. Box = the one known the day before."""
    h, l, c = d.high.values, d.low.values, d.close.values; n = len(c); cur, away, out = None, {1: False, -1: False}, []
    for i in range(1, n):
        z = Z[i - 1]
        if z is None: continue
        if z["id"] != cur: cur, away = z["id"], {1: False, -1: False}
        W = np.log(z["hi"] / z["lo"])
        for s in (1, -1):
            E = z["lo"] if s > 0 else z["hi"]; g = s * np.log((l[i] if s > 0 else h[i]) / E)
            if away[s] and g <= tol * W:
                away[s] = False; y = lr.fib(z["lo"], z["hi"], target if s > 0 else 1 - target); bk = s * np.log(c[i:] / E) < -.25 * W; ok = (h[i:] >= y) if s > 0 else (l[i:] <= y); ok[0] = False
                b = int(bk.argmax()) if bk.any() else n; k = int(ok.argmax()) if ok.any() else n
                if min(b, k) < n: out.append((i, s, float(k <= b)))
            elif not away[s] and g > .15 * W: away[s] = True
    return out

def tickets(name, q, mult):
    T, P, d, Z, done = lq.book(name, q, mult, pct=.01); out = []
    for r, p in zip(T.to_dict("records"), P):
        if r["arm"] != "real" or not len(p[0]): continue
        out.append((r["i"], r["side"], lq.result(p, [lt.target(r, u)[1] for u in LV], SPLIT, lq.FEE[r["cls"]] * r["e"] / r["S"])))
    return out, d, Z, done

def crossings(d, Z, done):
    """(day, range start, +1 if the high was touched more / -1 low / 0, broke up?) at each crossing of the middle."""
    c, h, l = d.close.values, d.high.values, d.low.values; end = {r["start"]: r["dir"] for r in done if "conf" in r}; out = []; up = lambda n: c[n] > lr.fib(Z[n]["lo"], Z[n]["hi"], .5)
    for n in range(1, len(c)):
        z, y = Z[n], Z[n - 1]
        if z is None or y is None or y["start"] != z["start"] or z["start"] not in end or z["age"] < 15 or z["out"] or up(n) == up(n - 1): continue
        W = np.log(z["hi"] / z["lo"]); v = slice(z["start"], n + 1); a, b = lq.visits(h[v], l[v], z["lo"], 1, W), lq.visits(h[v], l[v], z["hi"], -1, W); out.append((n, z["start"], int(np.sign(b - a)), float(end[z["start"]] > 0)))
    return out

def find(name, q, mult=2., **k): t, d, Z, done = tickets(name, q, mult); return dict(A=visits(d, Z, **k), B=t, X=crossings(d, Z, done), n=len(d), date=d.datetime.values)

def labels(iv, close, c, rank=None, cut=50, rv=None, gap=0, smooth=1):
    """day-indexed: 1 stressed, 0 calm, nan unknown."""
    s = iv.reindex(close.index).ffill(limit=5); R = vr.rank(s.dropna(), rank or c["rank"], c["mn"]).reindex(close.index); g = s - np.log(close).diff().rolling(rv or c["rv"]).std() * np.sqrt(c["yr"]) * 100
    if smooth > 1: R, g = R.rolling(smooth).mean(), g.rolling(smooth).mean()
    return {"nervous": (R > cut).astype(float).where(R.notna()).values, "outrun": (g < gap).astype(float).where(g.notna()).values}

def rows(E, L, lo=0, hi=10 ** 9, at=None):
    """events -> array (i, side, value, stressed). Label = the day before."""
    out = {}
    for lab, v in L.items():
        for o in "AB":
            out[lab, o] = np.array([(i, s, y, v[(i - 1) if at is None else at[i - 1]]) for i, s, y in E[o] if lo < i < hi] or np.zeros((0, 4)), float).reshape(-1, 4)
            out[lab, o] = out[lab, o][np.isfinite(out[lab, o][:, 3])]
    return out

KEYS = [(a, b, s) for a in ("nervous", "outrun") for b in "AB" for s in (0, 1, -1)]
def stats(R):
    """calm minus stressed, pooled over the list of assets"""
    o = []
    for a, b, s in KEYS:
        x = np.concatenate([r[a, b] for r in R]); x = x[x[:, 1] == s] if s else x; u, v = x[x[:, 3] == 0, 2], x[x[:, 3] == 1, 2]; o.append(u.mean() - v.mean() if min(len(u), len(v)) >= 3 else np.nan)
    return np.array(o)

def boot(n, m, rng, p=1 / BLOCK):
    """stationary block bootstrap: m day numbers out of 0..n-1"""
    new = rng.random(m) < p; new[0] = True; st = rng.integers(0, n, m); ix = np.empty(m, int)
    for t in range(m): ix[t] = st[t] if new[t] else (ix[t - 1] + 1) % n
    return ix

class Pool:
    """days since the volatility index began, as candles relative to the previous close"""
    def __init__(s, q, d, start):
        D = d.datetime.values; s.k = int(np.searchsorted(D, np.datetime64(start))); day = np.searchsorted(D, q.datetime.values.astype("datetime64[D]").astype(D.dtype)); m = int(round(len(q) / len(d))); cnt = np.bincount(day, minlength=len(d)); pc = np.r_[np.nan, d.close.values[:-1]]; s.m = m
        X = q[["open", "high", "low", "close"]].values; s.ok = np.array([j for j in range(max(s.k, 1), len(d)) if cnt[j] == m]); first = np.searchsorted(day, s.ok); s.r = np.stack([X[f:f + m] / pc[j] for f, j in zip(first, s.ok)]); s.g = np.log(s.r[:, -1, 3]); s.date, s.p0 = D, pc[s.ok[0]]
    def make(s, ix, dates):
        pc = s.p0 * np.exp(np.r_[0, np.cumsum(s.g[ix])[:-1]]); x = (s.r[ix] * pc[:, None, None]).reshape(-1, 4); t = (dates[:, None] + (np.arange(s.m) * np.timedelta64(24 // s.m, "h"))[None]).reshape(-1)
        return pd.DataFrame(dict(datetime=t, open=x[:, 0], high=x[:, 1], low=x[:, 2], close=x[:, 3], volume=1.))

def load(which):
    c = SET[which]; o = pickle.load(open("data/regime.pkl" if which == "crypto" else "data/regime_rep.pkl", "rb")); return c, {k: o[k] for k in c["names"]}
def start(c, x): return c["start"] or str(max(x["iv"].index[0], x["d"].datetime.iloc[2]))[:10]

def init(which):
    global C, O, PL, LB; C, O = load(which); PL = {k: Pool(x["q"], x["d"], start(C, x)) for k, x in O.items()}; LB = {k: labels(x["iv"], x["d"].set_index("datetime").close, C) for k, x in O.items()}
def one(seed):
    """one rebuilt history -> (null A, null B, touch cells A)"""
    rng = np.random.default_rng(seed); A, B, X = [], [], []; shared = None
    for k, P in PL.items():
        n = len(P.ok)
        if C["start"]: shared = boot(n, n + BURN, rng) if shared is None else shared; ix = shared                  # BTC and ETH: same dates, same cuts
        else: ix = boot(n, n + BURN, rng)
        dates = P.date[P.ok]; step = np.timedelta64(1, "D"); pre = dates[0] - step * np.arange(BURN, 0, -1); E = find(k, P.make(ix, np.r_[pre, dates])); real = {a: np.r_[np.full(BURN, np.nan), v[P.ok]] for a, v in LB[k].items()}; own = {a: v[P.ok][ix] for a, v in LB[k].items()}
        A.append(rows(E, real, BURN)); B.append(rows(E, own, BURN)); X.append(cross(E, real, BURN))
    return stats(A), stats(B), cells(X), [len(a["outrun", o]) for a in A for o in "AB"], [a["outrun", o][:, 2].mean() for a in A for o in "AB"]

def cross(E, L, lo=0): return {a: [(j, k, u, v[i - 1]) for i, j, k, u in E["X"] if i > lo and np.isfinite(v[i - 1])] for a, v in L.items()}
def cells(X):
    """share that broke UP: {label: [low more calm, low more stressed, high more calm, high more stressed]}, each range counted once per cell; and the number of ranges"""
    o = {}
    for a in X[0]:
        g = {}
        for n, x in enumerate(X):
            for j, k, u, v in x[a]:
                if k: g.setdefault((k, v), {})[n, j] = u
        z = [list(g.get((k, v), {}).values()) for k in (-1, 1) for v in (0., 1.)]; o[a] = [(np.mean(y) if y else np.nan, len(y)) for y in z]
    return o

if __name__ == "__main__":
    which, N = sys.argv[1], int(sys.argv[2]); init(which); t = time.time(); real = {k: find(k, x["q"]) for k, x in O.items()}; print("real run", round(time.time() - t, 1), "s", {k: (len(v["A"]), len(v["B"])) for k, v in real.items()})
    with ProcessPoolExecutor(7, initializer=init, initargs=(which,)) as ex: S = list(ex.map(one, range(N), chunksize=2))
    pickle.dump(dict(real=real, sur=S), open(f"data/regime_out_{which}{'_try' if N < 50 else ''}.pkl", "wb")); print("done", N, round(time.time() - t), "s")
    n = np.array([s[3] for s in S]); m = np.array([s[4] for s in S]); print("events per rebuilt history", n.mean(0).round(0), " level", m.mean(0).round(2)); R = [rows(real[k], LB[k]) for k in real]; print("events real                 ", [len(r["outrun", o]) for r in R for o in "AB"], " level", [round(r["outrun", o][:, 2].mean(), 2) for r in R for o in "AB"])
