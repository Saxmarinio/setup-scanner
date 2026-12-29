#!/usr/bin/env python3
"""The user's range trade on liquid assets only: BTC, ETH, metals, energy, indices.   liquid.py fetch out.pkl btc_eth.pkl older.pkl | book bars.pkl out.pkl
Entry: price touches, wicks beyond, or closes beyond the range edge, then a DAILY CLOSE back inside. Stop just past the furthest wick. Targets next fib, 0.5, far side.
BTC / ETH are followed on 4H candles after entry, the rest on daily candles (stop counted first when a candle holds both)."""
import pickle, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from backtest_ranges import CFG
from detectors import living_range as lr, ranges as rg, oscillators as osc
from backtest_plan import turns
ASSETS = {"BTC": ("crypto", "BTCUSDT"), "ETH": ("crypto", "ETHUSDT"), "GOLD": ("metals", "GC=F"), "SILVER": ("metals", "SI=F"), "COPPER": ("metals", "HG=F"), "OIL": ("energy", "CL=F"), "NATGAS": ("energy", "NG=F"), "S&P 500": ("indices", "ES=F"), "NASDAQ": ("indices", "NQ=F")}
TWIN = {"GC=F": "GLD", "SI=F": "SLV", "HG=F": None, "CL=F": "USO", "NG=F": "UNG", "ES=F": "SPY", "NQ=F": "QQQ"}      # dead futures candles take their high and low from the ETF, scaled to the futures close
FEE = dict(crypto=.001, metals=.0004, energy=.0006, indices=.0003); HOLD = 90                      # calendar days a trade may live


def daily(q): return q.groupby(q.datetime.dt.floor("D")).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")).reset_index()

def visits(h, l, y, s, W):
    n, away = 0, True
    for a in (l if s > 0 else h):
        g = s * np.log(a / y)
        if away and g <= .04 * W: n += 1; away = False
        elif not away and g > .15 * W: away = True
    return n

def swing(d, name, k=1.): return np.clip(np.broadcast_to(rg.bounce_series(d, mult=CFG["bounce_atr_mult"], fixed=.08 if name == "BTC" else None), len(d)) * k, .01, .5)

def ranges(d, name, k=1.): lr.HOLD_DAYS = 21 if ASSETS[name][0] == "crypto" else 15; return lr.run(*(d[x].values for x in ("open", "high", "low", "close")), swing(d, name, k))

def book(name, q, k=1., pad=.25, seed=0, pct=None):
    """One row per trade, plus its path: best / worst move and close, in R, candle by candle."""
    cl = ASSETS[name][0]; d = daily(q) if cl == "crypto" else q.reset_index(drop=True); o, h, l, c = (d[x].values.astype(float) for x in ("open", "high", "low", "close")); D, n = d.datetime.values, len(d); Z, done = ranges(d, name, k); pc = np.r_[np.nan, c[:-1]]; a = pd.Series(np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))).rolling(14).mean().values
    X = [np.asarray(f(d), float) for f in (osc.dss, osc.ehlers_stoch)]; T_ = [turns(x) for x in X]; ma50, ma200 = (pd.Series(c).rolling(w).mean().values for w in (50, 200)); t = d.datetime; col = {f: np.sign(g.c - g.o).shift(1).reindex(t.dt.to_period(f)).values for f in ("Y", "M", "W-SUN") for g in [d.groupby(t.dt.to_period(f)).agg(o=("open", "first"), c=("close", "last"))]}
    qt, QH, QL, QC, QO = q.datetime.values, q.high.values, q.low.values, q.close.values, q.open.values; rows, P, last = [], [], {}; rng = np.random.default_rng(seed)
    def path(i, s, e, S):
        j = int(np.searchsorted(qt, D[i] + np.timedelta64(1, "D"))); m = int(np.searchsorted(qt, D[i] + np.timedelta64(1 + HOLD, "D")))
        return ((QH[j:m] - e) if s > 0 else (e - QL[j:m])) / S, ((e - QL[j:m]) if s > 0 else (QH[j:m] - e)) / S, s * (QC[j:m] - e) / S, m >= len(qt), s * (e - QO[j:m]) / S
    for i in range(220, n - 1):
        z = Z[i - 1]
        if z is None or Z[i] is None or z["hi"] - z["lo"] < 2 * a[i]: continue
        lo, hi = z["lo"], z["hi"]; W = np.log(hi / lo)
        for s in (1, -1):
            E = lo if s > 0 else hi; w = l[i] if s > 0 else h[i]
            if s * (c[i] - E) <= 0 or Z[i]["out"] == -s: continue
            if z["out"] == -s: v = z["out_i"]; kind, far, E2 = "body", (l[v:i + 1].min() if s > 0 else h[v:i + 1].max()), (c[v:i].min() if s > 0 else c[v:i].max()); lo, hi = (min(lo, E2), hi) if s > 0 else (lo, max(hi, E2))
            elif s * (w - E) < 0: kind, far = "wick", w
            elif s * np.log(w / E) < .02 * W: kind, far = "touch", w
            else: continue
            if i - last.get(s, -9) < 3: continue
            f = lambda u: lr.fib(lo, hi, u) if s > 0 else lr.fib(lo, hi, 1 - u); e, S = c[i], s * (c[i] - far) + (pad * a[i] if pct is None else pct * far); tp = [s * (f(u) - e) / S for u in (.31, .5, .69, 1.)]
            if tp[0] * S < .3 * a[i]: continue
            last[s] = i; g = lambda v: v if s > 0 else 100 - v; age = int((D[i] - D[z["start"]]) / np.timedelta64(1, "D"))
            rows.append(dict(name=name, cls=cl, date=t[i], i=i, side=s, kind=kind, e=e, S=S, lo=lo, hi=hi, start=z["start"], age=age, phase=z["phase"], local=z["local"], slope=z["shape"] * s, visits=visits(h[z["start"]:i], l[z["start"]:i], E, s, W), tp1=tp[0], tp2=tp[1], tp3=tp[2], tp4=tp[3], stop_atr=S / a[i], height=W / b_[i] if (b_ := np.log(1 + swing(d, name, k))) is not None else 0,
                             dss=g(X[0][i]), ehl=g(X[1][i]), turned=int(T_[0][i] == s) + int(T_[1][i] == s), year=col["Y"][i] * s, month=col["M"][i] * s, week=col["W-SUN"][i] * s, ma50=np.sign(c[i] - ma50[i]) * s, ma200=np.sign(c[i] - ma200[i]) * s, to60=60 - age % 60, near60=age >= 50 and (age % 60 >= 50 or age % 60 <= 2), arm="real")); P.append(path(i, s, e, S))
            for _ in range(4): j = int(rng.integers(max(30, i - 90), min(n - 2, i + 90))); rows.append(dict(rows[-1] if rows[-1]["arm"] == "random" else rows[-1], arm="random", i=j, date=t[j], e=c[j], S=S * a[j] / a[i])); P.append(path(j, s, c[j], S * a[j] / a[i]))
    return pd.DataFrame(rows), P, d, Z, done


def result(p, tps, w, cost, be=0):
    """R for selling share w[i] at tps[i] (in R). be = after how many targets the stop moves to entry (0 = never)."""
    F, A, C, _, G = p; n = len(F); first = lambda m: int(m.argmax()) if m.any() else n; k = first(A >= 1); got, left, hit = 0., 1., []
    if be:
        b = first(F >= tps[be - 1])
        if b < k: x = np.arange(n) > b; k2 = first((A >= 0) & x); k, out = min(k, k2) if k2 < n else k, (0. if k2 <= k else -1.)
        else: out = -1.
    else: out = -1.
    if k < n and out == -1.: out = -max(1., G[k])                                          # opened beyond the stop: filled at the open, not at the stop
    for t, v in zip(tps, w):
        if first(F >= t) < k: got += v * t; left -= v
    return got + max(left, 0) * (out if k < n else (C[-1] if n else 0.)) - cost


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        from fetch import equity
        a, b = (pickle.load(open(p, "rb")) for p in sys.argv[3:5]); o = {k: pd.concat([x[ASSETS[k][1]] for x in (b, a)]).drop_duplicates("datetime", keep="last").sort_values("datetime").reset_index(drop=True) for k in ("BTC", "ETH")}
        for k, (cl, sym) in ASSETS.items():
            if cl == "crypto": continue
            q = equity.klines(sym, "1d", lookback="max"); q = q.reset_index() if "datetime" not in q else q; q["datetime"] = pd.to_datetime(q.datetime).dt.tz_localize(None).dt.normalize(); q = q.dropna(subset=["close"]); q = q[(q.close > 0) & (q.low > 0)].reset_index(drop=True); flat = (q.high == q.low); e = equity.klines(TWIN[sym], "1d", lookback="max") if TWIN[sym] else None
            if e is not None:
                e["datetime"] = pd.to_datetime(e.datetime).dt.tz_localize(None).dt.normalize(); m = q[["datetime"]].merge(e, on="datetime", how="left"); ok = flat & m.close.notna()
                for x in ("open", "high", "low"): q.loc[ok, x] = (q.close * m[x] / m.close)[ok]
            if e is None: q = q[~flat].reset_index(drop=True)                                 # no ETF twin: leave dead days out
            bad = (q.high == q.low); yr = bad.groupby(q.datetime.dt.year).mean(); st = max([y + 1 for y, v in yr.items() if v > .03] + [0]); q = q[q.datetime.dt.year >= st].reset_index(drop=True); flat = flat.mean(); o[k] = q; print(k, len(q), str(q.datetime.min())[:10], str(q.datetime.max())[:10], "flat bars %.1f%%" % (100 * flat))
        pickle.dump(o, open(sys.argv[2], "wb")); sys.exit()
    o = pickle.load(open(sys.argv[2], "rb")); B = {}
    for k in ASSETS:
        T, P, d, Z, done = book(k, o[k]); cost = FEE[ASSETS[k][0]] * T.e / T.S; T["R"] = [result(p, (a, b, c), (.5, .25, .25), x) for p, a, b, c, x in zip(P, T.tp1, T.tp2, T.tp4, cost)]; T["cost"] = cost; B[k] = (T, P); r = T[T.arm == "real"]; L = [(x["end"] if "end" in x else len(d) - 1) - x["start"] for x in done]; b = swing(d, k)
        print(f"{k:8s} since {str(d.datetime.min())[:7]}  swing {100 * np.median(b):4.1f}%  ranges {len(done):3d} (median {np.median(L):.0f} candles)  trades {len(r):3d}  win {100 * (r.R > 0).mean():2.0f}%  avg {r.R.mean():+.2f}R  total {r.R.sum():+5.0f}R  best {r.R.max():.1f}R  random {T[T.arm == 'random'].R.mean():+.2f}")
    pickle.dump(B, open(sys.argv[3], "wb"))
