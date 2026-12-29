#!/usr/bin/env python3
"""What makes a range-edge setup LOOK like a breakout, measured on the entry day only.   break_look.py bars.pkl tickets.pkl
All readings are from the edge's point of view: positive push = price driving at the edge we want to fade."""
import pickle, sys
import numpy as np, pandas as pd, liquid as lq, liquid_ticket as lt, edge_ticket as et
KEY = [("BTC", "2018-07-25"), ("BTC", "2021-12-27"), ("BTC", "2022-02-08"), ("BTC", "2022-10-13"), ("BTC", "2024-09-07"), ("BTC", "2025-03-10"), ("ETH", "2022-03-31"), ("ETH", "2022-07-08"), ("ETH", "2022-08-11"), ("ETH", "2023-02-05"), ("ETH", "2023-02-15"), ("ETH", "2026-08-30")]
SKIP = {1, 3, 9, 11}

def read(x, d, a):
    r = x["r"]; i, s = r["i"], r["side"]; o, h, l, c = (d[k].values for k in ("open", "high", "low", "close")); E = r["lo"] if s > 0 else r["hi"]; W = np.log(r["hi"] / r["lo"]); L = np.log; ext = l if s > 0 else h
    near = s * L(ext[i - 9:i + 1] / E) / W < .10; pk = max(i - 10 + int(np.argmin(s * ext[i - 10:i + 1])), i - 10); seg = c[i - 10:i + 1]
    return dict(inside=s * L(c[i] / E) / W, closepos=((c[i] - l[i]) if s < 0 else (h[i] - c[i])) / max(h[i] - l[i], 1e-9), body=-s * (c[i] - o[i]) / a[i], run5=-s * (c[i] - c[i - 5]) / a[i], run10=-s * (c[i] - c[i - 10]) / a[i], run_w=-s * L(c[i] / c[i - 10]) / W, near10=int(near.sum()), wait=i - pk, straight=-s * (seg[-1] - seg[0]) / np.abs(np.diff(seg)).sum(), poke=max(-s * L(ext[i] / E) / W, 0), giveback=s * (c[i] - ext[i - 9:i + 1].min() if s > 0 else c[i] - ext[i - 9:i + 1].max()) / a[i])

def load(b, t):
    o = pickle.load(open(b, "rb")); D, w, cuts = pickle.load(open(t, "rb")); G = {}
    for k in ("BTC", "ETH"): d = lq.daily(o[k]); pc = d.close.shift(1); G[k] = (d, pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1).rolling(14).mean().values)
    R = []
    for x in D:
        r = x["r"]; d, a = G[r["name"]]; q = read(x, d, a); one = np.array(x["one"]); R.append(dict(q, name=r["name"], date=r["date"], i=r["i"], side=r["side"], kind=r["kind"], age=r["age"], visits=r["visits"], grade=x["grade"], p1=x["p"][0], R=float(one @ et.SPLIT[x["grade"]]), R1=one[0], Rrun=one[3], tp1=x["hit"][0], far=x["hit"][2], stop_atr=r["stop_atr"], closed=r["date"] < pd.Timestamp("2026-10-01")))
    T = pd.DataFrame(R); T["no"] = [KEY.index((n, str(t)[:10])) + 1 if (n, str(t)[:10]) in KEY else 0 for n, t in zip(T.name, T.date)]; return T, G, o, D

if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    T, G, o, D = load(*sys.argv[1:3]); K = T[T.no > 0].sort_values("no").copy(); K["you"] = np.where(K.no.isin(SKIP), "skip", "take"); print(K[["no", "you", "side", "kind", "inside", "closepos", "body", "run5", "run10", "run_w", "near10", "wait", "straight", "poke", "giveback", "visits", "age", "grade", "R"]].round(2).to_string(index=False)); T.to_pickle(sys.argv[2] + ".look")
    print(K.groupby("you").R.agg(["size", "sum", "mean"]).round(2))
