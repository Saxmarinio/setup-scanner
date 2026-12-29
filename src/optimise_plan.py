#!/usr/bin/env python3
"""Reports on the user's range trade (backtest_plan.py harvest first):  manage | stoch | who | tune"""
import itertools, sys
import numpy as np, pandas as pd
from backtest_plan import Bench
part, B = sys.argv[1], Bench(sys.argv[2]); T = B.T; IN = T.place != "edge"; tch, osc = T.how == "touch", T.how == "osc"
F = {
    "4H DSS under 20": T.dss4 <= 20, "4H Ehlers under 20": T.ehl4 <= 20, "4H both under 20": (T.dss4 <= 20) & (T.ehl4 <= 20), "4H both under 10 (your two trades)": (T.dss4 <= 10) & (T.ehl4 <= 10),
    "4H neither under 20": (T.dss4 > 20) & (T.ehl4 > 20), "4H RSI under 35": T.rsi4 <= 35, "daily DSS under 25": T.dssD <= 25, "daily Ehlers under 25": T.ehlD <= 25, "daily both under 25": (T.dssD <= 25) & (T.ehlD <= 25),
    "daily DSS or Ehlers turned your way": (T.tdssD > 0) | (T.tehlD > 0), "daily both turned your way": (T.tdssD > 0) & (T.tehlD > 0), "daily turned against you": (T.tdssD < 0) | (T.tehlD < 0),
    "4H both under 20 + daily turned": (T.dss4 <= 20) & (T.ehl4 <= 20) & ((T.tdssD > 0) | (T.tehlD > 0)),
    "4H both under 20 + order block": (T.dss4 <= 20) & (T.ehl4 <= 20) & (T.tags.str.contains("ob") | (T.place == "ob")), "month+week+day candles agree": T["M+W+D"], "M+W+D + 4H both under 20": T["M+W+D"] & (T.dss4 <= 20) & (T.ehl4 <= 20)}
if part == "manage":
    m = IN & tch; print("INSIDE LEVELS, limit at the level: how to manage it")
    for n, kw in (("your plan: 50/25/25, stop to entry at TP1", {}), ("stop never moved", dict(be=0)), ("stop to entry at TP2", dict(be=2)), ("your plan + add at range edge", dict(add=True)), ("add, stop never moved", dict(add=True, be=0)), ("add, stop to entry at TP2", dict(add=True, be=2)), ("all off at TP1", dict(w=(1, 0, 0), be=0)), ("all at range edge", dict(w=(0, 0, 1.), be=0)),
                  ("0.5x stop", dict(stop=.5)), ("0.75x stop", dict(stop=.75)), ("0.5x stop, never moved", dict(stop=.5, be=0)), ("0.75x stop, never moved", dict(stop=.75, be=0))): B.say("  " + n, B.run(m, **kw))
    e = (T.place == "edge") & tch; print("RANGE HIGH / LOW")
    for n, kw in (("stop 1%", dict(pct=1)), ("stop 2%", dict(pct=2)), ("stop 4%", dict(pct=4)), ("stop 6%", dict(pct=6)), ("stop half the range", dict(edge_r=.5)), ("stop = 1R to the far side", dict(edge_r=1.))): B.say("  " + n, B.run(e, **kw))
if part == "stoch":
    for w, m in (("LIMIT AT THE LEVEL", tch), ("WAIT FOR A 4H STOCHASTIC TO TURN", osc)):
        D = B.run(IN & m, be=0); print(w, "(stop never moved)"); B.say("  all", D)
        for n, k in F.items(): B.say("  " + n, D[k[D.index]])
if part == "who":
    D = B.run(IN & tch, be=0); print("WHO AND WHEN (limit, stop never moved)"); big = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT"]
    for w, k in (("BTC", D.sym == "BTCUSDT"), ("10 majors", D.sym.isin(big)), ("the rest", ~D.sym.isin(big)), ("longs", D.side > 0), ("shorts", D.side < 0), ("new swing (your two trades)", D.phase == "new swing"), ("established box", D.phase == "established"), *((p, D.place == p) for p in ("0.31", "0.5", "ob", "ma", "fork")), *((f"{c} extra confluences", D.conf == c) for c in (0, 1, 2)), *((str(y), D.date.dt.year == y) for y in range(2022, 2027))): B.say("  " + w, D[k])
    for w, k in (("BTC, 4H both under 20", D.sym == "BTCUSDT"), ("majors, 4H both under 20", D.sym.isin(big))): B.say("  " + w, D[k & F["4H both under 20"][D.index]])
if part == "tune":
    M = {f"stop {s} be {b}{' +add' if a else ''}": dict(stop=s, be=b, add=a) for s, b, a in itertools.product((.5, .75, 1.), (0, 1, 2), (False, True))}
    P = {"all": IN, "fibs": T.place.isin(["0.31", "0.5"]), "ob": T.place == "ob", "fork": T.place == "fork", "new swing": IN & (T.phase == "new swing"), "box": IN & (T.phase == "established")}; F["any"] = T.T1 > 0; out, R = [], {}
    real = T.arm == "real"
    for (h, hm), m in itertools.product((("limit", tch), ("osc", osc)), M):
        X = B.run(real & IN & hm, **M[m]); R[h, m] = X
        for p, f in itertools.product(P, F):
            Y = X[(P[p] & F[f])[X.index]]; e, l = Y[~Y.late].R, Y[Y.late].R
            if len(e) > 300 and len(l) > 200: out.append((h, m, p, f, len(e), len(l), e.mean(), l.mean(), e.mean() / e.std() * len(e) ** .5))
    o = pd.DataFrame(out, columns="entry manage place filter n_e n_l early late t".split()); print(len(o), "designs; profitable to 2024 %d%%, 2025-26 %d%%; rank link %.2f" % (100 * (o.early > 0).mean(), 100 * (o.late > 0).mean(), o.early.rank().corr(o.late.rank())))
    top = o.nlargest(len(o) // 10, "t"); print("top tenth on early: early %+.3f late %+.3f; everything late %+.3f; %d%% of the top tenth profitable late" % (*top[["early", "late"]].mean(), o.late.mean(), 100 * (top.late > 0).mean())); print(o.nlargest(12, "t").round(3).to_string(index=False))
    for c in ("entry", "manage", "place", "filter"): print(o.groupby(c)[["early", "late"]].mean().round(3).assign(both=lambda z: z.min(axis=1)).sort_values("both", ascending=False).to_string())
