#!/usr/bin/env python3
"""Stage 2: which signals, known at the entry, separate good level tags from bad ones - on every coin and era?
Signals are own versions of the standard qlib-158 / GTJA-191 / WorldQuant time-series formulas, on 4H and daily candles, plus BTC's own trend,
clock, and the user's range measures. For shorts the chart is mirrored (1/price), so "up" always means "in the trade's favour".
  entry_signals.py harvest lab.pkl bars.pkl btc.pkl out.pkl   |   screen a b c"""
import os, pickle, sys, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import target_odds as to
from detectors import oscillators as osc
warnings.filterwarnings("ignore"); WIN = (5, 10, 20, 30, 60)


def feats(o, h, l, c, v):
    S = pd.Series; F = {}; o, h, l, c, v = (S(np.asarray(x, float)) for x in (o, h, l, c, v)); r = c.pct_change(); rg = (h - l).replace(0, np.nan); up, dn = r.clip(lower=0), -r.clip(upper=0); dv = v.diff(); lv = np.log(v + 1); n = len(c); av = v.rolling(20).mean(); typ = (h + l + c) / 3
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1); atr = tr.rolling(14).mean(); body = np.maximum(o, c), np.minimum(o, c)
    F.update(body=(c - o) / atr, body_share=(c - o) / rg, candle_size=rg / atr, upper_wick=(h - body[0]) / rg, lower_wick=(body[1] - l) / rg, close_in_candle=(2 * c - h - l) / rg)
    for w in WIN:
        R = lambda x: x.rolling(w); hh, ll = R(h).max(), R(l).min(); t = np.arange(n, dtype=float); mt = (w - 1) / 2; vt = (w * w - 1) / 12; mc = R(c).mean(); wsum = R(c * t).mean() - mc * (S(t) - mt); b = (wsum - 0) / vt; sd = R(c).std(); sdp = R(c).std(ddof=0)
        F[f"past_return_{w}"] = c / c.shift(w) - 1; F[f"dist_from_average_{w}"] = (c / mc - 1); F[f"volatility_{w}"] = sd / c; F[f"slope_{w}"] = b / c; F[f"trend_straightness_{w}"] = (b * np.sqrt(vt) / sdp) ** 2; F[f"off_trendline_{w}"] = (c - mc - b * mt) / c
        F[f"dist_high_{w}"] = hh / c - 1; F[f"dist_low_{w}"] = ll / c - 1; F[f"rank_in_window_{w}"] = R(c).rank(pct=True); F[f"stoch_{w}"] = (c - ll) / (hh - ll); F[f"q80_{w}"] = R(c).quantile(.8) / c; F[f"q20_{w}"] = R(c).quantile(.2) / c
        a = np.lib.stride_tricks.sliding_window_view(h.values, w).argmax(1) / w; z = np.lib.stride_tricks.sliding_window_view(l.values, w).argmin(1) / w; pad = np.full(w - 1, np.nan); F[f"when_high_{w}"] = S(np.r_[pad, a]); F[f"when_low_{w}"] = S(np.r_[pad, z]); F[f"high_after_low_{w}"] = F[f"when_high_{w}"] - F[f"when_low_{w}"]
        F[f"price_vol_corr_{w}"] = R(c).corr(lv); F[f"ret_vol_corr_{w}"] = R(r).corr(lv.diff()); F[f"up_days_{w}"] = R((r > 0) * 1.).mean(); F[f"rsi_{w}"] = R(up).sum() / (R(up).sum() + R(dn).sum())
        F[f"volume_vs_avg_{w}"] = R(v).mean() / v; F[f"volume_swing_{w}"] = R(v).std() / v; F[f"vol_weighted_noise_{w}"] = R(r.abs() * v).std() / R(r.abs() * v).mean(); F[f"volume_rsi_{w}"] = R(dv.clip(lower=0)).sum() / R(dv.abs()).sum()
        F[f"money_flow_{w}"] = R((2 * c - h - l) / rg * v).sum() / R(v).sum(); F[f"up_volume_share_{w}"] = R(v * (r > 0)).sum() / R(v).sum(); F[f"dist_vwap_{w}"] = c / (R(typ * v).sum() / R(v).sum()) - 1
    F["volume_spike"] = v / av; F["range_expansion"] = tr / atr; F["squeeze_5v30"] = tr.rolling(5).mean() / tr.rolling(30).mean(); F["cci_12"] = (typ - typ.rolling(12).mean()) / (.015 * (typ - typ.rolling(12).mean()).abs().rolling(12).mean()); F["skew_20"] = r.rolling(20).skew(); F["ulcer_12"] = ((c / c.rolling(12).max() - 1) ** 2).rolling(12).mean() ** .5
    pdm, ndm = (h.diff().clip(lower=0) * (h.diff() > -l.diff())), ((-l.diff()).clip(lower=0) * (-l.diff() > h.diff())); p, q = pdm.rolling(14).sum(), ndm.rolling(14).sum(); F["di_spread_14"] = (p - q) / tr.rolling(14).sum(); F["adx_14"] = ((p - q).abs() / (p + q)).rolling(6).mean(); F["accel_10v20"] = (c - c.shift(10)) / c - (c.shift(10) - c.shift(20)) / c; e = lambda s, k: s.ewm(span=k, adjust=False).mean(); m = e(c, 12) - e(c, 26); F["macd_hist"] = (m - e(m, 9)) / atr; F["illiquidity_20"] = (r.abs() / v).rolling(20).std() / (r.abs() / v).rolling(20).mean()
    k = [np.asarray(f(pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=v))), float) for f in (osc.dss, osc.ehlers_stoch)]; F["bressert"], F["ehlers"] = k; F["bressert_change"], F["ehlers_change"] = (np.r_[np.nan, np.diff(x)] for x in k)
    return pd.DataFrame(F).replace([np.inf, -np.inf], np.nan).astype("f4")

def both(x):
    a = [x[k].values for k in ("open", "high", "low", "close", "volume")]; return {1: feats(*a), -1: feats(1 / a[0], 1 / a[2], 1 / a[1], 1 / a[3], a[4])}

def one(job):
    sym, T, q, B = job; q = q.reset_index(drop=True); d = to.frame(q); f4, fd = both(q), both(d); day = q.datetime.dt.floor("D").values; di = np.searchsorted(d.datetime.values, day) - 1; eod = np.r_[di[1:] != di[:-1], False]; di = di + eod; out = []
    for s in (1, -1):
        x = T[T.side == s]
        if not len(x): continue
        c = x.c.values.astype(int); a = f4[s].iloc[c].add_prefix("4H_").reset_index(drop=True); b = fd[s].iloc[di[c]].add_prefix("D_").reset_index(drop=True); t = q.datetime.values[c]; g = B.iloc[np.maximum(np.searchsorted(B.datetime.values, t, side="right") - 1, 0)][[k for k in B if k != "datetime"]].reset_index(drop=True) * s
        out.append(pd.concat([x.reset_index(drop=True), a, b, g.astype("f4")], axis=1))
    return pd.concat(out)

if __name__ == "__main__":
    if sys.argv[1] == "harvest":
        how = os.environ.get("HOW", "close"); T = pd.read_pickle(sys.argv[2]); T = T[(T.arm == os.environ.get("ARM", "real")) & (T.how == how)]; w = T[T.stop == "wide"]; ix = ["sym", "place", "side", "t"]   # HOW=limit: every tag, signals from the bar BEFORE the tag
        w = w.merge(T[T.stop == "tight"].drop_duplicates(ix)[ix + ["R"]].rename(columns=dict(R="Rt")), on=ix, how="left")
        o = pickle.load(open(sys.argv[3], "rb")); b = pickle.load(open(sys.argv[4], "rb"))["BTCUSDT"]; c = b.close; B = pd.DataFrame(dict(datetime=b.datetime, btc_1d=c.pct_change(6), btc_5d=c.pct_change(30), btc_20d=c.pct_change(120), btc_60d=c.pct_change(360), btc_vs_50d=c / c.rolling(300).mean() - 1, btc_vs_200d=c / c.rolling(1200).mean() - 1)).fillna(0)
        with ProcessPoolExecutor(int(os.environ.get("PROCS", 3))) as ex: R = pd.concat(ex.map(one, [(s, g, o[s], B) for s, g in w.groupby("sym")], chunksize=2), ignore_index=True)
        dt = R.date.dt; R["hour"] = dt.hour; R["weekday"] = dt.weekday; R["day_of_month"] = dt.day; R["range_age"] = R.age; R["days_to_30line"] = 30 - R.age % 30; R["days_to_60line"] = 60 - R.age % 60; R["range_visits"] = R.visits; R["range_slope"] = R.slope; R["with_swing"] = R.swing * 1; R["new_range"] = (R.phase == "early") * 1; R["range_height_atr"] = (R.hi - R.lo) / R["at"]; R["is_long"] = (R.side > 0) * 1; R.to_pickle(sys.argv[5]); print(len(R), "entries", R.shape[1], "columns"); sys.exit()
    A, B, C = (pd.read_pickle(p) for p in sys.argv[2:5]); A, B, C = (x[x.place != "edge"].reset_index(drop=True) for x in (A, B, C)); cut = pd.Timestamp("2025-01-01"); X0 = list(A.columns).index("4H_body"); F = [k for k in A.columns[X0:]]; S = dict(disc=A[A.date < cut], late=A[A.date >= cut], other=B[B.date >= cut], old=C); rng = np.random.default_rng(0)
    def parts(T, y="R"):
        X = T[F].rank(pct=True).fillna(.5).values - .5; r = T[y].clip(-1.2, 4).values; r = r - r.mean(); m = T.date.dt.to_period("M").astype("category").cat.codes.values; P = np.zeros((m.max() + 1, len(F))); np.add.at(P, m, X * r[:, None]); return P, (X ** 2).sum(0)
    G = {k: parts(v) for k, v in S.items()}; Z = {k: P.sum(0) / np.sqrt((P ** 2).sum(0)) for k, (P, q) in G.items()}; E = {k: P.sum(0) / q for k, (P, q) in G.items()}                      # effect = R gained from bottom to top of the signal
    ok = lambda Z, a: (np.abs(Z["disc"]) > a) & (np.sign(Z["late"]) == np.sign(Z["disc"])) & (np.sign(Z["other"]) == np.sign(Z["disc"])) & (np.sign(Z["old"]) == np.sign(Z["disc"]))
    def null():
        z = {}; s = {k: rng.choice([-1., 1.], len(P)) for k, (P, q) in G.items()}; per = sorted(set(S["late"].date.dt.to_period("M"))); 
        s["other"] = s["late"] if len(s["late"]) == len(s["other"]) else s["other"]
        for k, (P, q) in G.items(): z[k] = (P * s[k][:, None]).sum(0) / np.sqrt((P ** 2).sum(0))
        return z
    NL = [null() for _ in range(400)]; print(len(F), "signals;", {k: len(v) for k, v in S.items()})
    for a in (1.5, 2, 2.5, 3): n0 = [ok(z, a).sum() for z in NL]; print(f"  |t|>{a} in discovery and same direction in all 3 unseen sets: {ok(Z, a).sum()} signals; by luck {np.mean(n0):.1f} on average, 95th percentile {np.percentile(n0, 95):.0f}")
    comb = sum(np.sign(Z["disc"]) * Z[k] for k in ("late", "other", "old")) / 3 ** .5; order = np.argsort(-np.where(ok(Z, 1.5), np.minimum(np.abs(Z["disc"]), 9) + comb, -9)); print("\nbest survivors: R from lowest to highest reading, in each set (t in brackets), and with the tight stop")
    Gt = {k: parts(v.dropna(subset=["Rt"]), "Rt") if v.Rt.notna().sum() > 99 else (np.full((1, len(F)), np.nan), 1) for k, v in S.items()}
    for i in order[:32]:
        if ok(Z, 1.5)[i]: print(f"  {F[i]:30s}", "  ".join(f"{k} {E[k][i]:+.3f}({Z[k][i]:+.1f})" for k in S), " | tight", " ".join(f"{(Gt[k][0].sum(0) / Gt[k][1])[i]:+.2f}" for k in S))
