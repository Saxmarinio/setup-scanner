"""Raw feeds -> one daily frame of features, each with its causal percentile.

Every transform is named in the spec's evidence table, and the window lengths
are the ones the labels state (7d, 14d, 30d, 252d, 365d). Where the spec's
build script would have pinned down a choice the label leaves open, the choice
is written next to the transform, so it can be checked against
`sentiment_panel_build.py` when that file is available.

The daily grid is BTC's: crypto trades every day, so a weekly CFTC report or a
weekday FRED print is forward-filled onto it. Forward-fill is causal - it only
ever repeats the last value that had been published - and it is capped so a
dead feed shows as a gap rather than a flat line that looks alive.
"""
import numpy as np
import pandas as pd

from .percentiles import rolling_pct

# key, label, tier, unit, default tested-tag, transform note.
# tier 1 = tested positioning, 2 = price echo, 3 = flow & positioning
# context, 4 = cross-asset & macro, 5 = spot-ETF flows, 6 = investor surveys
# & equity positioning. The tag is the spec's verdict at build time; score.py
# replaces it with the current one after each monthly re-run - everything in
# tiers 5 and 6 starts "untested" and gets a real verdict from that run.
CATALOGUE = [
    ("global_ls",  "Binance global account L/S",           1, "ratio", "tested: beyond price",
     "daily mean of 5-min count_long_short_ratio"),
    ("tt_acct_ls", "Binance top-trader account L/S",       1, "ratio", "tested: beyond price",
     "daily mean of 5-min count_toptrader_long_short_ratio"),
    ("wiki",       "Wikipedia 'Bitcoin' attention",        1, "x median", "tested: beyond price",
     "7-day mean of daily views / 365-day median of daily views"),
    ("fng",        "Crypto Fear & Greed",                  2, "index", "price-echo",
     "alternative.me daily value"),
    ("oi30",       "Futures OI 30d change",                2, "%", "price-echo",
     "30-day % change of daily-mean open interest in USD"),
    ("fund7",      "Funding 7d (annualised)",              3, "% p.a.", "no DCL edge",
     "7-day mean of per-row annualised funding (Binance; OKX after the archive ends)"),
    ("tt_pos_ls",  "Top-trader position L/S",              3, "ratio", "no DCL edge",
     "daily mean of 5-min sum_toptrader_long_short_ratio"),
    ("taker7",     "Taker buy/sell 7d",                    3, "ratio", "no DCL edge",
     "7-day mean of daily-mean sum_taker_long_short_vol_ratio"),
    ("cbprem7",    "Coinbase premium 7d",                  3, "%", "no DCL edge",
     "7-day mean of CB BTC-USD / (Binance BTCUSDT x CB USDT-USD) - 1"),
    ("stable30",   "Stablecoin supply 30d growth",         3, "%", "no DCL edge",
     "30-day % change of DefiLlama total pegged-USD supply"),
    ("cme_lev",    "CME BTC leveraged funds net",          3, "% OI", "no DCL edge",
     "(long - short) / open interest, report date +3d"),
    ("cme_am",     "CME BTC asset managers net",           3, "% OI", "no DCL edge",
     "(long - short) / open interest, report date +3d"),
    ("cu_spec",    "Copper non-commercial net",            4, "% OI", "no DCL edge",
     "(long - short) / open interest, report date +3d"),
    ("cugo_z",     "Copper/gold ratio z",                  4, "z", "no DCL edge",
     "z-score of HG/GC over 252 trading days"),
    ("vix",        "VIX",                                  4, "index", "no DCL edge",
     "FRED VIXCLS"),
    ("hy",         "High-yield spread",                    4, "%", "untested",
     "FRED BAMLH0A0HYM2 (ICE licence: ~3 years only)"),
    ("gdelt14",    "GDELT 'bitcoin bubble' news share",    4, "share", "no DCL edge",
     "14-day sum of matching articles / 14-day sum of all monitored articles"),
    ("etf5",       "Spot BTC ETF net flow, 5d",            5, "$m", "untested",
     "5-day sum of the published daily net flow across every US spot BTC ETF (farside.co.uk)"),
    ("etfeth5",    "Spot ETH ETF net flow, 5d",            5, "$m", "untested",
     "5-day sum of the published daily net flow across every US spot ETH ETF"),
    ("aaii_spread", "AAII bulls minus bears",              6, "pts", "untested",
     "weekly AAII survey, bull% - bear%; dates shifted +1 day to publication"),
    ("aaii_bbr",   "AAII bull/bear ratio",                 6, "ratio", "untested",
     "weekly AAII bull% / bear% - the free stand-in for the paid Investors Intelligence ratio"),
    ("naaim",      "NAAIM manager exposure",               6, "index", "untested",
     "weekly mean US equity exposure of NAAIM members, 0-200; the free feed froze Aug 2026"),
    ("sp_am",      "CFTC S&P 500 asset managers net",      6, "% OI", "untested",
     "(long - short) / open interest, S&P 500 Consolidated, report date +3d"),
    ("sp_lev",     "CFTC S&P 500 leveraged funds net",     6, "% OI", "untested",
     "(long - short) / open interest, S&P 500 Consolidated, report date +3d"),
    ("nfci",       "Chicago Fed financial conditions",     6, "index", "untested",
     "FRED NFCI, weekly; above zero = conditions tighter than the historical average"),
]
KEYS = [c[0] for c in CATALOGUE]
META = {c[0]: {"label": c[1], "tier": c[2], "unit": c[3], "tag": c[4], "how": c[5]}
        for c in CATALOGUE}


def _on(grid, df, cols, ffill_limit):
    """Put a feed onto the daily grid, forward-filling at most `ffill_limit` days."""
    if df is None or df.empty:
        return pd.DataFrame(index=grid, columns=cols, dtype=float)
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d = d.drop_duplicates("date", keep="last").set_index("date")[cols]
    return d.reindex(grid.union(d.index)).sort_index().ffill(limit=ffill_limit).reindex(grid)


def build(raw):
    """raw: {feed name: DataFrame or None}. Returns the daily feature frame."""
    px = raw["btc_price"].copy()
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px = px.drop_duplicates("date", keep="last").set_index("date").sort_index()
    grid = px.index
    F = pd.DataFrame(index=grid)
    F["close"], F["low"], F["high"] = px["close"], px["low"], px["high"]
    F["ret30"] = F["close"] / F["close"].shift(30) - 1.0

    m = _on(grid, raw.get("binance_metrics"),
            ["oi_usd", "tt_acct_ls", "tt_pos_ls", "global_acct_ls", "taker_ls"], 2)
    F["global_ls"] = m["global_acct_ls"]
    F["tt_acct_ls"] = m["tt_acct_ls"]
    F["tt_pos_ls"] = m["tt_pos_ls"]
    F["taker7"] = m["taker_ls"].rolling(7, min_periods=5).mean()
    # USD open interest, not coin count. The spec reports a -34% 30d move at a
    # time BTC fell ~18%, and a 0.82 correlation with price momentum - both
    # point at the USD-valued series, which carries the price move inside it.
    F["oi30"] = (m["oi_usd"] / m["oi_usd"].shift(30) - 1.0) * 100.0

    w = _on(grid, raw.get("wikipedia"), ["views"], 2)["views"]
    F["wiki"] = w.rolling(7, min_periods=5).mean() / w.rolling(365, min_periods=180).median()

    F["fng"] = _on(grid, raw.get("fear_greed"), ["fng"], 2)["fng"]

    fu = raw.get("funding")
    if fu is not None and not fu.empty:
        f = _on(grid, fu, ["ann"], 2)["ann"]
        F["fund7"] = f.rolling(7, min_periods=5).mean() * 100.0
        src = fu.drop_duplicates("date", keep="last").set_index("date")["src"]
        F["fund_src"] = src.reindex(grid)
    else:
        F["fund7"] = np.nan

    st = _on(grid, raw.get("stablecoins"), ["supply"], 3)["supply"]
    F["stable30"] = (st / st.shift(30) - 1.0) * 100.0

    cb = _on(grid, raw.get("coinbase"), ["cb_btc", "cb_usdt"], 2)
    prem = cb["cb_btc"] / (F["close"] * cb["cb_usdt"]) - 1.0
    F["cbprem7"] = prem.rolling(7, min_periods=5).mean() * 100.0

    # Weekly reports: carry each one for up to 10 days, so a missed week reads
    # as a gap rather than an old number dressed up as current.
    cme = _on(grid, raw.get("cftc_btc"), ["lev_net", "am_net"], 10)
    F["cme_lev"], F["cme_am"] = cme["lev_net"], cme["am_net"]
    F["cu_spec"] = _on(grid, raw.get("cftc_copper"), ["cu_spec_net"], 10)["cu_spec_net"]

    cg = raw.get("copper_gold")
    if cg is not None and not cg.empty:
        g = cg.copy()
        g["date"] = pd.to_datetime(g["date"]).dt.normalize()
        g = g.drop_duplicates("date", keep="last").set_index("date").sort_index()
        # The z-score is taken on TRADING days, before the series is spread
        # onto the 7-day grid - otherwise weekends would count as 252 "days".
        r = g["hg"] / g["gc"]
        z = (r - r.rolling(252, min_periods=150).mean()) / r.rolling(252, min_periods=150).std()
        F["cugo_z"] = _on(grid, z.rename("z").reset_index(), ["z"], 4)["z"]
    else:
        F["cugo_z"] = np.nan

    F["vix"] = _on(grid, raw.get("vix"), ["vix"], 4)["vix"]
    F["hy"] = _on(grid, raw.get("hy"), ["hy"], 4)["hy"]

    gd = raw.get("gdelt")
    if gd is not None and not gd.empty:
        g = _on(grid, gd, ["hits", "total"], 2)
        F["gdelt14"] = (g["hits"].rolling(14, min_periods=10).sum()
                        / g["total"].rolling(14, min_periods=10).sum().replace(0, np.nan))
    else:
        F["gdelt14"] = np.nan

    # Spot-ETF flows. A day with no row is a day with no flow, not a missing
    # observation, so gaps INSIDE the published span are filled with zero
    # rather than carried forward - a forward-fill would repeat one big
    # redemption across a weekend and treble it inside the 5-day sum. Outside
    # the span the series stays NaN, so it ends where the data ends instead of
    # reading zero for a day the issuers have not reported yet.
    for key, feed in (("etf5", "etf_btc"), ("etfeth5", "etf_eth")):
        e = raw.get(feed)
        if e is None or e.empty:
            F[key] = np.nan
            continue
        d = e.copy()
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        d = d.drop_duplicates("date", keep="last").set_index("date")["flow"].sort_index()
        v = d.reindex(grid)
        inside = (grid >= d.index.min()) & (grid <= d.index.max())
        F[key] = v.where(~inside | v.notna(), 0.0).rolling(5, min_periods=5).sum()

    # Weekly surveys, carried for up to 10 days like the CFTC reports: a
    # missed week shows as a gap rather than a stale number drawn as current.
    # That is also what stops the frozen NAAIM feed flatlining to the present.
    a = _on(grid, raw.get("aaii"), ["bull", "neutral", "bear"], 10)
    F["aaii_spread"] = a["bull"] - a["bear"]
    F["aaii_bbr"] = a["bull"] / a["bear"].replace(0, np.nan)
    F["naaim"] = _on(grid, raw.get("naaim"), ["exposure"], 10)["exposure"]

    sp = _on(grid, raw.get("cftc_sp500"), ["sp_am_net", "sp_lev_net"], 10)
    F["sp_am"], F["sp_lev"] = sp["sp_am_net"], sp["sp_lev_net"]
    F["nfci"] = _on(grid, raw.get("nfci"), ["nfci"], 14)["nfci"]

    for k in KEYS + ["ret30"]:
        F[k + "_pct"] = rolling_pct(F[k])
    return F


def monthly(raw):
    """Personal saving rate, Michigan sentiment and retail sales YoY: the
    'say vs do' panel. Monthly prints are far too coarse for a 57-68 day cycle,
    so these are kept on their own native grid as context and never scored."""
    out = {}
    for k, col in (("psavert", "psavert"), ("umcsent", "umcsent"), ("rsafs", "rsafs")):
        d = raw.get(k)
        if d is None or d.empty:
            continue
        s = d.set_index(pd.to_datetime(d["date"]))[col].dropna()
        if k == "rsafs":
            s = (s / s.shift(12) - 1.0) * 100.0
            s = s.dropna()
        out[k] = s[s.index >= "2015-01-01"]
    return out
