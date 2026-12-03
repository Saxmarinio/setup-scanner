"""Long daily close history for cycle composites.

Composites need decades, not the ~1000 bars the scanner fetches. They also need
only the CLOSE - every curve is a percentage path from the year's first bar -
which is what makes the early Bitcoin problem solvable: reference-rate sources
carry no OHLC, but we do not need any.

Bitcoin cannot start in 2009. No exchange existed: the first trades were
hand-arranged (the 10,000-BTC pizza was May 2010), so there is no market price
to plot. Coin Metrics' reference rate begins 2010-07-18 at $0.086, which is
effectively the birth of a tradeable price, and gives complete calendar years
from 2011. blockchain.info appears to reach 2009-01-03 but pads with zeros
until 2010-08-18, so it is strictly worse despite the earlier first date.
"""
import io, os, time
import pandas as pd
import requests

CACHE = os.path.join("data", "longhist")
CM_API = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"

# key -> (display name, source, source id)
SYMBOLS = {
    "BTC":    ("Bitcoin",        "coinmetrics", "btc"),
    "ETH":    ("Ethereum",       "coinmetrics", "eth"),
    "SPX":    ("S&P 500",        "yahoo",       "^GSPC"),
    "NDX":    ("Nasdaq 100",     "yahoo",       "^NDX"),
    "DJI":    ("Dow Jones",      "yahoo",       "^DJI"),
    "RUT":    ("Russell 2000",   "yahoo",       "^RUT"),
    "FTSE":   ("FTSE 100",       "yahoo",       "^FTSE"),
    "GOLD":   ("Gold",           "yahoo",       "GC=F"),
    "SILVER": ("Silver",         "yahoo",       "SI=F"),
    "OIL":    ("Crude Oil (WTI)", "yahoo",      "CL=F"),
    "COPPER": ("Copper",         "yahoo",       "HG=F"),
    # DX-Y.NYB is ICE's dollar index itself, back to 1971. DX=F (the front
    # future) is not on Yahoo at all, and a rolled future would put contract
    # rolls into a seasonal composite, which is the last thing it needs.
    "DXY":    ("US Dollar Index", "yahoo",      "DX-Y.NYB"),
    "VIX":    ("VIX",            "yahoo",       "^VIX"),
    # Yields come from FRED, not Yahoo: there is no 2-year index on Yahoo
    # (^FVX/^TNX/^TYX are 5/10/30), and DGS2/DGS10 are the constant-maturity
    # series everything else quotes anyway. They are LEVELS IN PERCENT, so a
    # percentage path through them is a change in a rate, not a return - see
    # the note the composites page shows when one is selected.
    "US2Y":   ("US 2-year yield", "fred",       "DGS2"),
    "US10Y":  ("US 10-year yield", "fred",      "DGS10"),
    # ETH priced in BTC. Derived from the two reference rates above rather than
    # fetched, so it is exact and starts with ETH itself (Aug 2015).
    "ETHBTC": ("ETH / BTC",      "ratio",       ("ETH", "BTC")),
}

# Indices with no free history - TradingView's CRYPTOCAP:TOTAL3, OTHERS, TOTAL2.
# CoinGecko's free tier stops at 365 days and its global chart is paid-only;
# CoinMetrics' free market caps cover 135 assets but miss SOL, TON, SUI, HYPE
# and native TRX/AVAX, so a sum of them understates TOTAL3 badly from 2021.
# Rather than publish a wrong reconstruction, these load from a CSV exported
# from TradingView (chart -> Export chart data), dropped in data_import/ as
# <KEY>.csv with a time/date column and a close column. Present = included.
IMPORTS = {
    "TOTAL3": "Crypto total cap ex BTC & ETH",
    "OTHERS": "Crypto cap ex top 10",
    "TOTAL2": "Crypto total cap ex BTC",
}
IMPORT_DIR = "data_import"
for _k, _n in IMPORTS.items():
    if os.path.exists(os.path.join(IMPORT_DIR, _k + ".csv")):
        SYMBOLS[_k] = (_n + " (TradingView export)", "import", _k)


def _import(key):
    """A TradingView 'Export chart data' CSV: `time` is unix seconds or a date."""
    df = pd.read_csv(os.path.join(IMPORT_DIR, key + ".csv"))
    cols = {c.lower(): c for c in df.columns}
    tcol = cols.get("time") or cols.get("date") or df.columns[0]
    ccol = cols.get("close")
    if ccol is None:
        raise ValueError("%s.csv has no close column" % key)
    t = df[tcol]
    dt = (pd.to_datetime(t, unit="s") if pd.api.types.is_numeric_dtype(t)
          else pd.to_datetime(t, utc=True).dt.tz_localize(None))
    out = pd.DataFrame({"datetime": dt.dt.normalize(),
                        "close": pd.to_numeric(df[ccol], errors="coerce")})
    return (out.dropna().drop_duplicates("datetime", keep="last")
               .sort_values("datetime").reset_index(drop=True))


def _coinmetrics(asset, start="2010-01-01"):
    """Daily reference rate. Paginates; the community tier needs no key."""
    out, url, params = [], CM_API, {
        "assets": asset, "metrics": "PriceUSD", "frequency": "1d",
        "start_time": start, "page_size": 10000,
    }
    while True:
        r = requests.get(url, params=params, timeout=45)
        r.raise_for_status()
        d = r.json()
        out.extend(d.get("data", []))
        nxt = d.get("next_page_url")
        if not nxt:
            break
        url, params = nxt, None
        time.sleep(0.2)
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out)
    df["datetime"] = pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize()
    df["close"] = pd.to_numeric(df["PriceUSD"], errors="coerce")
    df = df.dropna(subset=["close"])
    return df[["datetime", "close"]].reset_index(drop=True)


def _fredseries(sid):
    """A FRED daily series as a close history. Holidays are written '.' and are
    dropped by fed._fred, so the result is trading days only, like Yahoo's."""
    from fetch import fed
    d = fed.fred_series(sid)
    if d is None or d.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"datetime": pd.to_datetime(d["date"]).dt.normalize(),
                        "close": pd.to_numeric(d["v"], errors="coerce")})
    return out.dropna().drop_duplicates("datetime", keep="last").reset_index(drop=True)


def _yahoo(ticker):
    from fetch import equity
    df = equity.klines(ticker, "1d", lookback="max")
    if df is None or df.empty:
        return pd.DataFrame()
    df = df[["datetime", "close"]].dropna().copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    return df.reset_index(drop=True)


def load(key, refresh_days=1):
    """Daily close history for one key. Cached; refetched when stale."""
    if key not in SYMBOLS:
        raise KeyError("unknown symbol %r" % key)
    name, src, sid = SYMBOLS[key]
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "%s.csv.gz" % key)
    if os.path.exists(p):
        age_days = (time.time() - os.path.getmtime(p)) / 86400.0
        if age_days < refresh_days:
            return pd.read_csv(p, parse_dates=["datetime"])
    if src == "ratio":
        num, den = load(sid[0], refresh_days), load(sid[1], refresh_days)
        if num is None or den is None:
            return None
        m = num.merge(den, on="datetime", suffixes=("_n", "_d"))
        m = m[m["close_d"] > 0]
        return pd.DataFrame({"datetime": m["datetime"],
                             "close": m["close_n"] / m["close_d"]}).reset_index(drop=True)
    if src == "import":
        return _import(sid)                       # never cached: the CSV is the source
    df = (_coinmetrics(sid) if src == "coinmetrics"
          else _fredseries(sid) if src == "fred"
          else _yahoo(sid))
    if df is None or df.empty:
        # Never discard a good cache because today's fetch failed.
        return pd.read_csv(p, parse_dates=["datetime"]) if os.path.exists(p) else None
    df.to_csv(p, index=False, compression="gzip")
    return df
