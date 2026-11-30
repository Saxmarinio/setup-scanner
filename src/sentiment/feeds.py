"""Raw data feeds for the sentiment page. One function per feed.

Every feed returns a daily DataFrame with a `date` column (naive, normalised to
midnight UTC) plus its value columns, and caches to data/sentiment/<name>.parquet
so a nightly run only fetches what is new. The expensive one is the Binance
futures metrics archive - one zip per day since 2021-12-01 - so that is fetched
incrementally and in parallel; everything else is a single request.

Feeds are deliberately independent. The build calls each one inside its own
try/except and records which succeeded, so one dead endpoint marks one panel
stale instead of taking the whole page down.

Endpoints and their quirks were verified 23 Nov 2026 and again 30 Nov 2026
(see the spec, section 3). The ones that bite:
  - api.binance.com / fapi return 451 from cloud runners; only the
    data.binance.vision archive and data-api.binance.vision work there.
  - the funding archive is MONTHLY and lags to month end, so the current month
    is filled from OKX.
  - CFTC positions are as of Tuesday but published Friday: shifted +3 days so
    a backtest never sees a report before it was public.
"""
import io, os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

ROOT = os.path.join(os.environ.get("SCANNER_DATA", "data"), "sentiment")
UA = {"User-Agent": "setup-scanner-sentiment/1.0 (github.com/Saxmarinio/setup-scanner)"}
VISION = "https://data.binance.vision/data/futures/um"
METRICS_START = pd.Timestamp("2021-12-01")


# ------------------------------------------------------------------ helpers
def _path(name):
    os.makedirs(ROOT, exist_ok=True)
    return os.path.join(ROOT, name + ".parquet")


def load(name):
    p = _path(name)
    return pd.read_parquet(p) if os.path.exists(p) else None


def save(name, df):
    df = (df.dropna(subset=["date"]).drop_duplicates("date", keep="last")
            .sort_values("date").reset_index(drop=True))
    df.to_parquet(_path(name), index=False)
    return df


def _get(url, params=None, tries=4, timeout=40, raw=False):
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 404:
                return None                       # archive day not published yet
            if r.status_code in (418, 429, 500, 502, 503, 504):
                last = "HTTP %d" % r.status_code
                time.sleep(2 ** k + 1)
                continue
            r.raise_for_status()
            return r.content if raw else r.json()
        except requests.RequestException as e:
            last = str(e)
            time.sleep(2 ** k)
    raise RuntimeError("feed failed after %d tries: %s (%s)" % (tries, url, last))


def _day(ts):
    return pd.to_datetime(ts).dt.tz_localize(None).dt.normalize()


def _yesterday():
    return pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)


# ------------------------------------------------------------------ BTC price
def btc_price():
    """BTCUSDT daily OHLC from data-api.binance.vision (ms timestamps), the same
    mirror the scanner already uses, so it works from CI."""
    from fetch import crypto
    old = load("btc_price")
    start = (pd.Timestamp("2017-08-17") if old is None
             else old["date"].max() - pd.Timedelta(days=3))
    frames = [] if old is None else [old]
    ms = int(start.timestamp() * 1000)
    while True:
        k = crypto.klines("BTCUSDT", "1d", start_ms=ms, limit=1000)
        if k is None or k.empty:
            break
        k = k.rename(columns={"datetime": "date"})
        k["date"] = pd.to_datetime(k["date"]).dt.normalize()
        frames.append(k[["date", "open", "high", "low", "close"]])
        nxt = int((k["date"].max() + pd.Timedelta(days=1)).timestamp() * 1000)
        if len(k) < 1000 or nxt <= ms:
            break
        ms = nxt
    return save("btc_price", pd.concat(frames, ignore_index=True))


# ------------------------------------------------------------------ Binance futures metrics
def _metrics_day(day):
    d = day.strftime("%Y-%m-%d")
    url = "%s/daily/metrics/BTCUSDT/BTCUSDT-metrics-%s.zip" % (VISION, d)
    raw = _get(url, raw=True, tries=3)
    if raw is None:
        return None
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]))
    num = ["sum_open_interest", "sum_open_interest_value",
           "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
           "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # 5-minute rows -> one daily mean. The top-trader columns have whole days
    # missing in places; a mean over NaNs leaves that day NaN rather than 0.
    m = df[num].mean()
    return {"date": day,
            "oi": m["sum_open_interest"],
            "oi_usd": m["sum_open_interest_value"],
            "tt_acct_ls": m["count_toptrader_long_short_ratio"],
            "tt_pos_ls": m["sum_toptrader_long_short_ratio"],
            "global_acct_ls": m["count_long_short_ratio"],
            "taker_ls": m["sum_taker_long_short_vol_ratio"]}


def binance_metrics(workers=8):
    """OI, L/S account ratios and taker ratio. Incremental: only days not yet
    stored are fetched, in parallel, since a cold backfill is ~1,800 zips."""
    old = load("binance_metrics")
    have = set() if old is None else set(pd.to_datetime(old["date"]))
    want = [d for d in pd.date_range(METRICS_START, _yesterday()) if d not in have]
    # Always re-pull the last 2 stored days: the archive occasionally republishes.
    if old is not None:
        want += list(pd.to_datetime(old["date"]).sort_values().tail(2))
    rows = []
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(_metrics_day, want):
            if r:
                rows.append(r)
    new = pd.DataFrame(rows)
    df = new if old is None else pd.concat([old, new], ignore_index=True)
    return save("binance_metrics", df)


# ------------------------------------------------------------------ funding
def funding():
    """Binance monthly funding archive, topped up with OKX for the current month.

    Rates are annualised per row from that row's own funding interval (Binance
    moved some contracts between 8h and 4h), then averaged per day. OKX is only
    used AFTER the last Binance date so the two venues are never blended on the
    same day; the `src` column says which one a day came from.
    """
    old = load("funding_binance")
    months = pd.period_range("2019-09", _yesterday().to_period("M"), freq="M")
    have = set() if old is None else set(old["date"].dt.to_period("M"))
    # Refetch the two newest months each run: the archive lands at month end.
    todo = [m for m in months if m not in have] + list(months[-2:])
    rows = [] if old is None else [old]
    for m in dict.fromkeys(todo):
        url = "%s/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-%s.zip" % (VISION, m)
        raw = _get(url, raw=True, tries=3)
        if raw is None:
            continue
        z = zipfile.ZipFile(io.BytesIO(raw))
        f = pd.read_csv(z.open(z.namelist()[0]))
        ms = pd.to_numeric(f["calc_time"], errors="coerce")
        f["date"] = pd.to_datetime(ms, unit="ms").dt.normalize()
        hrs = pd.to_numeric(f.get("funding_interval_hours", 8), errors="coerce").fillna(8)
        f["ann"] = pd.to_numeric(f["last_funding_rate"], errors="coerce") * (24.0 / hrs) * 365.0
        rows.append(f.groupby("date", as_index=False)["ann"].mean())
    b = save("funding_binance", pd.concat(rows, ignore_index=True))
    b["src"] = "binance"

    try:
        okx = []
        after = None
        for _ in range(12):                       # ~100 rows per page, ~3 months kept
            p = {"instId": "BTC-USDT-SWAP", "limit": 100}
            if after:
                p["after"] = after
            js = _get("https://www.okx.com/api/v5/public/funding-rate-history", p)
            data = (js or {}).get("data", [])
            if not data:
                break
            okx += data
            after = data[-1]["fundingTime"]
        o = pd.DataFrame(okx)
        if not o.empty:
            o["date"] = pd.to_datetime(o["fundingTime"].astype("int64"), unit="ms").dt.normalize()
            o["ann"] = o["realizedRate"].astype(float) * 3.0 * 365.0
            o = o.groupby("date", as_index=False)["ann"].mean()
            o = o[o["date"] > b["date"].max()]
            o["src"] = "okx"
            b = pd.concat([b, o], ignore_index=True)
    except Exception as e:                        # OKX is a top-up, not essential
        print("    okx funding top-up skipped:", str(e)[:80])
    return save("funding", b)


# ------------------------------------------------------------------ single-request feeds
def fear_greed():
    js = _get("https://api.alternative.me/fng/?limit=0&format=json")
    df = pd.DataFrame(js["data"])
    df["date"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="s").dt.normalize()
    df["fng"] = df["value"].astype(float)
    return save("fear_greed", df[["date", "fng"]])


def wikipedia():
    end = _yesterday().strftime("%Y%m%d")
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
           "en.wikipedia/all-access/user/Bitcoin/daily/20150701/" + end)
    js = _get(url)
    df = pd.DataFrame(js["items"])
    df["date"] = pd.to_datetime(df["timestamp"].str[:8], format="%Y%m%d")
    df["views"] = df["views"].astype(float)
    return save("wikipedia", df[["date", "views"]])


def stablecoins():
    js = _get("https://stablecoins.llama.fi/stablecoincharts/all")
    df = pd.DataFrame([{"date": pd.to_datetime(int(x["date"]), unit="s").normalize(),
                        "supply": (x.get("totalCirculatingUSD") or {}).get("peggedUSD")}
                       for x in js])
    df["supply"] = pd.to_numeric(df["supply"], errors="coerce")
    return save("stablecoins", df)


def _coinbase(product, start):
    """Coinbase daily candles, 300 per request, walked forward from `start`."""
    out, t = [], start
    end = _yesterday() + pd.Timedelta(days=1)
    while t < end:
        t2 = min(t + pd.Timedelta(days=299), end)
        js = _get("https://api.exchange.coinbase.com/products/%s/candles" % product,
                  {"granularity": 86400, "start": t.isoformat(), "end": t2.isoformat()})
        for c in js or []:
            out.append({"date": pd.to_datetime(int(c[0]), unit="s").normalize(), "close": float(c[4])})
        t = t2 + pd.Timedelta(days=1)
        time.sleep(0.35)                          # public endpoint, be polite
    return pd.DataFrame(out)


def coinbase():
    """BTC-USD and USDT-USD closes. USDT-USD only exists from mid-2021, which is
    where the premium series starts."""
    old = load("coinbase")
    start = (pd.Timestamp("2021-05-01") if old is None
             else old["date"].max() - pd.Timedelta(days=5))
    btc = _coinbase("BTC-USD", start).rename(columns={"close": "cb_btc"})
    usdt = _coinbase("USDT-USD", start).rename(columns={"close": "cb_usdt"})
    new = btc.merge(usdt, on="date", how="outer")
    df = new if old is None else pd.concat([old, new], ignore_index=True)
    return save("coinbase", df)


def _cftc(dataset, code, cols):
    url = "https://publicreporting.cftc.gov/resource/%s.json" % dataset
    js = _get(url, {"cftc_contract_market_code": code, "$limit": 5000,
                    "$order": "report_date_as_yyyy_mm_dd ASC"})
    df = pd.DataFrame(js)
    # Tuesday positions, released Friday. +3 days = the day it became public.
    df["date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"]).dt.normalize() + pd.Timedelta(days=3)
    for c in cols + ["open_interest_all"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def cftc_btc():
    df = _cftc("gpe5-46if", "133741",
               ["lev_money_positions_long", "lev_money_positions_short",
                "asset_mgr_positions_long", "asset_mgr_positions_short"])
    oi = df["open_interest_all"].replace(0, np.nan)
    df["lev_net"] = (df["lev_money_positions_long"] - df["lev_money_positions_short"]) / oi * 100
    df["am_net"] = (df["asset_mgr_positions_long"] - df["asset_mgr_positions_short"]) / oi * 100
    return save("cftc_btc", df[["date", "lev_net", "am_net"]])


def cftc_copper():
    df = _cftc("6dca-aqww", "085692",
               ["noncomm_positions_long_all", "noncomm_positions_short_all"])
    oi = df["open_interest_all"].replace(0, np.nan)
    df["cu_spec_net"] = (df["noncomm_positions_long_all"] - df["noncomm_positions_short_all"]) / oi * 100
    return save("cftc_copper", df[["date", "cu_spec_net"]])


def fred(series_id, col, name):
    """FRED csv, no key needed. Cached under the REGISTRY name, so the build's
    cache fallback finds it by the same name it was fetched under."""
    raw = _get("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": series_id}, raw=True)
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = ["date", col]
    df["date"] = pd.to_datetime(df["date"])
    df[col] = pd.to_numeric(df[col], errors="coerce")   # FRED writes '.' for gaps
    return save(name, df)


def copper_gold():
    """HG=F / GC=F through the scanner's own Yahoo wrapper. Yahoo is the fragile
    one (429 on the crumb), so a failure here only blanks this panel."""
    from fetch import equity
    hg = equity.klines("HG=F", "1d", lookback="max")
    gc = equity.klines("GC=F", "1d", lookback="max")
    if hg is None or gc is None or hg.empty or gc.empty:
        raise RuntimeError("yahoo returned no copper/gold bars")
    a = hg[["datetime", "close"]].rename(columns={"datetime": "date", "close": "hg"})
    b = gc[["datetime", "close"]].rename(columns={"datetime": "date", "close": "gc"})
    for x in (a, b):
        x["date"] = pd.to_datetime(x["date"]).dt.tz_localize(None).dt.normalize()
    return save("copper_gold", a.merge(b, on="date", how="inner"))


def gdelt(term='"bitcoin bubble"'):
    """News share for one phrase. GDELT allows ~1 request per 5 s and drops long
    transfers, so the backfill is chunked by year with pauses and only runs
    once; after that each night appends the last two weeks."""
    old = load("gdelt")
    start = (pd.Timestamp("2017-01-01") if old is None or old.empty
             else old["date"].max() - pd.Timedelta(days=14))
    # Chunk by calendar year even when catching up: a backfill that 429'd
    # part-way leaves a multi-year hole, and one long request is exactly what
    # GDELT drops mid-transfer. A normal night is a single short span.
    spans, a = [], start
    while a <= _yesterday():
        b = min(pd.Timestamp("%d-12-31" % a.year), _yesterday())
        spans.append((a, b))
        a = b + pd.Timedelta(days=1)
    rows = [] if old is None else [old]
    for a, b in spans:
        b = min(b, _yesterday())
        # Single shot: _get's 2-3 s retry backoff is itself faster than GDELT's
        # one-request-per-5-s rule and only extends a throttle. A 429 skips this
        # span; the nightly 14-day append fills the hole on a later run.
        try:
            raw = _get("https://api.gdeltproject.org/api/v2/doc/doc",
                       {"query": term, "mode": "timelinevolraw", "format": "csv",
                        "startdatetime": a.strftime("%Y%m%d000000"),
                        "enddatetime": b.strftime("%Y%m%d235959")},
                       raw=True, tries=1, timeout=90)
        except RuntimeError:
            raw = None
        time.sleep(7)
        if not raw:
            continue
        f = pd.read_csv(io.BytesIO(raw))
        f.columns = [c.strip() for c in f.columns]
        if "Series" not in f.columns:
            continue
        piv = f.pivot_table(index="Date", columns="Series", values="Value", aggfunc="sum")
        tot = [c for c in piv.columns if "Total" in c]
        hit = [c for c in piv.columns if "Total" not in c]
        if not tot or not hit:
            continue
        g = pd.DataFrame({"date": pd.to_datetime(piv.index).normalize(),
                          "hits": piv[hit[0]].to_numpy(float),
                          "total": piv[tot[0]].to_numpy(float)})
        rows.append(g)
    if not rows:
        raise RuntimeError("gdelt returned nothing")
    return save("gdelt", pd.concat(rows, ignore_index=True))


# Registry the build walks. `essential` feeds feed Tier 1 or the price axis;
# the page refuses to publish a run where one of those failed AND has no cache.
FEEDS = [
    ("btc_price",       btc_price,                         True),
    ("binance_metrics", binance_metrics,                   True),
    ("wikipedia",       wikipedia,                         True),
    ("fear_greed",      fear_greed,                        False),
    ("funding",         funding,                           False),
    ("stablecoins",     stablecoins,                       False),
    ("coinbase",        coinbase,                          False),
    ("cftc_btc",        cftc_btc,                          False),
    ("cftc_copper",     cftc_copper,                       False),
    ("copper_gold",     copper_gold,                       False),
    ("vix",             lambda: fred("VIXCLS", "vix", "vix"),            False),
    ("hy",              lambda: fred("BAMLH0A0HYM2", "hy", "hy"),       False),
    ("psavert",         lambda: fred("PSAVERT", "psavert", "psavert"), False),
    ("umcsent",         lambda: fred("UMCSENT", "umcsent", "umcsent"), False),
    ("rsafs",           lambda: fred("RSAFS", "rsafs", "rsafs"),       False),
    ("gdelt",           gdelt,                             False),
]
