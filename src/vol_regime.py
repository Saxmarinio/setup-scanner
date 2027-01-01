"""Volatility regime from Deribit's DVOL index (free, no key, daily closes since March 2021).

  rank   where today's DVOL sits in its own last 365 days, 0-100
  vrp    DVOL minus the volatility price actually delivered over the last 30 days (both annualised, in points)
         above zero = options price in more movement than there has been; below zero = price is outrunning them
A day's label needs that day's close, so it can first be used the day after. Window choices were fixed before any result was seen (research/regime/PREREG_2027-01-01.md).
There is no term slope: Deribit publishes the index at one horizon only (30 days)."""
import json, time, urllib.request
import numpy as np, pandas as pd
API, RANK, RV, MIN = "https://www.deribit.com/api/v2/public/", 365, 30, 180

def get(path, tries=4):
    for n in range(tries):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(API + path, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))["result"]
        except Exception:
            if n == tries - 1: raise
            time.sleep(2 * (n + 1))

def dvol(c):
    """Daily closes of finished UTC days, indexed by day."""
    end, rows = int(time.time() * 1e3), []
    while end:
        r = get(f"get_volatility_index_data?currency={c}&start_timestamp=1577836800000&end_timestamp={end}&resolution=1D"); rows += r["data"]; end = r.get("continuation")
    s = pd.Series({pd.Timestamp(x[0], unit="ms"): x[4] for x in rows}, dtype=float).sort_index()
    return s[s.index < pd.Timestamp(time.time(), unit="s").floor("D")]

def realised(close, n=RV): return np.log(close).diff().rolling(n).std() * np.sqrt(365) * 100
def rank(s, n=RANK, m=MIN): return s.rolling(n, min_periods=m).apply(lambda x: 100 * ((x[:-1] < x[-1]).mean() + .5 * (x[:-1] == x[-1]).mean()), raw=True)

def measures(iv, close, n=RANK, rv=RV):
    """One row per day: iv, rv, vrp, rank."""
    d = pd.DataFrame(dict(iv=iv, close=close)).dropna(subset=["iv"]); full = realised(close, rv); d["rv"] = full.reindex(d.index); d["vrp"] = d.iv - d.rv; d["rank"] = rank(d.iv, n)
    return d
