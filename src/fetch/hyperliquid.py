"""HYPE candles from its own exchange (perp, public data): Binance only listed it in Sep 2026. Yahoo daily is the fallback.

Weekly bars are built from daily ones because Hyperliquid's weeks start on a Thursday."""
import time
import pandas as pd, requests

COLS = ["datetime", "open", "high", "low", "close", "volume"]


def klines(coin, tf, limit=1000):
    step = {"1d": 86400, "4h": 14400}[tf] * 1000; now = int(time.time() * 1000)
    for k in range(3):
        try:
            r = requests.post("https://api.hyperliquid.xyz/info", timeout=20, json=dict(type="candleSnapshot", req=dict(coin=coin, interval=tf, startTime=now - limit * step, endTime=now)))
            r.raise_for_status(); break
        except requests.RequestException:
            if k == 2: raise
            time.sleep(2 ** k)
    d = pd.DataFrame([x for x in r.json() if x["T"] < now])          # closed candles only
    d["datetime"] = pd.to_datetime(d.t, unit="ms")
    return d.rename(columns=dict(o="open", h="high", l="low", c="close", v="volume")).astype(dict.fromkeys(COLS[1:], float))[COLS]


def weekly(d):
    """Monday-to-Sunday bars, finished weeks only."""
    k = d.datetime.dt.to_period("W-SUN")
    w = d.groupby(k).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
    w = w[[p.end_time.date() <= d.datetime.iloc[-1].date() for p in w.index]]
    w.insert(0, "datetime", w.index.start_time); return w.reset_index(drop=True)


def bars(coin, yahoo):
    """-> daily, weekly, 4H (None when only Yahoo answers)."""
    try: d, h = klines(coin, "1d"), klines(coin, "4h", 300)
    except Exception as e:
        print("  hyperliquid failed, using Yahoo:", type(e).__name__, e)
        from fetch import equity
        d, h = equity.klines(yahoo, "1d"), None; d = d[d.datetime < pd.Timestamp.now("UTC").tz_localize(None).normalize()].reset_index(drop=True)
    return d, weekly(d), h
