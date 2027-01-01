"""Fetch 4H BTC / ETH candles and DVOL into data/regime.pkl (not committed)."""
import pickle, sys; sys.path.insert(0, "src")
import live_ticket as lt, liquid as lq, vol_regime as vr
from concurrent.futures import ThreadPoolExecutor as T
with T(4) as ex: q = list(ex.map(lt.history, lt.COINS)); v = list(ex.map(vr.dvol, ("BTC", "ETH")))
o = {k: dict(q=a, d=lq.daily(a), iv=b) for k, a, b in zip(("BTC", "ETH"), q, v)}
pickle.dump(o, open("data/regime.pkl", "wb"))
for k, x in o.items(): print(k, len(x["q"]), x["d"].datetime.iloc[0], x["d"].datetime.iloc[-1], "DVOL", len(x["iv"]), x["iv"].index[0], x["iv"].index[-1], "missing days", len(__import__("pandas").date_range(x["iv"].index[0], x["iv"].index[-1])) - len(x["iv"]))
# Replication set: markets with their own free implied volatility index
import pandas as pd, subprocess
from fetch import equity
def px(s):
    q = equity.klines(s, "1d", lookback="max"); q = q.reset_index() if "datetime" not in q else q; q["datetime"] = pd.to_datetime(q.datetime).dt.tz_localize(None).dt.normalize(); return q.dropna(subset=["close"])[lambda z: (z.close > 0) & (z.low > 0)].reset_index(drop=True)
R = {}
for k, s, v in (("S&P 500", "SPY", "^VIX"), ("NASDAQ", "QQQ", "^VXN"), ("GOLD", "GLD", "^GVZ"), ("OIL", "USO", "^OVX")):       # the ETF, so every candle has a real high and low
    q, w = px(s), px(v); R[k] = dict(q=q, d=q, iv=w.set_index("datetime").close); print(k, s, len(q), str(q.datetime.iloc[0])[:10], "flat candles", int((q.high == q.low).sum()), "|", v, len(w), str(w.datetime.iloc[0])[:10], str(w.datetime.iloc[-1])[:10])
pickle.dump(R, open("data/regime_rep.pkl", "wb"))
