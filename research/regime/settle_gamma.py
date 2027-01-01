"""The gamma sign test exactly as written in GAMMA_FORWARD_2027-01-01.md. Refuses to look early.   py research/regime/settle_gamma.py"""
import json, sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd

def stat(up, y): return y[up].mean() - y[~up].mean()
def decide(spot, flip, dummy, y, draws=2000, seed=0):
    """-> (flip statistic, p, dummy-line statistic, verdict). y = log(next 24h volatility / 7-day implied)"""
    up, dm = spot > flip, spot > dummy; x, z = stat(up, y), stat(dm, y); n = len(y); rng = np.random.default_rng(seed); s = np.array([stat(np.roll(up, int(k)), y) for k in rng.integers(5, n - 5, draws)]); p = float((abs(s) >= abs(x)).mean())
    return x, p, z, ("usual" if x < 0 else "mirror") if p < .05 and abs(x) > abs(z) else "not behaving like a flip level"
def ready(up): return (len(up) in range(120, 240) and min(up.sum(), (~up).sum()) >= 25 and (up[1:] != up[:-1]).sum() >= 10) or len(up) >= 240

if __name__ == "__main__":
    import live_ticket as lt
    from fetch import crypto
    R = [json.loads(l) for l in open("docs/ranges/gamma_log.jsonl")]; print(len(R), "daily rows")
    for c in ("BTC", "ETH"):
        g = [(pd.Timestamp(r["read"]).tz_localize(None), r["c"][c]) for r in R if r["c"][c]["flip"]]; up = np.array([x["spot"] > x["flip"] for _, x in g]); print(c, "above", up.sum(), "below", (~up).sum(), "crossings", (up[1:] != up[:-1]).sum())
        if not ready(up): print("  too early: the rule is one look, at 120 rows with 25 each side and 10 crossings, else at 240"); continue
        d = lt.history(c + "USDT", "2026-11-01").set_index("datetime").close.resample("1D").last(); h, t = [], int(g[0][0].timestamp() * 1e3)
        while True:
            q = crypto.klines(c + "USDT", "1h", start_ms=t); h.append(q); t = int(q.datetime.iloc[-1].timestamp() * 1e3) + 3600000
            if len(q) < 999: break
        h = np.log(pd.concat(h).set_index("datetime").close).diff(); rows = []
        for w, x in g:
            v = h[(h.index >= w.ceil("h")) & (h.index < w.ceil("h") + pd.Timedelta(days=1))]
            if len(v) == 24: rows.append((x["spot"], x["flip"], d[:w.floor("D") - pd.Timedelta(days=1)].tail(20).mean(), np.log(np.sqrt((v ** 2).sum() * 365) * 100 / x["iv"]["7"])))
        print("  flip %.3f  p %.3f  dummy line %.3f  -> %s" % decide(*np.array(rows).T))
