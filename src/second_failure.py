"""Forward log of one setup: 15-minute second failures, buys at a range low. Nine coins. Rules frozen 2027-01-02 in research/orderflow/FORWARD_2027-01-02.md.
  py src/second_failure.py      writes docs/ranges/second_failure.json

A trade's coin, time, entry, stop and target are written once and never changed; only its result is followed. Nothing here feeds the tickets or scores.
First failures are logged beside it as the comparison. Everything uses closed candles; the range is the one known at the previous day's close."""
import datetime as dt, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, liquid as lq
from fetch import crypto

LOG, START = "docs/ranges/second_failure.json", "2027-01-02T16:00"             # first signal time that counts
COINS = {**dict.fromkeys(("BNB", "LTC", "ADA", "LINK", "SOL", "DOGE"), "2021-01-02"), **dict.fromkeys(("BTC", "ETH", "XRP"), "2018-06-02")}     # where each coin's range history began in the test
LOOK, GAP, NEAR, PAST, TARGET, HOLD, FEE, PAD, ROWS, MULT, Q = 24, 6, .1, .25, 2., 960, .001, .9995, 24, 2., 15
for k in COINS: lq.ASSETS.setdefault(k, ("crypto", k + "USDT"))


def minutes(sym, a, z):
    """One-minute candles from minute a up to (not including) minute z -> array t o h l c volume bought"""
    L = []
    while a < z:
        r = crypto._get(f"{crypto.BASE}/api/v3/klines", dict(symbol=sym, interval="1m", startTime=a * 60000, endTime=z * 60000 - 1, limit=1000))
        if not r: break
        L += [[x[0] // 60000, x[1], x[2], x[3], x[4], x[5], x[9]] for x in r]; a = r[-1][0] // 60000 + 1
    return np.array(L, float).reshape(-1, 7)


def bars(M):
    """Minutes -> whole 15-minute bars. poc = busiest of 24 price rows, each minute's volume placed at its typical price."""
    a, z = int(-(-M[0, 0] // Q) * Q), int((M[-1, 0] + 1) // Q * Q); N = z - a; f = np.full((N, 6), np.nan); f[:, 4:] = 0; k = (M[:, 0] >= a) & (M[:, 0] < z); f[(M[k, 0] - a).astype(int)] = M[k, 1:]
    c = pd.Series(f[:, 3]).ffill().values; o, h, l = (np.where(np.isnan(f[:, j]), c, f[:, j]) for j in range(3)); R = lambda x: x.reshape(-1, Q); H, L = R(h).max(1), R(l).min(1); n = len(H)
    w = np.maximum(H - L, 1e-12)[:, None] / ROWS; y = np.clip((R((h + l + c) / 3) - L[:, None]) / w, 0, ROWS - 1); y = np.where(np.isfinite(y), y, 0).astype(int)
    v = np.bincount((np.arange(n)[:, None] * ROWS + y).ravel(), R(f[:, 4]).ravel(), n * ROWS).reshape(-1, ROWS)
    return dict(t=a + Q * np.arange(n), o=R(o)[:, 0], h=H, l=L, c=R(c)[:, -1], v=R(f[:, 4]).sum(1), b=R(f[:, 5]).sum(1), poc=L + (v.argmax(1) + .5) * w[:, 0])


def lows(d, coin):
    """{day number: (range low, log height)} usable ON that day: the range as it stood at the close of the day before"""
    Z, _ = lq.ranges(d, coin, MULT); D = d.datetime.values.astype("datetime64[D]").astype(int)
    return {int(D[i]) + 1: (float(z["lo"]), float(np.log(z["hi"] / z["lo"]))) for i, z in enumerate(Z) if z is not None}


def find(B, Z):
    """-> [(kind 1 or 2, entry bar, first-failure bar, first low, how far its low was from the range low in range heights)]"""
    o, h, l, c, poc = (B[k] for k in ("o", "h", "l", "c", "poc")); dl = 2 * B["b"] - B["v"]; n = len(c); z = [Z.get(int(t) // 1440, (np.nan, np.nan)) for t in B["t"]]; lo, W = (np.array(x) for x in zip(*z)); g = np.log(l / lo) / W
    low = pd.Series(l).rolling(LOOK).min().shift(1).values; up = c > o; out = []
    for i in np.flatnonzero((g <= NEAR) & (g >= -PAST) & (l < low) & up & (poc < np.minimum(o, c)) & (dl < 0)):
        out.append((1, i, i, l[i], g[i])); red = False
        for j in range(i + 1, min(n, i + 1 + GAP)):
            if l[j] <= l[i]: break                                                # the floor gave way
            if red and up[j]:
                if (dl[i + 1:j + 1] < 0).any(): out.append((2, j, i, l[i], g[i]))
                break
            red |= not up[j]
    return out


def follow(e, stop, o, h, l, c):
    """Candles after the entry bar -> (result in R before fees or None while open, bars taken, best R before the stop, stop hit or time up). A candle holding both counts as the stop."""
    S = e - stop; o, h, l, c = (np.asarray(x, float)[:HOLD] for x in (o, h, l, c)); first = lambda m: int(m.argmax()) if m.any() else 10 ** 9; x, y = first(l <= stop), first(h >= e + TARGET * S); m = min(x, len(c)); best = float((h[:m].max() - e) / S) if m else 0.; over = x < 10 ** 9 or len(c) >= HOLD
    if min(x, y) < 10 ** 9: return (TARGET if y < x else min(-1., (o[x] - e) / S)), min(x, y) + 1, max(best, 0.), over
    return ((c[-1] - e) / S if len(c) >= HOLD else None), len(c), max(best, 0.), over


def iso(m): return dt.datetime.fromtimestamp(int(m) * 60, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M")
def mins(s): return int(dt.datetime.fromisoformat(s + "+00:00").timestamp() // 60)
num = lambda v: float(f"{v:.8g}")


def daily(coin):
    t, L = int(pd.Timestamp(COINS[coin], tz="UTC").timestamp() * 1e3), []
    while True:
        d = crypto.klines(coin + "USDT", "1d", start_ms=t)
        if not len(d): break
        L.append(d); t = int(d.datetime.iloc[-1].timestamp() * 1e3) + 86400000
        if len(d) < 999: break
    return pd.concat(L, ignore_index=True).drop_duplicates("datetime").reset_index(drop=True)


def main():
    now = int(time.time() // 60); J = json.load(open(LOG, encoding="utf-8")) if os.path.exists(LOG) else dict(start=START, upto={}, trades=[]); old = json.dumps([J["trades"]]); have = {(x["coin"], x["kind"], x["t"]) for x in J["trades"]}; failed = []
    for k in COINS:
        try:
            a = mins(J["upto"].get(k, START)); z = now // Q * Q
            if z > a:                                                                       # 40 bars of run-up: 24 to look back, 6 for the second failure, and some spare
                B = bars(minutes(k + "USDT", a - 40 * Q, z)); px = float(B["c"][-1]); end = int(B["t"][-1]) + Q; d = daily(k)
                if d.datetime.iloc[-1] < pd.Timestamp(iso(end - Q)[:10]) - pd.Timedelta(days=1): raise RuntimeError("yesterday's daily candle is not out yet")      # try again next hour, skip nothing
                Z = lows(d, k)
                for kind, i, f, lo, g in find(B, Z):
                    t = int(B["t"][i]) + Q                                                  # the moment the entry candle closed
                    if t <= a or t <= mins(START) or (k, kind, iso(t)) in have: continue
                    e, s = float(B["c"][i]), float(lo * PAD); J["trades"].append(dict(coin=k, kind=kind, t=iso(t), first=iso(B["t"][f]), entry=num(e), stop=num(s), target=num(e + TARGET * (e - s)), near=round(float(g), 4), seen=iso(now), seen_px=num(px), R=None, net=None, bars=0, best=0., over=False))
                J["upto"][k] = iso(end)
            for x in J["trades"]:
                if x["coin"] != k or x["over"]: continue
                q = crypto.klines(k + "USDT", "15m", start_ms=mins(x["t"]) * 60000)
                if not len(q): continue
                r, n, best, over = follow(x["entry"], x["stop"], q.open, q.high, q.low, q.close)
                if x["R"] is None and r is not None: x.update(R=round(r, 3), net=round(r - FEE * x["entry"] / (x["entry"] - x["stop"]), 3), bars=n)
                x.update(best=round(best, 2), over=over)
        except Exception as ex: failed.append(k); print("  failed", k, type(ex).__name__, ex)
    J["trades"].sort(key=lambda x: (x["t"], x["coin"], x["kind"])); day = iso(now)[:10]
    if json.dumps([J["trades"]]) != old or J.get("checked", "")[:10] != day or failed != J.get("failed", []):     # a quiet hour leaves the file alone, so it makes no commit. upto is then reread next hour
        J.update(checked=iso(now), failed=failed); json.dump(J, open(LOG, "w", encoding="utf-8", newline="\n"), indent=0)
    s = [x for x in J["trades"] if x["kind"] == 2]; print(f"second failures {len(s)}, open {sum(x['R'] is None for x in s)}; first failures {len(J['trades']) - len(s)}; failed {failed}")
    if len(failed) == len(COINS): raise SystemExit("no coin could be read")


if __name__ == "__main__": main()
