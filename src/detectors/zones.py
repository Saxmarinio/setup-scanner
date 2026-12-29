"""Order blocks and fair value gaps - open ones only, as of the last bar.

Three order-block readings, because they key off different events:
  swing      the last opposite-close candle at a CONFIRMED swing low / high, i.e.
             where a full bounce started. The other two missed these (Brent's
             82.60 low of 15 Dec 2026) when no pivot had been closed through yet.
  structure  last opposite-close candle before a close beyond the last 5/5
             price pivot (the MRM Stage 3 rule). Full candle.
  volume     the candle at a 5/5 VOLUME pivot, half its range, side set by
             whether the last 5-bar extreme was a low or a high. After the idea
             in LuxAlgo's "Order Block Detector" (CC BY-NC-SA 4.0).
Both die on a CLOSE through the far edge.

Weight these lightly. Re-tested 2026-12-28 on 498 crypto pairs with matched
controls (same side, same distance from price, same stop): structure blocks held
53.1% against 52.5%, volume blocks 52.0% against 52.0%. They say where to act.
"""
import numpy as np
from detectors.compression import atr, fractal_pivots


def _alive(c, side, lo, hi, born):
    x = c[born + 1:]
    return not ((x < lo).any() if side == 1 else (x > hi).any())


def all_blocks(df, piv=5, swings=(), max_atr=1.5):
    """Every block there ever was: (side, lo, hi, candle, born, rule)."""
    o, h, l, c, v = (df[k].values.astype(float) for k in ("open", "high", "low", "close", "volume"))
    n, out = len(c), []
    ph = {i + piv: h[i] for i in fractal_pivots(h, piv, piv, "high")}
    pl = {i + piv: l[i] for i in fractal_pivots(l, piv, piv, "low")}
    last_h = last_l = np.nan
    dn = up = -1
    for t in range(n):
        last_h, last_l = ph.get(t, last_h), pl.get(t, last_l)
        if c[t] > last_h and dn >= 0:
            out.append((1, l[dn], h[dn], dn, t, "structure")); last_h = np.nan
        if c[t] < last_l and up >= 0:
            out.append((-1, l[up], h[up], up, t, "structure")); last_l = np.nan
        if c[t] < o[t]: dn = t
        if c[t] > o[t]: up = t
    side, vp = 0, {i + piv for i in fractal_pivots(v, piv, piv, "high")}
    for t in range(piv, n):
        k = t - piv
        if h[k] > h[k + 1:t + 1].max(): side = -1
        elif l[k] < l[k + 1:t + 1].min(): side = 1
        if t in vp and side:
            mid = (h[k] + l[k]) / 2
            out.append((side, l[k] if side == 1 else mid, mid if side == 1 else h[k], k, t, "volume"))
    for q in swings:                                   # last down candle into a low, up candle into a high
        s = 1 if q["t"] == "L" else -1
        k = next((j for j in range(q["i"], max(q["i"] - 4, -1), -1) if s * (c[j] - o[j]) < 0), q["i"])
        lo, hi = (min(l[k], q["p"]), h[k]) if s > 0 else (l[k], max(h[k], q["p"]))
        out.append((s, lo, hi, k, q["known"], "swing"))
    # a crash candle is not a 40%-tall block: keep the `max_atr` nearest its extreme
    A = atr(h, l, c, 14)
    out = [(s, a, min(b, a + max_atr * A[i]), i, t, r) if s > 0 else (s, max(a, b - max_atr * A[i]), b, i, t, r) for s, a, b, i, t, r in out]
    return out


def order_blocks(df, piv=5, swings=(), max_atr=1.5):
    """The ones still open as of the last bar."""
    c, out = df.close.values.astype(float), all_blocks(df, piv, swings, max_atr)
    rank, best = {"swing": 0, "structure": 1, "volume": 2}, {}
    for s, a, b, i, born, r in sorted(out, key=lambda z: rank[z[5]]):
        if _alive(c, s, a, b, born): best.setdefault((s, i), dict(side=s, lo=float(a), hi=float(b), i=i, rule=r))
    return list(best.values())


def fvgs(df, min_pct=0.3):
    h, l, c = (df[k].values.astype(float) for k in ("high", "low", "close"))
    out = []
    roll = df["roll"].values if "roll" in df else np.zeros(len(c), bool)
    for t in range(2, len(c)):
        if roll[t - 1] or roll[t]: continue            # contract handover, not a gap in trading
        if l[t] > h[t - 2] * (1 + min_pct / 100): z = (1, h[t - 2], l[t])
        elif h[t] < l[t - 2] * (1 - min_pct / 100): z = (-1, h[t], l[t - 2])
        else: continue
        if _alive(c, *z, t):
            out.append(dict(side=z[0], lo=float(z[1]), hi=float(z[2]), i=t - 1))
    return out
