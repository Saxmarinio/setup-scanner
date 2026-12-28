"""Order blocks and fair value gaps - open ones only, as of the last bar.

Two order-block readings, because they key off different events:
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
from detectors.compression import fractal_pivots


def _alive(c, side, lo, hi, born):
    x = c[born + 1:]
    return not ((x < lo).any() if side == 1 else (x > hi).any())


def order_blocks(df, piv=5):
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
    return [dict(side=s, lo=float(a), hi=float(b), i=i, rule=r)
            for s, a, b, i, born, r in out if _alive(c, s, a, b, born)]


def fvgs(df, min_pct=0.3):
    h, l, c = (df[k].values.astype(float) for k in ("high", "low", "close"))
    out = []
    for t in range(2, len(c)):
        if l[t] > h[t - 2] * (1 + min_pct / 100): z = (1, h[t - 2], l[t])
        elif h[t] < l[t - 2] * (1 - min_pct / 100): z = (-1, h[t], l[t - 2])
        else: continue
        if _alive(c, *z, t):
            out.append(dict(side=z[0], lo=float(z[1]), hi=float(z[2]), i=t - 1))
    return out
