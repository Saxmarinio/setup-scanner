"""Full-series RSI, DSS Bressert and Ehlers stochastic, plus 'is it turning'."""
import numpy as np
import pandas as pd
from detectors import l1
from detectors.compression import fractal_pivots


def _stoch(hi, lo, c, n):
    hh, ll = pd.Series(hi).rolling(n).max(), pd.Series(lo).rolling(n).min()
    return ((pd.Series(c) - ll) / (hh - ll).replace(0, np.nan)).ffill()


def dss(df, n=13, e=8):
    s = _stoch(df["high"].values, df["low"].values, df["close"].values, n).ewm(span=e, adjust=False).mean()
    return (100 * _stoch(s, s, s, n).ewm(span=e, adjust=False).mean()).values


def ehlers_stoch(df, hp=48, lp=10, n=20):
    """Ehlers' stochastic: roofing filter (high-pass 48, super smoother 10),
    stochastic of that over 20 bars, super smoothed again."""
    f = l1.ss(l1.hp(df["close"].values, hp), lp)
    return np.clip(100 * l1.ss(_stoch(f, f, f, n).fillna(0.5).values, lp), 0, 100)


def rsi(df, n=14):
    return np.asarray(l1.rsi(df["close"].values, n), float)


def turning(x, lo=25, hi=75, within=5):
    """+1 rolling up out of the low zone, -1 rolling down out of the high zone."""
    x = np.asarray(x, float)
    if len(x) < within + 2 or not np.isfinite(x[-within:]).all():
        return 0
    if x[-1] > x[-2] and x[-within:].min() <= lo: return 1
    if x[-1] < x[-2] and x[-within:].max() >= hi: return -1
    return 0


def rsi_divergence(df, r, left=5, right=3, max_gap=60, fresh=12):
    """+1 bullish / -1 bearish regular divergence between the last two confirmed
    swings, if the later one is at most `fresh` bars old."""
    for kind, k, s in (("low", "low", 1), ("high", "high", -1)):
        p = df[k].values.astype(float)
        idx = fractal_pivots(p, left, right, kind)
        if len(idx) < 2: continue
        a, b = idx[-2:]
        if len(p) - 1 - b <= fresh and b - a <= max_gap and s * (p[b] - p[a]) < 0 < s * (r[b] - r[a]):
            return s
    return 0
