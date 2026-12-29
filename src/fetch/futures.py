"""Clean continuous futures from Yahoo.

Yahoo's `XX=F` follows the NEAREST contract, traded or not. Through a delivery
period that is a contract nobody trades, so bars come back flat with no volume
(177 of platinum's 260 bars to Dec 2026), and cocoa / cotton come back empty.
The listed contracts are fine, so:

  - from the day the now-active contract out-trades XX=F: its own bars, as is
  - before that: XX=F, except dead bars, which take their SHAPE from the busiest
    listed contract, scaled to the XX=F settlement so the level is not disturbed

Prices are NOT back-adjusted (TradingView's 1! charts are not either by default),
so a genuine step remains where one contract hands over to the next. Those bars
are flagged `roll` so nobody reads them as a fair value gap.
"""
import pandas as pd

MONTHS = "FGHJKMNQUVXZ"
SPEC = {"ZW": ("HKNUZ", "CBT"), "ZC": ("HKNUZ", "CBT"), "ZS": ("FHKNQUX", "CBT"), "ZL": ("FHKNQUVZ", "CBT"),
        "KC": ("HKNUZ", "NYB"), "SB": ("HKNV", "NYB"), "CC": ("HKNUZ", "NYB"), "CT": ("HKNZ", "NYB"), "OJ": ("FHKNUX", "NYB"),
        "CL": (MONTHS, "NYM"), "BZ": (MONTHS, "NYM"), "NG": (MONTHS, "NYM"), "PL": ("FJNV", "NYM"),
        "GC": ("GJMQZ", "CMX"), "SI": ("HKNUZ", "CMX"), "HG": ("HKNUZ", "CMX"),
        "LE": ("GJMQVZ", "CME"), "HE": ("GJKMNQVZ", "CME")}
COLS = ["open", "high", "low", "close", "volume"]


def contracts(root, today, count=4):
    """The next few listed months, nearest first."""
    ms, ex = SPEC[root]
    out, y, m = [], today.year, today.month
    while len(out) < count:
        if MONTHS[m - 1] in ms: out.append(f"{root}{MONTHS[m - 1]}{y % 100}.{ex}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def load(symbols, today):
    """{'KC=F': {contract: bars}} in one batched download."""
    import yfinance as yf
    want = {s: contracts(s[:-2], today) for s in symbols if s[:-2] in SPEC}
    if not want: return {}
    raw = yf.download(sorted({t for v in want.values() for t in v}), period="3y", progress=False,
                      auto_adjust=False, group_by="ticker", threads=4)
    have = set(raw.columns.get_level_values(0))
    out = {}
    for s, ts in want.items():
        out[s] = {}
        for t in ts:
            if t not in have: continue
            q = raw[t].rename(columns=str.lower)[COLS].dropna()
            if len(q) > 60: out[s][t] = q
    return out


def busiest(listed, days):
    """One frame, bar by bar from whichever listed contract trades most that day
    (3-day median volume), skipping flat bars where another contract has a range."""
    best, score = None, None
    for t in sorted(listed):
        q = listed[t].reindex(days)
        v = q.volume.rolling(3, min_periods=1).median().where(q.high > q.low, -1).fillna(-2)
        if best is None: best, score = q.copy(), v; continue
        up = v > score
        best[up], score = q[up], v.where(up, score)
    return best


def stitch(front, listed):
    """front: XX=F bars (may be empty), listed: {contract: bars}."""
    f = front.set_index("datetime")[COLS].astype(float) if len(front) else pd.DataFrame(columns=COLS, dtype=float)
    if not listed: return front.assign(roll=False) if len(front) else front
    listed = {t: q.astype(float) for t, q in listed.items()}
    end = max([q.index[-1] for q in listed.values()] + ([f.index[-1]] if len(f) else []))
    live = [t for t in listed if (end - listed[t].index[-1]).days <= 5]
    if not live: return front.assign(roll=False) if len(front) else front
    name = max(live, key=lambda t: listed[t].volume.tail(5).mean())
    a = listed[name]
    if len(f) < 60:                                    # XX=F is empty (cocoa, cotton)
        out = a.assign(roll=False)
    else:
        b = busiest(listed, f.index)
        va, vf, vb = (x.volume.rolling(3, min_periods=1).median() for x in (a, f, b))
        both = a.index.intersection(f.index)
        ahead = both[(vf[both] > va[both] * 1.02).values & (f.close[both] != a.close[both]).values]
        cut = ahead[-1] if len(ahead) else f.index[0] - pd.Timedelta(days=1)
        old = f[f.index <= cut].copy()
        dead = (f.high <= f.low) | (vf.fillna(0) < .1 * vb.fillna(0)) | (f.volume <= 0)
        fix = old.index[(dead & (b.high > b.low))[old.index].values]
        k = old.close[fix] / b.close[fix]
        for c in ("open", "high", "low"): old.loc[fix, c] = b[c][fix] * k
        old.loc[fix, "volume"] = b.volume[fix]
        new = a[a.index > cut]
        flat = new.index[(new.high <= new.low).values].intersection(b.index[(b.high > b.low).values])
        new = new.copy()
        for c in ("open", "high", "low"): new.loc[flat, c] = b[c][flat] * new.close[flat] / b.close[flat]
        out = pd.concat([old, new])
        # a handover is a gap that no single listed contract made
        rng = (out.high - out.low).rolling(60, min_periods=10).median()
        gap = (out.open - out.close.shift()).abs() > .5 * rng
        own = out.close.pct_change() - pd.concat([q.close.pct_change() for q in listed.values()], axis=1).median(axis=1).reindex(out.index)
        out["roll"] = (gap & (own.abs() * out.close > .5 * rng)).fillna(False)
    out = out[(out[COLS[:4]] > 0).all(axis=1)]
    out.attrs["contract"] = name
    return out.rename_axis("datetime").reset_index()


def weekly(d, old_w=None):
    """Weekly bars from the clean dailies, older history from XX=F weeklies."""
    g = d.set_index("datetime").resample("W-SUN", label="left", closed="right")
    w = g.agg(dict(open="first", high="max", low="min", close="last", volume="sum")).dropna().reset_index()
    w["datetime"] += pd.Timedelta(days=1)
    if old_w is not None and len(old_w): w = pd.concat([old_w[old_w.datetime < w.datetime.iloc[0]], w], ignore_index=True)
    return w
