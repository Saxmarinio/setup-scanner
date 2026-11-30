"""Daily-cycle-low list and the lower-low / higher-low regime tag.

The regime matters because the evidence splits on it: fear only shows up at
LOWER-low cycle lows (the bearish ones). At a higher low in an uptrend,
sentiment sits near neutral, so a rule of "wait for extreme fear" misses every
bull-market low. The page therefore says which regime the current cycle is in
before it shows a single fear reading.

The DCL list is a plain text file, one ISO date per line, '#' for comments, so
it can be edited by hand as new lows confirm - and later replaced by the
scanner's own live detection.
"""
import os
import pandas as pd

DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "config", "btc_dcl.txt")


def load_dcls(path=DEFAULT):
    out = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.split("#", 1)[0].strip()
            if ln:
                out.append(pd.Timestamp(ln.split()[0]).normalize())
    return sorted(set(out))


def dcl_table(F, dcls):
    """Each DCL with its low and whether it undercut the previous one.

    The low is the bar's own low on the DCL date. A list compiled from charts
    can be a day off, so if that date is missing from the grid the nearest bar
    within a day is used instead - never more, or it would quietly pick a
    different low.
    """
    rows, prev = [], None
    for d in dcls:
        if d in F.index:
            lo = float(F.at[d, "low"])
        else:
            near = F.loc[d - pd.Timedelta(days=1): d + pd.Timedelta(days=1), "low"]
            if near.empty:
                continue
            lo = float(near.min())
        rows.append({"date": d, "low": lo,
                     "lower_low": None if prev is None else bool(lo < prev)})
        prev = lo
    return pd.DataFrame(rows)


def current(F, dcls, band=(57, 68)):
    """Where the live cycle stands.

    `band` is the expected DCL length. BTC's default is CF Trading's published
    optimised window (57-68 days); the band is an expectation, not a schedule -
    CF's own lows land inside it about a third of the time.
    """
    T = dcl_table(F, dcls)
    if T.empty:
        return None
    last = T.iloc[-1]
    since = F.loc[last["date"]:]
    low_since = float(since["low"].iloc[1:].min()) if len(since) > 1 else float(last["low"])
    days = int((F.index[-1] - last["date"]).days)
    undercut = low_since < last["low"]
    return {
        "last_dcl": str(last["date"].date()),
        "last_dcl_low": round(float(last["low"]), 2),
        "low_since": round(low_since, 2),
        "close": round(float(F["close"].iloc[-1]), 2),
        "days_since": days,
        "band": list(band),
        "in_band": band[0] <= days <= band[1],
        "past_band": days > band[1],
        # Undercutting the last DCL's low means that low FAILED. The cycle that
        # follows is a lower-low cycle - the regime where fear readings mean
        # something.
        "regime": "lower-low" if undercut else "higher-low",
    }
