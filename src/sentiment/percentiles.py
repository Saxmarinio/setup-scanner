"""Causal rolling percentile - the one normalisation every series goes through.

For day t the reading is where x[t] sits among the trailing 365 days INCLUDING
t, so 50 means a typical day for this series over the past year and nothing
from the future can leak in. A series needs 180 real observations in the window
before it reports at all.

Full-sample normalisation (rank against the whole history) is never used. It
looks the same on a chart and quietly hands every past reading knowledge of
what came after it.
"""
import numpy as np
import pandas as pd

WINDOW = 365
MIN_OBS = 180


def rolling_pct(s, window=WINDOW, min_obs=MIN_OBS):
    """0-100 percentile of each value within its trailing window.

    pandas' rolling rank is causal (each window ends at t) and averages ties,
    which matters for weekly CFTC data forward-filled onto a daily grid: seven
    identical values must share one rank, not climb through seven.
    """
    s = pd.Series(s, dtype=float)
    r = s.rolling(window, min_periods=min_obs).rank(pct=True) * 100.0
    return r.where(s.notna())
