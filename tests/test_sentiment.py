"""Acceptance tests for the sentiment page (spec section 4, task 7).

Run with pytest, or standalone:  python tests/test_sentiment.py

  test_percentile_is_causal      appending future data must never change a past
                                 percentile - the property the whole page rests on.
  test_snapshot_matches_spec     the spec's section-5 readings (22-23 Nov 2026)
                                 reproduce to +-0.5 percentile points. Needs the
                                 feed cache (run src/build_sentiment.py once).
  test_evidence_matches_spec     section 1, pct-at-DCL to +-0.5 points on the
                                 spec's data cut. Needs the 29-date hindsight DCL
                                 list in config/btc_dcl.txt; skipped until then.
"""
import os, sys
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
os.chdir(REPO)

from sentiment import feeds, features, regime, baseline_evidence
from sentiment.percentiles import rolling_pct

TOL = 0.5


class Skip(Exception):
    pass


def _skip(msg):
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:
        raise Skip(msg)


def test_percentile_is_causal():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.normal(size=900).cumsum())
    a = rolling_pct(s.iloc[:600])
    b = rolling_pct(s)                    # same history plus 300 future days
    pd.testing.assert_series_equal(a, b.iloc[:600])
    assert a.iloc[:179].isna().all() and a.iloc[179:].notna().all()   # min 180 obs


# Section 5 of the spec. The Binance-archive rows are read on 21 Nov: the spec
# pulled on the 23rd, when the archive's newest complete day was the 21st (its
# 2.63 and 3.01 are exactly the 21 Nov daily means). Everything else is 22 Nov.
SNAPSHOT = [
    ("fng", "2026-11-22", 10.6), ("stable30", "2026-11-22", 0.3),
    ("cme_lev", "2026-11-22", 99.7), ("cme_am", "2026-11-22", 8.0),
    ("vix", "2026-11-22", 99.7), ("cu_spec", "2026-11-22", 0.3),
    ("wiki", "2026-11-22", 91.5),
    ("global_ls", "2026-11-21", 94.5), ("tt_acct_ls", "2026-11-21", 94.0),
    ("oi30", "2026-11-21", 7.4), ("taker7", "2026-11-21", 4.1),
]


def _features():
    raw = {n: feeds.load(n) for n, _, _ in feeds.FEEDS}
    if raw.get("btc_price") is None or raw.get("binance_metrics") is None:
        _skip("no feed cache - run python src/build_sentiment.py first")
    return features.build(raw)


def test_snapshot_matches_spec():
    F = _features()
    bad = []
    for k, d, want in SNAPSHOT:
        got = F.at[pd.Timestamp(d), k + "_pct"]
        if not np.isfinite(got) or abs(got - want) > TOL:
            bad.append("%s @%s: %.1f vs spec %.1f" % (k, d, got, want))
    assert not bad, "snapshot off by more than %.1f pts: %s" % (TOL, bad)


def test_evidence_matches_spec():
    dcls = regime.load_dcls()
    if len(dcls) < 25:
        _skip("config/btc_dcl.txt has %d dates; the spec's evidence used the "
              "29-date hindsight count" % len(dcls))
    from sentiment import score
    doc = score.run(cut="2026-10-15", force=False)
    got = {r["key"]: r["pct_at_dcl"] for r in doc["rows"]}
    want = {r["key"]: r["pct_at_dcl"] for r in baseline_evidence.build()["rows"]}
    bad = ["%s: %.1f vs spec %.1f" % (k, got[k], v)
           for k, v in want.items() if k in got and abs(got[k] - v) > TOL]
    assert not bad, "evidence off by more than %.1f pts: %s" % (TOL, bad)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS ", name)
            except Skip as e:
                print("SKIP ", name, "-", e)
            except AssertionError as e:
                fails += 1
                print("FAIL ", name, "-", e)
    sys.exit(1 if fails else 0)
