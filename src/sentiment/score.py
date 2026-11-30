#!/usr/bin/env python3
"""Re-score every series against the BTC daily cycle lows. Monthly.

Port of the methodology in the sentiment spec, section 1:

  Percentile at DCLs   mean causal percentile on the DCL dates.
  Significance         circular-shift null - the WHOLE DCL set is shifted by one
                       random offset inside the feature's data window, wrapping
                       at the end, so the spacing between lows is preserved and
                       only their alignment with the series is destroyed. 2,000
                       draws, two-sided.
  Beyond price         the feature's percentile regressed on the 30-day-return
                       percentile across all days; the mean RESIDUAL at DCLs is
                       what the series says that price momentum does not. Tested
                       with the same circular null. This is the column that
                       separated real signals from price echoes.
  Extremes             pct <= 10 or >= 90, fixed in advance, never swept.
                       Lift = P(within +-7d of a DCL | extreme) / base rate.
                       Recall = share of DCLs with >= 1 extreme day within +-7d.
  Regime split         mean percentile at lower-low vs higher-low DCLs.
  Forward 30d          after each tail EPISODE (first day of a run; a new
                       episode needs > 10 days since the last extreme day),
                       mean forward 30d return against the unconditional mean,
                       with a random-day null of the same size.

  python src/sentiment/score.py                    # score and publish
  python src/sentiment/score.py --cut 2026-10-15   # reproduce the spec's data cut
  python src/sentiment/score.py --force            # publish even with < 25 DCLs

GUARD: the published evidence came from a 29-DCL hindsight count. A re-run on a
shorter list would replace it with something weaker that looks the same, so
with fewer than MIN_DCLS dates the result goes to data/sentiment/ for
inspection and docs/ is left alone unless --force is given.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sentiment import feeds, features, regime

DRAWS = 2000
NEAR = 7
LO, HI = 10.0, 90.0
MIN_DCLS = 25
OUT = os.path.join("docs", "sentiment", "evidence.json")


def _near_mask(index, dcls, k=NEAR):
    m = np.zeros(len(index), bool)
    pos = index.get_indexer(dcls)
    for p in pos[pos >= 0]:
        m[max(0, p - k):p + k + 1] = True
    return m


def _shift_sets(index_valid, dcls, rng, n=DRAWS):
    """Yield index positions of the DCL set shifted by random circular offsets."""
    span = len(index_valid)
    base = index_valid.get_indexer(dcls)
    base = base[base >= 0]
    for _ in range(n):
        off = int(rng.integers(1, span))
        yield (base + off) % span


def _two_sided(obs, null):
    c = float(np.mean(null))
    return float(np.mean(np.abs(null - c) >= abs(obs - c)))


def score_feature(F, key, dcls, T, rng):
    # STUDY WINDOW. The null, the price regression and the base rate are all
    # confined to the span of the DCL list (+-30 days), never the feature's
    # whole history. Copper data runs from 2000; letting the circular shift
    # wander there compares 2023-26 lows with dates in 2005 or 2010, so any slow
    # macro series whose recent level differs from its 25-year average comes
    # out "significant". (It did: copper/gold z scored p=0.009 before this.)
    # The question is whether a series is unusual at lows RELATIVE TO OTHER
    # DAYS OF THE SAME PERIOD. Forward returns below still use full history,
    # as the spec does - that test is about tail episodes, not DCLs.
    full = F[key + "_pct"]
    lo_d, hi_d = dcls[0] - pd.Timedelta(days=30), dcls[-1] + pd.Timedelta(days=30)
    s = full.loc[lo_d:hi_d]
    valid = s.dropna()
    if len(valid) < 365:
        return None
    idx = valid.index
    d_in = [d for d in dcls if d in idx]
    if len(d_in) < 8:
        return None
    vals = valid.to_numpy()

    obs = float(valid.loc[d_in].mean())
    null = np.array([vals[p].mean() for p in _shift_sets(idx, d_in, rng)])
    out = {"key": key, "n_dcl": len(d_in), "pct_at_dcl": round(obs, 1),
           "p": round(_two_sided(obs, null), 4)}

    # beyond price: residual of the feature percentile on the 30d-return percentile
    both = pd.concat([s, F["ret30_pct"].loc[lo_d:hi_d]], axis=1).dropna()
    both.columns = ["y", "x"]
    if len(both) > 365:
        b, a = np.polyfit(both["x"], both["y"], 1)
        res = both["y"] - (a + b * both["x"])
        r_in = [d for d in d_in if d in res.index]
        if len(r_in) >= 8:
            ro = float(res.loc[r_in].mean())
            rv = res.to_numpy()
            rn = np.array([rv[p].mean() for p in _shift_sets(res.index, r_in, rng)])
            out["resid"] = round(ro, 1)
            out["resid_p"] = round(_two_sided(ro, rn), 4)
            out["corr_price"] = round(float(np.corrcoef(both["x"], both["y"])[0, 1]), 2)

    # extremes, both tails
    near = _near_mask(idx, d_in)
    base = float(near.mean())
    out["base_rate"] = round(base, 3)
    for tail, ext in (("lo", vals <= LO), ("hi", vals >= HI)):
        if ext.sum() < 10:
            continue
        lift = float(near[ext].mean()) / base if base else np.nan
        pos = idx.get_indexer(d_in)
        rec = float(np.mean([ext[max(0, p - NEAR):p + NEAR + 1].any() for p in pos]))
        out[tail] = {"lift": round(lift, 2), "recall": round(rec, 2), "days": int(ext.sum())}

    # regime split
    if T is not None and not T.empty:
        tt = T.set_index("date")
        ll = [d for d in d_in if d in tt.index and tt.at[d, "lower_low"] is True]
        hl = [d for d in d_in if d in tt.index and tt.at[d, "lower_low"] is False]
        if ll and hl:
            out["lower_low"] = round(float(valid.loc[ll].mean()), 1)
            out["higher_low"] = round(float(valid.loc[hl].mean()), 1)
            out["n_ll"], out["n_hl"] = len(ll), len(hl)

    # forward 30d after tail episodes, on the feature's full history
    fwd = (F["close"].shift(-30) / F["close"] - 1.0) * 100.0
    ok = full.notna() & fwd.notna()
    sv, fv = full[ok].to_numpy(), fwd[ok].to_numpy()
    uncond = float(fv.mean())
    out["fwd_uncond"] = round(uncond, 2)
    for tail, ext in (("lo", sv <= LO), ("hi", sv >= HI)):
        ep, last = [], -10 ** 9
        for i in np.flatnonzero(ext):
            if i - last > 10:
                ep.append(i)
            last = i
        if len(ep) < 8:
            continue
        m = float(fv[ep].mean())
        nul = np.array([fv[rng.integers(0, len(fv), len(ep))].mean() for _ in range(DRAWS)])
        out.setdefault(tail, {})
        out[tail].update({"fwd30": round(m, 2), "fwd_n": len(ep),
                          "fwd_p": round(_two_sided(m, nul), 4)})
    return out


def run(cut=None, force=False, seed=0):
    raw = {name: feeds.load(name) for name, _, _ in feeds.FEEDS}
    F = features.build(raw)
    if cut:
        F = F.loc[:pd.Timestamp(cut)]
    dcls = regime.load_dcls()
    T = regime.dcl_table(F, dcls)
    rng = np.random.default_rng(seed)
    rows = []
    for k in features.KEYS + ["ret30"]:
        r = score_feature(F, k, dcls, T, rng)
        if r:
            rows.append(r)
            print("  %-11s n=%2d  pct@DCL %5.1f  p=%.3f  resid %s"
                  % (k, r["n_dcl"], r["pct_at_dcl"], r["p"],
                     "%+.1f (p=%.3f)" % (r["resid"], r["resid_p"]) if "resid" in r else "-"))

    prev = None
    if os.path.exists(OUT):
        try:
            prev = {r["key"]: r for r in json.load(open(OUT, encoding="utf-8")).get("rows", [])}
        except Exception:
            prev = None
    crossed = []
    if prev:
        for r in rows:
            p0 = (prev.get(r["key"]) or {}).get("p")
            if p0 is not None and ((p0 < 0.05) != (r["p"] < 0.05)):
                crossed.append({"key": r["key"], "was": p0, "now": r["p"]})

    doc = {"source": "re-run", "run_date": time.strftime("%Y-%m-%d"),
           "data_cut": str(F.index[-1].date()), "dcl_file": "config/btc_dcl.txt",
           "n_dcls": len(dcls), "draws": DRAWS, "rows": rows, "crossed": crossed}
    if len(dcls) < MIN_DCLS and not force:
        alt = os.path.join(feeds.ROOT, "evidence_check.json")
        json.dump(doc, open(alt, "w", encoding="utf-8"), indent=1)
        print("\nonly %d DCLs (< %d): NOT publishing. Written to %s for inspection."
              % (len(dcls), MIN_DCLS, alt))
        return doc
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(doc, open(OUT, "w", encoding="utf-8"), indent=1)
    print("\npublished %s (%d series, %d DCLs)%s"
          % (OUT, len(rows), len(dcls), "  CROSSED 0.05: %s" % crossed if crossed else ""))
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", help="score only data up to this date (YYYY-MM-DD)")
    ap.add_argument("--force", action="store_true", help="publish even with a short DCL list")
    a = ap.parse_args()
    run(a.cut, a.force)
