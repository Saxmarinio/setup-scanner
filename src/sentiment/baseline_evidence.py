"""The spec's section-1 evidence, transcribed into the shape score.py writes.

This is what the page shows until a monthly re-run on the full hindsight DCL
list replaces it. Kept as code rather than a hand-edited JSON so every number
sits next to its source line and a typo is reviewable in a diff.

Source: sentiment page spec, 23 Nov 2026 - hindsight count, 29 DCLs
2022-05-12 -> 2026-09-15, circular-shift null with 2,000 draws.
p-values the spec reports as "<0.001" are stored as 0.0005 and displayed as
"<0.001"; nothing smaller is claimed.

  python src/sentiment/baseline_evidence.py   # writes docs/sentiment/evidence.json
"""
import json, os

LT = 0.0005   # "<0.001"

ROWS = [
    # key          pct@DCL  p     camel_p  resid  resid_p corr
    ("global_ls",  79.2,   LT,    LT,      18.9,  LT,    -0.63),
    ("tt_acct_ls", 80.1,   LT,    LT,      16.0,  LT,    -0.70),
    ("wiki",       59.1,   0.028, 0.002,   15.6,  LT,     0.26),
    ("fng",        37.0,   0.002, LT,       1.1,  0.72,   0.71),
    ("oi30",       32.3,   LT,    LT,      -3.6,  0.15,   0.82),
    ("fund7",      44.1,   0.21,  0.28,    None,  None,   None),
    ("tt_pos_ls",  66.3,   0.08,  0.23,    None,  None,   None),
    ("taker7",     49.1,   0.93,  0.82,    None,  None,   None),
    ("stable30",   46.4,   0.29,  0.54,    None,  None,   None),
    ("cbprem7",    46.1,   0.38,  0.21,    None,  None,   None),
    ("cme_lev",    48.3,   0.75,  0.68,    None,  None,   None),
    ("cme_am",     54.2,   0.28,  0.81,    None,  None,   None),
    ("cu_spec",    54.9,   0.94,  0.81,    None,  None,   None),
    ("cugo_z",     53.8,   0.38,  0.25,    None,  None,   None),
    ("vix",        51.0,   0.91,  0.89,    None,  None,   None),
    ("gdelt14",    43.8,   0.49,  0.35,    None,  None,   None),
    ("ret30",      31.4,   None,  None,    None,  None,   None),
]

# Extreme-reading signal quality (hindsight count). Only these five clear 1.5
# lift; the spec reports everything else in a 0.16-1.41 band.
EXTREMES = {
    ("fng", "lo"):        (1.82, 0.38, 231),
    ("oi30", "lo"):       (1.56, 0.24, 155),
    ("tt_acct_ls", "hi"): (1.65, 0.41, 156),
    ("global_ls", "hi"):  (1.63, 0.45, 151),
    ("vix", "hi"):        (1.62, 0.28, 177),
}

# Regime split: lower-low DCLs (n=13) vs higher-low DCLs (n=15), mean pct.
REGIME = {
    "fng":        (20.0, 54.0),
    "fund7":      (30.5, 58.0),
    "oi30":       (17.6, 44.1),
    "global_ls":  (87.1, 72.3),
    "tt_acct_ls": (92.2, 70.0),
    "cbprem7":    (31.5, 61.7),
    "stable30":   (34.6, 59.8),
}

# Forward 30d return after tail episodes. None reached p < 0.05.
FORWARD = {
    ("fng", "hi"):       (9.6, 20, 0.08),
    ("cbprem7", "hi"):   (8.5, 30, 0.06),
    ("wiki", "hi"):      (8.1, None, 0.11),
    ("global_ls", "lo"): (6.8, 24, 0.11),
    ("fng", "lo"):       (-1.4, 28, 0.29),
}
FWD_UNCOND = 2.4


def build():
    rows = []
    for key, pct, p, cp, res, rp, corr in ROWS:
        r = {"key": key, "pct_at_dcl": pct}
        if p is not None:
            r["p"] = p
        if cp is not None:
            r["camel_p"] = cp
        if res is not None:
            r.update({"resid": res, "resid_p": rp, "corr_price": corr})
        for tail in ("lo", "hi"):
            t = {}
            if (key, tail) in EXTREMES:
                lift, rec, days = EXTREMES[(key, tail)]
                t.update({"lift": lift, "recall": rec, "days": days})
            if (key, tail) in FORWARD:
                f, n, fp = FORWARD[(key, tail)]
                t.update({"fwd30": f, "fwd_p": fp})
                if n:
                    t["fwd_n"] = n
            if t:
                r[tail] = t
        if key in REGIME:
            r["lower_low"], r["higher_low"] = REGIME[key]
            r["n_ll"], r["n_hl"] = 13, 15
        rows.append(r)
    return {"source": "spec", "run_date": "2026-11-23",
            "data_cut": "2026-10-15", "dcl_file": "BTC_cycle_lows.txt (hindsight count)",
            "n_dcls": 29, "draws": 2000, "base_rate": 0.26, "fwd_uncond": FWD_UNCOND,
            "rows": rows, "crossed": []}


if __name__ == "__main__":
    out = os.path.join("docs", "sentiment", "evidence.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(build(), open(out, "w", encoding="utf-8"), indent=1)
    print("wrote", out)
