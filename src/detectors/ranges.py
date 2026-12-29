"""Range engine - when a range starts, when it is confirmed, when it breaks.

Written to the user's range rules (2026-12-28), one bar at a time and causal:
nothing here ever looks at a bar later than the one being processed.

    FORMING      price has bounced/dropped `bounce` from a pivot WICK. A range
                 is likely, not guaranteed. Fib is drawn last pivot -> new pivot
                 and the 0.31 / 0.5 (then 0.618 / 0.69) are the watch levels.
    ESTABLISHED  that reaction itself turned, before retracing `max_retr` of the
                 leg, so both edges of the box are now known. (Past ~0.8 it is a
                 reversal, not a reaction at 0.31-0.69.)
    CONFIRMED    a third swing turned inside the box, on the correct half.
    BROKEN       one daily close beyond an edge (the user's rule, 2026-12-28),
                 carrying a CONFIDENCE that moves with every close after it: up
                 for each further close outside, up more if that close is higher
                 than the last, down for a lower close even though it is still
                 outside. ONE retest of the edge is allowed. A close back inside
                 is a huge mark against the break but does not kill it by itself.
                 Two running, or one on a second visit that takes confidence to
                 zero, and the break has FAILED: the
                 range resumes, redrawn to include the excursion - one range,
                 not two. (The user reads BTC Sep-Nov 2026 as one range for
                 exactly this reason.) Mirrored for breaks down.

A box taller than `max_height` bounces is not a range anyone trades: it is what
one liquidation wick leaves behind (Oct 2025 gave a dozen alts a 440-day "range"
7 to 250 bounces tall). It is refused, so the live range inside it is found.

`bounce` is 8% for BTC. 8% means something different on a coin that moves 9% a
day and on SPY, so other assets use the volatility-equivalent of BTC's 8%.
"""
import numpy as np
import pandas as pd

from detectors.compression import atr


def bounce_series(df, mult=None, fixed=None, lo=0.02, hi=0.35):
    """Per-bar reversal threshold as a fraction of price.
    fixed -> that number everywhere (BTC). mult -> mult x trailing median ATR%."""
    n = len(df)
    if fixed:
        return np.full(n, float(fixed))
    h, l, c = (df[k].values.astype(float) for k in ("high", "low", "close"))
    ap = pd.Series(atr(h, l, c, 14) / c)
    med = ap.rolling(365, min_periods=40).median().bfill().values
    return np.clip(med * mult, lo, hi)


# Break confidence, 0-100. The ORDER is the user's; the sizes are placeholders.
CONF = dict(start=30, close_outside=5, higher=10, lower=-15, close_inside=-40, second_retest=-20)


def _open_break(r, i, side, c, far, far_i):
    r.update(status="BROKEN", brk_i=i, brk_dir=side, end_i=i, far=far, far_i=far_i, conf=CONF["start"],
             retests=0, attached=True, back=0, n_out=1, retest_i=None)
    r["breaks"].append(dict(i=i, dir=side, lo=r["lo"], hi=r["hi"], path=[[i, CONF["start"]]], result=None))


def _track_break(r, i, h, l, c):
    """One more daily close on an open break. Returns 'failed' or None."""
    s = r["brk_dir"]
    edge = r["hi"] if s > 0 else r["lo"]
    out = s * (c[i] - edge) > 0
    touched = s * ((l[i] if s > 0 else h[i]) - edge) <= 0
    d = 0
    # a retest is a RETURN: price must first have printed a bar clear of the edge
    if not out and r["attached"] and r["retests"] == 0:
        r["retests"], r["retest_i"] = 1, i
    if touched and not r["attached"]:
        r["retests"] += 1
        r["retest_i"] = i
        if r["retests"] > 1: d += CONF["second_retest"]
    r["attached"] = bool(touched)
    if out:
        r["back"], r["n_out"] = 0, r["n_out"] + 1
        d += CONF["close_outside"] + (CONF["higher"] if s * (c[i] - c[i - 1]) > 0 else CONF["lower"])
    else:
        r["back"] += 1
        d += CONF["close_inside"]
    r["conf"] = int(np.clip(r["conf"] + d, 0, 100))
    r["breaks"][-1]["path"].append([i, r["conf"]])
    # a close inside is a heavy mark against the break, never a kill on its own:
    # it takes two running, or one on a second visit that leaves nothing in hand
    return "failed" if r["back"] >= 2 or (not out and r["retests"] >= 2 and r["conf"] == 0) else None


def run(df, bounce, merge_bars=30,
        merge_max_height=1.0, creep=0.25, max_retr=0.80, max_height=5.0):
    """Returns dict(ranges, forming, pivots, events, box_lo, box_hi, status).
    `ranges` is every range found, oldest first; box_lo/box_hi/status are per
    bar, as they were known AT that bar."""
    h, l, c, v = (df[k].values.astype(float) for k in ("high", "low", "close", "volume"))
    n = len(c)
    a = atr(h, l, c, 14)
    vmed = pd.Series(v).rolling(20, min_periods=5).median().values

    piv, ranges, events = [], [], []
    direction, ext, ext_i = 0, None, 0
    hi0, hi0i, lo0, lo0i = h[0], 0, l[0], 0
    act = brk = forming = None
    box_lo, box_hi = np.full(n, np.nan), np.full(n, np.nan)
    status = np.full(n, "none", dtype=object)
    known, legs = [()] * n, [None] * n                 # last pivots / live leg AS KNOWN each bar: `pivots`
                                                       # is edited later, so backtests must read these

    def log(i, kind, r=None):
        r = r or {}
        events.append(dict(i=i, kind=kind, range=r.get("id"), lo=r.get("lo"), hi=r.get("hi")))

    def vol_x(j, i):
        k = slice(j, min(j + 2, i + 1))
        return float(np.nanmax(v[k]) / vmed[j]) if vmed[j] and vmed[j] > 0 else np.nan

    for i in range(1, n):
        b, new = bounce[i], None
        # ---- swing tracker on wicks ----
        if direction == 0:
            if h[i] > hi0: hi0, hi0i = h[i], i
            if l[i] < lo0: lo0, lo0i = l[i], i
            if hi0i < i and c[i] <= hi0 * (1 - b):
                new, direction, ext, ext_i = ("H", hi0i, hi0), -1, l[i], i
            elif lo0i < i and c[i] >= lo0 * (1 + b):
                new, direction, ext, ext_i = ("L", lo0i, lo0), 1, h[i], i
        elif direction == 1:
            if h[i] > ext:
                ext, ext_i = h[i], i
                turned = c[i] <= ext * (1 - b)
            else:
                turned = l[i] <= ext * (1 - b)
            was_turn, was_i = turned, ext_i
            if turned:
                new, direction, ext, ext_i = (
                    ("H", ext_i, ext), -1, c[i] if ext_i == i else l[i], i)
            # the swing low was taken out before the bounce amounted to anything:
            # forget it and carry on with the old down leg. (A bounce that had
            # days to develop and then failed in one bar IS a real swing.)
            if piv and l[i] < piv[-1]["p"] and not (was_turn and was_i - piv[-1]["i"] >= 3):
                piv.pop(); direction, new, ext, ext_i, forming = -1, None, l[i], i, None
        else:
            if l[i] < ext:
                ext, ext_i = l[i], i
                turned = c[i] >= ext * (1 + b)
            else:
                turned = h[i] >= ext * (1 + b)
            was_turn, was_i = turned, ext_i
            if turned:
                new, direction, ext, ext_i = (
                    ("L", ext_i, ext), 1, c[i] if ext_i == i else h[i], i)
            if piv and h[i] > piv[-1]["p"] and not (was_turn and was_i - piv[-1]["i"] >= 3):
                piv.pop(); direction, new, ext, ext_i, forming = 1, None, h[i], i, None
        if new:
            piv.append(dict(t=new[0], i=new[1], p=float(new[2]), known=i,
                            vol_x=vol_x(new[1], i)))


        # ---- live range: hold, sweep or break ----
        if act:
            # wicks may widen the box, but only by `creep` of its height: without
            # the cap each sweep moves the goalposts for the next one and a
            # ten-month climb comes out as a single "range"
            cap = creep * act["h0"]
            top, bot = act["hi"], act["lo"]
            side = 1 if c[i] > top else -1 if c[i] < bot else 0
            act["ph"], act["pl"] = max(act["ph"], h[i]), min(act["pl"], l[i])
            if h[i] >= act["ph"]: act["phi"] = i
            if l[i] <= act["pl"]: act["pli"] = i
            if side:
                act["was"] = act["status"]
                _open_break(act, i, side, c, h[i] if side > 0 else l[i], i)
                log(i, "broken up" if side > 0 else "broken down", act)
                brk, act, forming = act, None, None
            else:
                # closed back inside: any wick beyond the edge was a sweep, and
                # the edge of the range is the wick
                if act["ph"] > act["hi"]:
                    act["sweeps"] += 1
                    if act["hi"] < act["hi0"] + cap:
                        act.update(hi=min(act["ph"], act["hi0"] + cap), hi_i=act["phi"])
                    act["ph"] = act["hi"]
                if act["pl"] < act["lo"]:
                    act["sweeps"] += 1
                    if act["lo"] > act["lo0"] - cap:
                        act.update(lo=max(act["pl"], act["lo0"] - cap), lo_i=act["pli"])
                    act["pl"] = act["lo"]
                if (new and act["status"] == "ESTABLISHED" and piv[-1]["i"] > act["second_i"]
                        and act["lo"] <= piv[-1]["p"] <= act["hi"]):
                    pos = (piv[-1]["p"] - act["lo"]) / (act["hi"] - act["lo"])
                    if (pos < .5) == (piv[-1]["t"] == "L"):
                        act.update(status="CONFIRMED", conf_i=i)
                        log(i, "confirmed", act)
        # ---- broken range: is the break failing? ----
        elif brk:
            up = brk["brk_dir"] > 0
            brk["far"] = max(brk["far"], h[i]) if up else min(brk["far"], l[i])
            if up and h[i] >= brk["far"]: brk["far_i"] = i
            if not up and l[i] <= brk["far"]: brk["far_i"] = i
            run_ = (brk["far"] - brk["hi"]) if up else (brk["lo"] - brk["far"])
            tall = max(brk["hi"], brk["far"]) / min(brk["lo"], brk["far"]) - 1 > max_height * b
            fail = _track_break(brk, i, h, l, c)
            other = c[i] < brk["lo"] if up else c[i] > brk["hi"]
            if other:                                  # straight out of the far side
                brk["breaks"][-1]["result"] = "failed"
                _open_break(brk, i, -brk["brk_dir"], c, l[i] if up else h[i], i)
                log(i, "broken up" if brk["brk_dir"] > 0 else "broken down", brk)
            elif i - brk["brk_i"] > merge_bars or run_ > merge_max_height * brk["h0"] or tall:
                brk["breaks"][-1]["result"] = "held"
                log(i, "break held", brk)
                brk = None
            elif fail:
                act, brk = brk, None
                act["breaks"][-1]["result"] = "failed"
                # one or two closes outside was a sweep: the box may creep, no
                # more. Longer than that was a real excursion: redraw around it.
                real, cap = act["n_out"] >= 3, creep * act["h0"]
                if up and act["far"] > act["hi"]:
                    act.update(hi=act["far"] if real else max(act["hi"], min(act["far"], act["hi0"] + cap)), hi_i=act["far_i"])
                if not up and act["far"] < act["lo"]:
                    act.update(lo=act["far"] if real else min(act["lo"], max(act["far"], act["lo0"] - cap)), lo_i=act["far_i"])
                if real:
                    act["merges"] += 1
                    act.update(hi0=act["hi"], lo0=act["lo"])
                else:
                    act["sweeps"] += 1
                act.update(status=act["was"], end_i=None, brk_i=None, brk_dir=0, ph=act["hi"], pl=act["lo"])
                forming = None
                log(i, "failed break, range resumed", act)

        # ---- a new swing with no live range: start or complete one ----
        if new and not act:
            P = piv[-1]
            if forming and P["t"] != forming["P"]["t"]:
                F, Q = forming["P"], forming["Q"]
                retr = abs(P["p"] - F["p"]) / abs(Q["p"] - F["p"])
                lo, hi = sorted((F["p"], P["p"]))
                if retr <= max_retr and hi / lo - 1 <= max_height * b and lo <= c[i] <= hi:
                    act = dict(id=None, lo=lo, hi=hi,
                               lo_i=F["i"] if F["t"] == "L" else P["i"],
                               hi_i=F["i"] if F["t"] == "H" else P["i"],
                               start_i=F["i"], second_i=P["i"], form_i=F["known"], est_i=i,
                               conf_i=None, brk_i=None, brk_dir=0, end_i=None,
                               status="ESTABLISHED", first=F["t"], retr=retr,
                               origin=dict(i=Q["i"], p=Q["p"], t=Q["t"]), vol_x=F["vol_x"],
                               h0=hi - lo, hi0=hi, lo0=lo, sweeps=0, merges=0, breaks=[],
                               ph=hi, pl=lo, phi=P["i"], pli=P["i"])
                    act["id"] = pd.Timestamp(df["datetime"].iloc[F["i"]]).strftime("%Y-%m-%d")
                    ranges.append(act)
                    log(i, "established", act)
                    if brk: brk["breaks"][-1]["result"] = "held"
                    forming = brk = None
                else:
                    forming = dict(Q=F, P=P, i=i)
                    log(i, "forming")
            elif len(piv) >= 2:
                forming = dict(Q=piv[-2], P=P, i=i)
                log(i, "forming")

        if act:
            box_lo[i], box_hi[i], status[i] = act["lo"], act["hi"], act["status"]
        elif forming:
            status[i] = "FORMING"
        elif brk:
            status[i] = "BROKEN"
        known[i] = tuple((q["i"], q["p"], q["t"]) for q in piv[-6:])
        if forming and not act: legs[i] = (forming["P"]["p"], forming["Q"]["p"], forming["P"]["t"], forming["P"]["i"])

    return dict(known=known, legs=legs, ranges=ranges, active=act, forming=forming, broken=brk, pivots=piv,
                events=events, box_lo=box_lo, box_hi=box_hi, status=status, atr=a,
                swing=dict(dir=direction, p=ext, i=ext_i))
