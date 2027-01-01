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

A FREAK candle (true range `freak` times the median of the 20 days before it,
about two a year per asset) never decides a range (user, 2027-01-01, copper's
31 Dec 2026). If it leaves a live range it stretches no edge and cannot settle a
break; its close still opens the break attempt, and the ordinary candles after it
decide. Back inside: it was a deviation and its swing point is struck out.
`settle` ordinary closes outside: broken for real, and the freak candle may then
start the next range, as the crash lows that start BTC's do.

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


def freaks(h, l, c, k, days=20, most=2, within=10):
    """Days whose true range is k times the median of the `days` before. Past `most` in `within` days it is the new normal, not a freak."""
    pc = np.r_[c[0], c[:-1]]
    tr = pd.Series((np.maximum(h, pc) - np.minimum(l, pc)) / pc)
    size = (tr / tr.shift(1).rolling(days, min_periods=10).median()).values
    big = size > k
    out = np.zeros(len(c), bool)
    for i in np.where(big)[0]: out[i] = out[max(0, i - within + 1):i].sum() < most
    return out, size


def strike(piv, bad):
    """Swing points without the ones on freak candles; of two lows (highs) left side by side the lower (higher) stays."""
    out = []
    for p in piv:
        if p["i"] in bad: continue
        if out and out[-1]["t"] == p["t"]:
            if (p["p"] < out[-1]["p"]) == (p["t"] == "L"): out[-1] = p
        else: out.append(p)
    return out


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
        merge_max_height=1.0, creep=0.25, max_retr=0.80, max_height=5.0, freak=4.0, settle=5):
    """Returns dict(ranges, forming, pivots, events, box_lo, box_hi, status).
    `ranges` is every range found, oldest first; box_lo/box_hi/status are per
    bar, as they were known AT that bar."""
    h, l, c, v = (df[k].values.astype(float) for k in ("high", "low", "close", "volume"))
    n = len(c)
    a = atr(h, l, c, 14)
    odd, size = freaks(h, l, c, freak)
    vmed = pd.Series(v).rolling(20, min_periods=5).median().values

    piv, ranges, events = [], [], []
    direction, ext, ext_i = 0, None, 0
    hi0, hi0i, lo0, lo0i = h[0], 0, l[0], 0
    act = brk = forming = None
    queue = []                                         # swings seen while a freak break is unsettled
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
        live = act or brk
        wild = bool(odd[i] and live and (h[i] > live["hi"] or l[i] < live["lo"]))      # a freak candle outside a live range
        # ---- swing tracker on wicks ----
        if wild and act and act["lo"] <= c[i] <= act["hi"]: pass                       # wick out, close in: a deviation already
        elif direction == 0:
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
            if wild and not side: act["sweeps"] += 1; act["wild"].append(i)
            if not wild: act["ph"], act["pl"] = max(act["ph"], h[i]), min(act["pl"], l[i])
            if h[i] >= act["ph"]: act["phi"] = i
            if l[i] <= act["pl"]: act["pli"] = i
            if side:
                act["was"] = act["status"]
                edge = top if side > 0 else bot        # a freak candle counts for its close being outside, not for how far it went
                _open_break(act, i, side, c, edge if wild else h[i] if side > 0 else l[i], i)
                act["by_freak"], act["ordinary"] = float(size[i]) if wild else False, 0
                if wild: act["wild"].append(i)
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
            if not wild and (c[i] > brk["hi"] if up else c[i] < brk["lo"]): brk["ordinary"] += 1
            if wild: brk["wild"].append(i)
            else: brk["far"] = max(brk["far"], h[i]) if up else min(brk["far"], l[i])
            if wild: pass
            elif up and h[i] >= brk["far"]: brk["far_i"] = i
            elif not up and l[i] <= brk["far"]: brk["far_i"] = i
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
                if act["wild"] and piv:                # strike out the freak swing and pick the old leg up again
                    last = piv[-1]["i"] in act["wild"]; piv[:] = strike(piv, act["wild"])
                    if last and piv:
                        new, direction = None, 1 if piv[-1]["t"] == "L" else -1
                        js = [j for j in range(piv[-1]["i"] + 1, i + 1) if j not in act["wild"]] or [i]
                        ext_i = max(js, key=lambda j: h[j]) if direction > 0 else min(js, key=lambda j: l[j])
                        ext = h[ext_i] if direction > 0 else l[ext_i]
                log(i, "failed break, range resumed", act)

        # ---- a new swing with no live range: start or complete one ----
        open_ = bool(brk and brk["by_freak"] and brk["ordinary"] < settle)
        if new and not act: queue.append(piv[-1])
        if not open_:
            todo, queue = [] if act else [q for q in queue if any(q is x for x in piv)], []
        for P in [] if open_ else todo:
            if act: break
            at_ = next(j for j, x in enumerate(piv) if x is P)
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
                               ph=hi, pl=lo, phi=P["i"], pli=P["i"], wild=[], by_freak=False)
                    act["id"] = pd.Timestamp(df["datetime"].iloc[F["i"]]).strftime("%Y-%m-%d")
                    ranges.append(act)
                    log(i, "established", act)
                    if brk: brk["breaks"][-1]["result"] = "held"
                    forming = brk = None
                else:
                    forming = dict(Q=F, P=P, i=i)
                    log(i, "forming")
            elif at_ >= 1:
                forming = dict(Q=piv[at_ - 1], P=P, i=i)
                log(i, "forming")

        if act:
            box_lo[i], box_hi[i], status[i] = act["lo"], act["hi"], act["status"]
        elif forming:
            status[i] = "FORMING"
        elif brk:
            status[i] = "BROKEN"
        known[i] = tuple((q["i"], q["p"], q["t"]) for q in piv[-6:])
        if forming and not act: legs[i] = (forming["P"]["p"], forming["Q"]["p"], forming["P"]["t"], forming["P"]["i"])

    if brk and brk["by_freak"] and brk["ordinary"] < settle:
        piv = strike(piv, brk["wild"])
    return dict(known=known, legs=legs, ranges=ranges, active=act, forming=forming, broken=brk, pivots=piv,
                events=events, box_lo=box_lo, box_hi=box_hi, status=status, atr=a,
                swing=dict(dir=direction, p=ext, i=ext_i))
