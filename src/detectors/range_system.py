"""Range trading system: macro bias -> range -> levels -> confluence -> plans.

`assess()` turns one asset's bars into everything the page shows. All weights and
tolerances come from config/ranges.yaml; none of them has been fitted, they are
the user's ordering of importance written as numbers.
"""
import datetime as dt
import numpy as np
import pandas as pd

from detectors import noodle as nd_, oscillators as osc, pitchfork as pf, ranges as rg, zones as zn

FIBS = (0.31, 0.5, 0.618, 0.69)
TF = ("Y", "M", "W", "D", "4H")
px = lambda a, b, f: a * (b / a) ** f                  # fibs are measured on a log scale: 0 at a, 1 at b (user, 2026-12-29)
MAGNETS = ("fvg", "weekly open", "monthly open")       # price is drawn to these, they do not block it


# ---------- 1. macro direction ----------
def _periods(d1, rule, today):
    x = d1.set_index("datetime")
    g = x.groupby(x.index.to_period(rule))
    p = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    return p, p[[k.end_time.date() < today for k in p.index]]


def macro_bias(d1, h4, today):
    """Colour of the last CLOSED candle on each timeframe, top down."""
    v = {}
    for tf, rule in (("Y", "Y"), ("M", "M"), ("W", "W-SUN")):
        done = _periods(d1, rule, today)[1]
        v[tf] = None if done.empty else (1 if done.close.iloc[-1] >= done.open.iloc[-1] else -1)
    v["D"] = 1 if d1.close.iloc[-1] >= d1.open.iloc[-1] else -1
    v["4H"] = None if h4 is None or h4.empty else (1 if h4.close.iloc[-1] >= h4.open.iloc[-1] else -1)
    w = dict(zip(TF, (5, 4, 3, 2, 1)))
    have = [t for t in TF if v[t]]
    score = sum(v[t] * w[t] for t in have) / sum(w[t] for t in have)
    side = 1 if score > 0 else -1 if score < 0 else 0
    run = best = 1                                   # longest sequential agreement
    for a, b in zip(have, have[1:]):
        run = run + 1 if v[a] == v[b] else 1
        best = max(best, run)
    return dict(tf=v, score=round(score, 2), side=side, agree=best, of=len(have),
                word="long" if side > 0 else "short" if side < 0 else "neutral")


# ---------- 2. levels ----------
def macro_leg(w1, rev):
    """Bear-market low -> ATH on weekly bars: the ATH, and the lowest low since
    price last came down `rev` from an earlier peak."""
    h, l = w1.high.values.astype(float), w1.low.values.astype(float)
    top = int(np.argmax(h))
    lo_i = top
    for i in range(top, -1, -1):
        if l[i] < l[lo_i]: lo_i = i
        if h[i] * (1 - rev) >= l[lo_i] and i < lo_i: break
    return (float(l[lo_i]), float(h[top]), lo_i, top) if h[top] > l[lo_i] else None


def zigzag(d, thr):
    """Alternating swing pivots on wicks, each confirmed by a `thr` reversal."""
    h, l = d.high.values.astype(float), d.low.values.astype(float)
    piv, up, e, ei = [], None, None, 0
    hi, hi_i, lo, lo_i = h[0], 0, l[0], 0
    for i in range(1, len(h)):
        if up is None:
            if h[i] > hi: hi, hi_i = h[i], i
            if l[i] < lo: lo, lo_i = l[i], i
            if hi_i < i and l[i] <= hi * (1 - thr): piv.append(dict(t="H", i=hi_i, p=hi, known=i)); up, e, ei = False, l[i], i
            elif lo_i < i and h[i] >= lo * (1 + thr): piv.append(dict(t="L", i=lo_i, p=lo, known=i)); up, e, ei = True, h[i], i
        elif up:
            if h[i] > e: e, ei = h[i], i
            elif l[i] <= e * (1 - thr): piv.append(dict(t="H", i=ei, p=e, known=i)); up, e, ei = False, l[i], i
        else:
            if l[i] < e: e, ei = l[i], i
            elif h[i] >= e * (1 + thr): piv.append(dict(t="L", i=ei, p=e, known=i)); up, e, ei = True, h[i], i
    return piv, (None if up is None else dict(t="H" if up else "L", i=ei, p=e))


def macro_swing(d, bounce, cfg):
    """The last big swing, for the macro fibs and the macro fork.

    "Big" = `macro_mult` ordinary bounces. If an asset has not made three of
    those, step down until it has, so every asset gets a macro read. The fib leg
    is the last finished swing, unless the move since has already undone
    `macro_flip` of it, in which case the new move IS the macro leg."""
    for k in (cfg["macro_mult"], 2.5, 2.0, 1.5, 1.0):
        piv, run_ = zigzag(d, min(.6, k * bounce))
        if len(piv) >= 3: break
    if len(piv) < 2: return piv, None
    A, B = piv[-2], piv[-1]
    if abs(run_["p"] - B["p"]) >= cfg["macro_flip"] * abs(B["p"] - A["p"]): A, B = B, run_
    return piv, dict(a=A, b=B, mult=k)


def level_book(d1, w1, h4, a, cfg, today, pivots=(), swing=None):
    """Every level that can add confluence. group = counted once per plan."""
    L = []
    def add(group, label, lo, hi=None, side=0, i=None):
        if lo is not None and np.isfinite(lo):
            L.append(dict(group=group, label=label, lo=float(lo), hi=float(lo if hi is None else hi),
                          side=side, **({} if i is None else dict(i=i))))
    c = d1.close
    if len(c) >= 200: add("ma", "200D MA", c.tail(200).mean())
    if len(w1) >= 50: add("ma", "50W MA", w1.close.tail(50).mean())
    leg = macro_leg(w1, cfg["macro_reversal"]) if len(w1) > 20 else None
    if leg:
        for f in (0.31, 0.5, 0.618):
            add("macro fib", f"cycle {f:g}", px(leg[1], leg[0], f), side=1)
    if swing:
        # a retracement has a side: pulling back from a high it is support,
        # bouncing off a low it is resistance
        s = 1 if swing["b"]["t"] == "H" else -1
        for f in FIBS: add("macro fib", f"macro {f:g}", px(swing["b"]["p"], swing["a"]["p"], f), side=s)
    y = d1[d1.datetime.dt.year == today.year]
    if len(y) and y.volume.sum() > 0:
        add("yvwap", f"{today.year} VWAP", ((y.high + y.low + y.close) / 3 * y.volume).sum() / y.volume.sum())
    # only the CURRENT week's and month's open (user, 2026-12-29). Always shown;
    # once price has come back to it, it stops counting towards the score.
    for rule, nm, grp in (("W-SUN", "W open", "weekly open"), ("M", "M open", "monthly open")):
        k = pd.Period(today, freq=rule)
        src = next((q for q in (d1, h4) if q is not None and (q.datetime >= k.start_time).any()), None)
        if src is None: k = _periods(d1, rule, today)[0].index[-1]; src = d1
        x = src[src.datetime >= k.start_time]
        o, rest = float(x.open.iloc[0]), x[x.datetime.dt.date > x.datetime.iloc[0].date()]
        done = ((rest.low <= o) & (rest.high >= o)).any()
        add(grp + " tagged" if done else grp, nm + (" (tagged)" if done else ""), o)
    for df, nm, grp in ((d1, "D noodle", "noodle D"), (h4, "4H noodle", "noodle 4H")):
        if df is not None and len(df) > 60:
            n = nd_.money_noodle(df)
            add(grp, nm, n["lower"].iloc[-1], n["upper"].iloc[-1])
    for z in zn.order_blocks(d1, swings=pivots):
        add("order block", f"{'bull' if z['side'] > 0 else 'bear'} OB ({z['rule']})", z["lo"], z["hi"], z["side"], z["i"])
    for z in zn.fvgs(d1):
        add("fvg", f"{'bull' if z['side'] > 0 else 'bear'} FVG", z["lo"], z["hi"], z["side"], z["i"])
    return L, leg


def touches(df, p, start, tol):
    """Separate visits to a price since bar `start` (must leave for 3 bars)."""
    hit = np.nonzero((df.low.values[start:] <= p + tol) & (df.high.values[start:] >= p - tol))[0]
    return int(1 + (np.diff(hit) > 3).sum()) if len(hit) else 0


# ---------- 3. plans ----------
def _plan(system, name, side, entry, sl, tps):
    risk = side * (entry - sl)
    return dict(system=system, name=name, side=side, entry=entry, sl=sl,
                tps=[dict(label=t, p=p, rr=round(side * (p - entry) / risk, 2))
                     for t, p in tps if side * (p - entry) > 0]) if risk > 0 else None


def range_plans(r, d1, a, median, cfg):
    lo, hi, H = r["lo"], r["hi"], r["hi"] - r["lo"]
    pad = cfg["stop_atr"] * a
    mid = ("range 0.5", px(lo, hi, .5))
    out = []
    for nm, f, side in (("range low", 0, 1), ("0.31", .31, 1), ("0.69", .69, -1), ("range high", 1, -1)):
        e = px(lo, hi, f)
        sl = lo - pad if side > 0 else hi + pad
        first = mid
        if median and lo < median < hi and side * (median - e) > .1 * H: first = ("fork median", median)
        far = ("0.69", px(lo, hi, .69)) if side > 0 else ("0.31", px(lo, hi, .31))
        edge = ("range high", hi) if side > 0 else ("range low", lo)
        tps = sorted([first, far, edge], key=lambda t: side * t[1])
        out.append(_plan("range", nm, side, e, sl, tps))
    return out


def forming_plans(f, d1, a, cfg):
    """Leg just reversed: fade the reaction at the retracement levels."""
    P, Q = f["P"]["p"], f["Q"]["p"]
    side = -1 if f["P"]["t"] == "L" else 1            # bounce off a low is sold
    seg = d1.iloc[f["P"]["i"]:]
    reached = abs(np.log((seg.high.max() if side < 0 else seg.low.min()) / P) / np.log(Q / P))
    pad, out = cfg["stop_atr"] * a, []
    for fib in FIBS:
        if reached > fib + .06: continue              # already gone through
        e = px(P, Q, fib)
        stop = px(P, Q, .69 if fib <= .5 else 1.0) - side * pad
        out.append(_plan("forming", f"leg {fib:g}", side, e, stop,
                         [("half way back", px(P, Q, fib / 2)), ("leg extreme", P)]))
    return out, reached


def break_plans(r, a, cfg):
    """User's break rule: a daily close beyond the edge, one retest allowed. The
    plan is that retest; once it has been used there is no second one. Stop 0.31
    of the box back inside, one box height as the target."""
    if r["retests"] > 1 or (r["retests"] == 1 and not r["attached"]): return []
    s, H = r["brk_dir"], r["hi"] - r["lo"]
    e = r["hi"] if s > 0 else r["lo"]
    return [_plan("break", "retest of broken " + ("high" if s > 0 else "low"), s, e, px(r["lo"], r["hi"], .69 if s > 0 else .31),
                  [("half box", e + s * .5 * H), ("full box", e + s * H)])]


def _at(x, L, a, tol, mean5):
    """+1 price is holding on top of level L, -1 capped underneath, 0 not there."""
    lo, hi = L["lo"], L["hi"]
    if x < lo - tol or x > hi + tol: return 0
    if L["side"]: return L["side"]                     # order blocks, FVGs and retracements know their side
    if hi - lo > .2 * a: return 1 if x >= hi else -1 if x <= lo else 0      # noodle: inside = neither
    m = (lo + hi) / 2
    ref = x if abs(x - m) > .1 * a else mean5          # sat right on it: which side did it come from
    return 1 if ref >= m else -1


def location(x, side, r, f, touched, cfg):
    """How good is this PLACE for this side? +3 at your edge of the range, +2 at
    0.31, nothing in the middle, negative on the far side."""
    if r:
        u = np.log(x / r["lo"]) / np.log(r["hi"] / r["lo"])
        u = u if side > 0 else 1 - u
        pts = float(np.interp(u, [0, .31, .5, .69, 1], [3, 2, 0, -1, -2]))
        if pts > 0: pts *= cfg["touch_decay"] ** max(touched - 1, 0)
        where = ("at the range " + ("low" if side > 0 else "high") if u < .08 else "at 0.31" if side > 0 and abs(u - .31) < .05
                 else "at 0.69" if abs(u - .31) < .05 else "good side of the range" if u < .42 else "mid-range" if u < .58 else "wrong side of the range")
        return pts, where + (f", touched {touched}x" if pts > 0 and touched > 1 else "")
    if f:
        P, Q = f["P"]["p"], f["Q"]["p"]
        q = np.log(x / P) / np.log(Q / P)
        fade = -1 if f["P"]["t"] == "L" else 1
        if side == fade:
            near = [(abs(q - k), k) for k in FIBS]
            d, k = min(near)
            if d <= .05: return (2.5 if k <= .5 else 1.5), f"at {k:g} of the last leg"
        elif q <= .15: return 1.5, "next to the new swing " + ("low" if side > 0 else "high")
    return 0., None


def side_score(x, side, ctx, momentum=True):
    """0-10 for acting at price x on this side, with the reasons."""
    cfg, W, a = ctx["cfg"], ctx["cfg"]["weights"], ctx["a"]
    tol, why = cfg["zone_atr"] * a, []
    r, f, b = ctx["range"], ctx["forming"], ctx["broken"]
    touched = 0
    if r:
        u = np.log(x / r["lo"]) / np.log(r["hi"] / r["lo"]); u = u if side > 0 else 1 - u
        lv = 0 if u < .16 else .31
        touched = touches(ctx["d1"], px(r["lo"], r["hi"], lv if side > 0 else 1 - lv), r["second_i"] + 1, cfg["touch_atr"] * a)
    pts, where = location(x, side, r, f, touched, cfg)
    if where: why.append([where[0].upper() + where[1:], round(pts, 1)])
    # levels price is standing on count for you; ones in the way count against
    good, bad = {}, {}
    for L in ctx["levels"]:
        if L["group"] not in W: continue
        s = _at(x, L, a, tol, ctx["mean5"])
        if s == side: good.setdefault(L["group"], []).append(L["label"])
        elif s == -side and L["group"] not in MAGNETS: bad.setdefault(L["group"], []).append(L["label"])
        elif not s and L["group"] not in MAGNETS:
            gap = side * ((L["lo"] if side > 0 else L["hi"]) - x)
            if 0 < gap <= cfg["obstacle_atr"] * a and L["side"] != side: bad.setdefault(L["group"], []).append(L["label"])
    for g, n in good.items(): why.append([("Holding " if side > 0 else "Capped by ") + " + ".join(dict.fromkeys(n)), W[g]])
    if bad:
        names = [q for n in bad.values() for q in dict.fromkeys(n)]
        cost = max(-cfg["obstacle_cap"], -cfg["obstacle_share"] * sum(W[g] for g in bad))
        why.append([("Blocked above by " if side > 0 else "Blocked below by ") + ", ".join(names[:3]) + (f" +{len(names) - 3}" if len(names) > 3 else ""), round(cost, 1)])
    for k, g in ctx["forks"].items():
        if g["state"]["broke"]:
            ok = g["state"]["broke"] == side
            why.append([f"Broke {'up' if g['state']['broke'] > 0 else 'down'} out of the {k} fork", W["fork break"] if ok else -W["fork break"] / 2])
    if b and not r:
        ok = b["brk_dir"] == side
        v = round((3 if ok else -1.5) * b["conf"] / 100, 1)
        if v: why.append([f"Range broke {'up' if b['brk_dir'] > 0 else 'down'}, confidence {b['conf']}", v])
    if momentum:
        for nm, v in ctx["signals"].items():
            if v == side: why.append([nm + (" turning up" if v > 0 else " turning down") if "div" not in nm else nm, W[nm]])
        for nm, v in ctx["osc"].items():               # stretched but not turned yet: half marks
            if v is not None and ctx["signals"].get(nm) != side and (v < 20 if side > 0 else v > 80):
                why.append([f"{nm} {'oversold' if side > 0 else 'overbought'} at {v:.0f}, not turned yet", W[nm] / 2])
    if ctx["bias"]["side"]:
        k = W["bias"] * abs(ctx["bias"]["score"]) * (1 if ctx["bias"]["side"] == side else -cfg["against_bias"])
        why.append([f"{'With' if k > 0 else 'Against'} the higher timeframes", round(k, 1)])
    if ctx["risk"] and r: why.append([ctx["risk"], W["time risk"]])
    return round(min(10., max(0., sum(v for _, v in why))), 1), why


def verdict(ctx, price):
    """Long, short or - unless one side reaches `trade_min` - no trade."""
    L, S = (side_score(price, s, ctx) for s in (1, -1))
    best = max(L[0], S[0])
    lean = 0 if abs(L[0] - S[0]) < 1 else 1 if L[0] > S[0] else -1
    side = 0 if best < ctx["cfg"]["trade_min"] or not lean else lean
    return dict(side=side, lean=lean, score=best, long=L[0], short=S[0], why_long=L[1], why_short=S[1])


def place(p, ctx, price):
    """A resting plan: how far away it is, and what it scores when price gets there."""
    cfg, a, s = ctx["cfg"], ctx["a"], p["side"]
    d = s * (price - p["entry"]) / a                   # ATRs still to travel
    dead = s * (price - p["sl"]) <= 0
    p["dist"] = round(d, 2)
    p["state"] = ("dead" if dead else "at" if abs(d) <= cfg["at_atr"] else "passed" if d < 0
                  else "near" if d <= cfg["near_atr"] else "wait")
    p["with_bias"] = ctx["bias"]["side"] == s
    # an oscillator reading today says nothing about one days from now
    p["score"], p["why"] = side_score(p["entry"], s, dict(ctx, mean5=p["entry"] + s * a), momentum=p["state"] in ("at", "near"))
    return p


def span_stats(R, d1, age, x=None):
    """How long this asset's finished ranges lasted, in days, first extreme to break."""
    t = d1.datetime
    x = x or [(t.iloc[r["end_i"]] - t.iloc[r["start_i"]]).days for r in R["ranges"] if r["end_i"] is not None and r["brk_i"] is not None]
    if not x: return None
    return dict(n=len(x), mean=round(float(np.mean(x))), lo=round(float(np.percentile(x, 25))), hi=round(float(np.percentile(x, 75))),
                longer=None if age is None else sum(v > age for v in x))


# ---------- everything for one asset ----------
def assess(sym, d1, w1, h4, bounce, cfg, today=None, own=None):
    today = today or dt.datetime.now(dt.timezone.utc).date()
    d1 = d1.reset_index(drop=True)
    R = rg.run(d1, bounce, **cfg["engine"])
    if own: R.update(active=own["active"], ranges=own["ranges"], **({"forming": None} if own["active"] else {}))      # BTC and ETH: the user's living range
    a, n = float(R["atr"][-1]), len(d1)
    price = float(h4.close.iloc[-1]) if h4 is not None and len(h4) else float(d1.close.iloc[-1])
    bias = macro_bias(d1, h4, today)
    mpiv, swing = macro_swing(d1, float(np.median(bounce[-250:])), cfg)
    levels, leg = level_book(d1, w1, h4, a, cfg, today, [q for q in R["pivots"] if q["i"] < n - 1], swing)
    r, f, b = R["active"], R["forming"], R["broken"]
    status = r["status"] if r else "FORMING" if f else "BROKEN" if b else "TREND"
    if status == "FORMING":                            # a bounce that ran past max_retr is a new trend
        prog = abs(price - f["P"]["p"]) / abs(f["Q"]["p"] - f["P"]["p"])
        if prog > 1: status = "TREND"

    # pitchforks: same rule at two sizes, last three confirmed pivots
    forks, median = {}, None
    for k, piv in (("range", R["pivots"]), ("macro", mpiv)):
        pts = pf.last_three(piv, n)
        g = pf.choose(d1, pts, a) if pts else None
        if not g or (k == "macro" and forks.get("range", {}).get("pts") == g["pts"]): continue
        g["state"] = pf.state(g, d1, a); forks[k] = g
        for ln, y in g["state"]["now"].items():
            levels.append(dict(group="pitchfork", label=f"{k} fork " + dict(uq="upper quarter", lq="lower quarter").get(ln, ln), lo=y, hi=y, side=0))
        y = g["state"]["now"]["median"]
        if r and median is None and r["lo"] < y < r["hi"]: median = y

    sig, series = {}, {}
    for nm, fn in (("RSI", osc.rsi), ("DSS", osc.dss), ("Ehlers stoch", osc.ehlers_stoch)):
        series[nm] = fn(d1)
        if nm != "RSI":
            sig[f"{nm} D"] = osc.turning(series[nm])
            if h4 is not None and len(h4) > 80: sig[f"{nm} 4H"] = osc.turning(fn(h4))
    sig["RSI div D"] = osc.rsi_divergence(d1, series["RSI"])

    kept = b if b and not r and not f else None        # a break nobody has settled: the range stays on the chart to judge it against
    if kept and kept.get("by_freak"): status = "TESTING"
    age = (d1.datetime.iloc[-1] - d1.datetime.iloc[(r or kept)["start_i"]]).days if r or kept else None
    cyc, risk = cfg["time_cycle"].get(sym), None
    if r and cyc and age >= cyc - cfg["time_window"]:
        m = max(1, round(age / cyc)) * cyc
        if abs(age - m) <= cfg["time_window"]: risk = f"day {age}: {m}-day time line, break risk"

    plans, reached = [], None
    if r: plans += range_plans(r, d1, a, median, cfg)
    elif status == "FORMING":
        p, reached = forming_plans(f, d1, a, cfg); plans += p
    if b and not r: plans += break_plans(b, a, cfg)
    ctx = dict(cfg=cfg, a=a, d1=d1, range=r, forming=f if status == "FORMING" else None, broken=b, levels=levels,
               forks=forks, signals=sig, bias=bias, risk=risk,
               osc={k + " D": float(series[k][-1]) for k in ("DSS", "Ehlers stoch") if np.isfinite(series[k][-1])}, mean5=float(d1.close.tail(5).mean()))
    call = verdict(ctx, price)
    plans = [place(p, ctx, price) for p in plans if p]
    # the turn: level reached in the last 3 daily bars and the last bar closed
    # back in the trade's direction. Blind first-touch entries lose (see
    # backtest_ranges.py); waiting for this recovers most of that.
    o3, h3, l3, c3 = (d1[k].values[-4:] for k in ("open", "high", "low", "close"))
    for p in plans:
        t, s = cfg["at_atr"] * a, p["side"]
        hit = l3[-3:].min() <= p["entry"] + t if s > 0 else h3[-3:].max() >= p["entry"] - t
        p["turned"] = bool(p["state"] in ("at", "near") and hit and s * (c3[-1] - o3[-1]) > 0
                           and s * (c3[-1] - c3[-2]) > 0)
    order = {"at": 0, "near": 1, "wait": 2, "passed": 3, "dead": 4}
    plans.sort(key=lambda p: (order[p["state"]], abs(p["dist"])))
    return dict(kept=bool(kept), symbol=sym, price=price, atr=a, status=status, bias=bias, levels=levels, macro=leg, swing=swing, verdict=call, spans=span_stats(R, d1, age, own and own["spans"]),
                forks=forks, plans=plans, signals=sig, series=series, age=age, risk=risk, reached=reached,
                engine=R, d1=d1, bounce=float(bounce[-1]))
