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


def level_book(d1, w1, h4, a, cfg, today):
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
            add("macro fib", f"macro {f:g}", leg[1] - f * (leg[1] - leg[0]))
    y = d1[d1.datetime.dt.year == today.year]
    if len(y) and y.volume.sum() > 0:
        add("yvwap", f"{today.year} VWAP", ((y.high + y.low + y.close) / 3 * y.volume).sum() / y.volume.sum())
    for rule, nm, grp, keep in (("W-SUN", "W open", "weekly open", 26), ("M", "M open", "monthly open", 24)):
        p = _periods(d1, rule, today)[0]
        for k, o in p.open.tail(keep).items():
            after = d1[d1.datetime.dt.date > d1.datetime[d1.datetime >= k.start_time].iloc[0].date()]
            if not ((after.low <= o) & (after.high >= o)).any():        # tagged = out of play
                add(grp, f"{nm} {k.start_time:%d %b}" if rule != "M" else f"{nm} {k.start_time:%b %y}", o)
    for df, nm, grp in ((d1, "D noodle", "noodle D"), (h4, "4H noodle", "noodle 4H")):
        if df is not None and len(df) > 60:
            n = nd_.money_noodle(df)
            add(grp, nm, n["lower"].iloc[-1], n["upper"].iloc[-1])
    for z in zn.order_blocks(d1):
        add("order block", f"{'bull' if z['side'] > 0 else 'bear'} OB ({z['rule']})", z["lo"], z["hi"], z["side"], z["i"])
    for z in zn.fvgs(d1):
        add("fvg", f"{'bull' if z['side'] > 0 else 'bear'} FVG", z["lo"], z["hi"], z["side"], z["i"])
    return L, leg


def touches(df, p, start, tol):
    """Separate visits to a price since bar `start` (must leave for 3 bars)."""
    hit = np.nonzero((df.low.values[start:] <= p + tol) & (df.high.values[start:] >= p - tol))[0]
    return int(1 + (np.diff(hit) > 3).sum()) if len(hit) else 0


# ---------- 3. plans ----------
def _plan(system, name, side, entry, sl, tps, base, touched=0):
    risk = side * (entry - sl)
    return dict(system=system, name=name, side=side, entry=entry, sl=sl, base=base, touches=touched,
                tps=[dict(label=t, p=p, rr=round(side * (p - entry) / risk, 2))
                     for t, p in tps if side * (p - entry) > 0]) if risk > 0 else None


def range_plans(r, d1, a, median, cfg):
    lo, hi, H = r["lo"], r["hi"], r["hi"] - r["lo"]
    pad, tol = cfg["stop_atr"] * a, cfg["touch_atr"] * a
    mid = ("range 0.5", lo + .5 * H)
    out = []
    for nm, f, side, base in (("range low", 0, 1, 3.0), ("0.31", .31, 1, 2.0),
                              ("0.69", .69, -1, 2.0), ("range high", 1, -1, 3.0)):
        e = lo + f * H
        sl = lo - pad if side > 0 else hi + pad
        first = mid
        if median and lo < median < hi and side * (median - e) > .1 * H: first = ("fork median", median)
        far = ("0.69", lo + .69 * H) if side > 0 else ("0.31", lo + .31 * H)
        edge = ("range high", hi) if side > 0 else ("range low", lo)
        tps = sorted([first, far, edge], key=lambda t: side * t[1])
        out.append(_plan("range", nm, side, e, sl, tps, base, touches(d1, e, r["second_i"] + 1, tol)))
    return out


def forming_plans(f, d1, a, cfg):
    """Leg just reversed: fade the reaction at the retracement levels."""
    P, Q = f["P"]["p"], f["Q"]["p"]
    side = -1 if f["P"]["t"] == "L" else 1            # bounce off a low is sold
    seg = d1.iloc[f["P"]["i"]:]
    reached = abs((seg.high.max() if side < 0 else seg.low.min()) - P) / abs(Q - P)
    pad, out = cfg["stop_atr"] * a, []
    for fib, base in zip(FIBS, (2.5, 2.5, 1.5, 1.5)):
        if reached > fib + .06: continue              # already gone through
        e = P + fib * (Q - P)
        stop = P + (.69 if fib <= .5 else 1.0) * (Q - P) - side * pad
        out.append(_plan("forming", f"leg {fib:g}", side, e, stop,
                         [("half way back", P + fib / 2 * (Q - P)), ("leg extreme", P)], base))
    return out, reached


def break_plans(r, a, cfg):
    """User's break rule: a daily close beyond the edge, one retest allowed. The
    plan is that retest; once it has been used there is no second one. Stop 0.31
    of the box back inside, one box height as the target."""
    if r["retests"] > 1 or (r["retests"] == 1 and not r["attached"]): return []
    s, H = r["brk_dir"], r["hi"] - r["lo"]
    e = r["hi"] if s > 0 else r["lo"]
    return [_plan("break", "retest of broken " + ("high" if s > 0 else "low"), s, e, e - s * .31 * H,
                  [("half box", e + s * .5 * H), ("full box", e + s * H)], round(3 * r["conf"] / 100, 2))]


def score(p, levels, signals, bias, price, a, H, time_risk, cfg):
    W, why = cfg["weights"], []
    tol, s = max(cfg["zone_atr"] * a, .03 * H), p["side"]
    pts = p["base"] * cfg["touch_decay"] ** max(p["touches"] - 1, 0)
    why.append([f"{p['name']}" + (f", touched {p['touches']}x" if p["touches"] > 1 else ""), round(pts, 1)])
    seen = {}
    for x in levels:
        if x["side"] in (0, s) and x["lo"] - tol <= p["entry"] <= x["hi"] + tol and x["group"] in W:
            seen.setdefault(x["group"], []).append(x["label"])
    for g, labels in seen.items(): why.append([" + ".join(dict.fromkeys(labels)), W[g]])
    if p["tps"]:
        a_, b_ = sorted((p["entry"], p["tps"][-1]["p"]))
        mag = [x["label"] for x in levels if x["group"] in ("fvg", "weekly open", "monthly open")
               and a_ + tol < (x["lo"] + x["hi"]) / 2 < b_]
        if mag: why.append([f"{len(mag)} magnet{'s' * (len(mag) > 1)} on the way to target", W["magnet"]])
    for nm, v in signals.items():
        if v == s: why.append([nm + (" turning up" if v > 0 else " turning down") if "div" not in nm else nm, W[nm]])
    if bias["side"]:
        k = W["bias"] * abs(bias["score"]) * (1 if bias["side"] == s else -1)
        why.append([f"{'with' if k > 0 else 'AGAINST'} macro bias", round(k, 1)])
    if time_risk and p["system"] == "range": why.append([time_risk, W["time risk"]])
    d = s * (price - p["entry"]) / a                   # ATRs still to travel
    p["dist"] = round(d, 2)
    dead = s * (price - p["sl"]) <= 0
    p["state"] = ("dead" if dead else "at" if abs(d) <= cfg["at_atr"] else "passed" if d < 0
                  else "near" if d <= cfg["near_atr"] else "wait")
    p["with_bias"] = bias["side"] == s
    p["why"], p["score"] = why, round(sum(x[1] for x in why), 1)
    return p


# ---------- everything for one asset ----------
def assess(sym, d1, w1, h4, bounce, cfg, today=None):
    today = today or dt.datetime.now(dt.timezone.utc).date()
    d1 = d1.reset_index(drop=True)
    R = rg.run(d1, bounce, **cfg["engine"])
    a, n = float(R["atr"][-1]), len(d1)
    price = float(h4.close.iloc[-1]) if h4 is not None and len(h4) else float(d1.close.iloc[-1])
    bias = macro_bias(d1, h4, today)
    levels, leg = level_book(d1, w1, h4, a, cfg, today)
    r, f, b = R["active"], R["forming"], R["broken"]
    status = r["status"] if r else "FORMING" if f else "BROKEN" if b else "TREND"
    if status == "FORMING":                            # a bounce that ran past max_retr is a new trend
        prog = abs(price - f["P"]["p"]) / abs(f["Q"]["p"] - f["P"]["p"])
        if prog > 1: status = "TREND"

    # pitchforks: the range's own, and the macro one ending at its first extreme
    forks, median = {}, None
    if r:
        e = sorted([(r["lo_i"], r["lo"], "L"), (r["hi_i"], r["hi"], "H")])
        q = pf.major(d1, e[1][2], e[0][0])
        if q: forks["range"] = pf.choose(d1, (q, e[0][:2], e[1][:2]), a)
        m1 = pf.major(d1, "H" if e[0][2] == "L" else "L", e[0][0])
        m0 = pf.major(d1, e[0][2], m1[0]) if m1 else None
        if m0: forks["macro"] = pf.choose(d1, (m0, m1, e[0][:2]), a)
        for k, g in list(forks.items()):
            if not g: del forks[k]; continue
            y = pf.at(g, "median", n - 1)
            g["now"] = {ln: pf.at(g, ln, n - 1) for ln in pf.LINES}
            for ln, y_ in g["now"].items():
                levels.append(dict(group="pitchfork", label=f"{k} fork {ln}", lo=y_, hi=y_, side=0))
            if median is None and r["lo"] < y < r["hi"]: median = y

    sig, series = {}, {}
    for nm, fn in (("RSI", osc.rsi), ("DSS", osc.dss), ("Ehlers stoch", osc.ehlers_stoch)):
        series[nm] = fn(d1)
        if nm != "RSI":
            sig[f"{nm} D"] = osc.turning(series[nm])
            if h4 is not None and len(h4) > 80: sig[f"{nm} 4H"] = osc.turning(fn(h4))
    sig["RSI div D"] = osc.rsi_divergence(d1, series["RSI"])

    age = (d1.datetime.iloc[-1] - d1.datetime.iloc[r["start_i"]]).days if r else None
    cyc, risk = cfg["time_cycle"].get(sym), None
    if r and cyc and age >= cyc - cfg["time_window"]:
        m = max(1, round(age / cyc)) * cyc
        if abs(age - m) <= cfg["time_window"]: risk = f"day {age}: {m}-day time line, break risk"

    plans, reached = [], None
    if r: plans += range_plans(r, d1, a, median, cfg)
    elif status == "FORMING":
        p, reached = forming_plans(f, d1, a, cfg); plans += p
    if b and not r: plans += break_plans(b, a, cfg)
    H = (r["hi"] - r["lo"]) if r else abs(f["P"]["p"] - f["Q"]["p"]) if f else 5 * a
    plans = [score(p, levels, sig, bias, price, a, H, risk, cfg) for p in plans if p]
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
    return dict(symbol=sym, price=price, atr=a, status=status, bias=bias, levels=levels, macro=leg,
                forks=forks, plans=plans, signals=sig, series=series, age=age, risk=risk, reached=reached,
                engine=R, d1=d1, bounce=float(bounce[-1]))
