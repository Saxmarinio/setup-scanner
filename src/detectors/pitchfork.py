"""Andrews pitchfork with the variant chosen the way the user chooses it: start
from modified Schiff, and only move if price is visibly REACTING to another
variant's median / quarter lines more (a reaction = touch, then a close back on
the side it came from; slicing straight through does not count)."""
import numpy as np

LINES = dict(upper=1.0, uq=0.5, median=0.0, lq=-0.5, lower=-1.0)


def geometry(p0, p1, p2, kind):
    (x0, y0), (x1, y1), (x2, y2) = p0, p1, p2
    if kind == "schiff": y0 = (y0 + y1) / 2
    elif kind == "modified schiff": x0, y0 = (x0 + x1) / 2, (y0 + y1) / 2
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    if mx <= x0: return None
    m = (my - y0) / (mx - x0)
    # tines run through P1 and P2: offset is P1's height off the median AT P1,
    # not half of |P1 - P2| (that only holds for a flat fork)
    return dict(kind=kind, x0=x0, y0=y0, m=m, half=abs(y1 - (y0 + m * (x1 - x0))))


def at(g, name, x):
    return g["y0"] + g["m"] * (x - g["x0"]) + LINES[name] * g["half"]


def reactions(g, df, start, atr_now):
    h, l, c = (df[k].values.astype(float) for k in ("high", "low", "close"))
    out = 0
    for nm in ("median", "uq", "lq"):
        last = -9
        for i in range(start + 1, len(c)):
            y = at(g, nm, i)
            if l[i] <= y <= h[i] and i - last > 2:
                was = np.sign(c[i - 1] - at(g, nm, i - 1))
                if was and was == np.sign(c[i] - y) and abs(c[i] - y) > 0.25 * atr_now:
                    out += 1; last = i
    return out


def choose(df, pts, atr_now, margin=2):
    best, counts = None, {}
    for kind in ("modified schiff", "schiff", "andrews"):
        g = geometry(*pts, kind)
        if not g: continue
        counts[kind] = reactions(g, df, int(pts[2][0]), atr_now)
        if best is None or counts[kind] >= counts[best["kind"]] + margin: best = g
    if best: best.update(counts=counts, pts=[[int(x), float(y)] for x, y in pts])
    return best


def last_three(pivots, n):
    """The user's rule (2026-12-29): the third point is the most recent CONFIRMED
    pivot, the other two are the pivots before it. Never the live candle."""
    p = [q for q in pivots if q["i"] < n - 1]
    return [(q["i"], q["p"]) for q in p[-3:]] if len(p) >= 3 else None


def state(g, df, a, look=10):
    """Where price is against the fork, and whether it has just closed out of it."""
    n, c = len(df), df.close.values.astype(float)
    up, dn = (lambda i: c[i] - at(g, "upper", i)), (lambda i: at(g, "lower", i) - c[i])
    first = max(int(g["pts"][2][0]) + 1, n - look)
    out = dict(now={k: at(g, k, n - 1) for k in LINES}, broke=0)
    for s, f in ((1, up), (-1, dn)):
        if f(n - 1) > 0 and any(f(i) <= 0 for i in range(first, n - 1)): out["broke"] = s
    return out
