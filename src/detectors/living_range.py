"""The user's range: one object that lives for months and is adjusted as it matures (2026-12-29).

  start    the first pivot after the last break; the other edge is the furthest price since
  wicks    beyond an edge are deviations and move nothing
  closes   beyond an edge are a break attempt. Back inside = failed, and the edge moves to
           the furthest daily CLOSE. Held (a quarter of the range beyond, or 21 days) = broken
  early    until price has crossed back to the first pivot's side; a new extreme just extends
           the swing. After a long drive that only bounces, the range starts at the end of the
           drive (59.1k, June 2026), unless price comes all the way back (73.8k, March 2024). 1 is always the range high and 0 the range low; fibs are log scale.
Everything at day i uses days 0..i only."""
import numpy as np

FIBS = (0., .31, .5, .69, .75, 1.)
HOLD_BEYOND, HOLD_DAYS = .25, 21


def fib(lo, hi, f): return lo * (hi / lo) ** f
def pos(lo, hi, p): return np.log(p / lo) / np.log(hi / lo)


def swings(h, l, a, b, k):
    """Swing highs and lows of size k inside days a..b: [(i, price, +1 / -1)], last one unconfirmed and left out."""
    out, d, ext, ei = [], 0, None, a; hh, ll, hi_, li_ = h[a], l[a], a, a
    for i in range(a, b + 1):
        if d == 0:
            if h[i] > hh: hh, hi_ = h[i], i
            if l[i] < ll: ll, li_ = l[i], i
            if hi_ < i and l[i] < hh * (1 - k): out.append((hi_, hh, 1)); d, ext, ei = -1, l[i], i
            elif li_ < i and h[i] > ll * (1 + k): out.append((li_, ll, -1)); d, ext, ei = 1, h[i], i
        elif d > 0:
            if h[i] > ext: ext, ei = h[i], i
            elif l[i] < ext * (1 - k): out.append((ei, ext, 1)); d, ext, ei = -1, l[i], i
        else:
            if l[i] < ext: ext, ei = l[i], i
            elif h[i] > ext * (1 + k): out.append((ei, ext, -1)); d, ext, ei = 1, h[i], i
    return out


def _new(i, start, first, lo, hi, far): return dict(start=start, first=first, lo=lo, hi=hi, phase="early", far_i=far, back=None, back_i=None, out=0, out_i=None, ext_close=None, moves=[], born=i, est=None, sw=None, shape=0, lines=None)


def _step(r, i, h, l, c, b):
    """Move one range on by a day. Returns +1 / -1 if it broke, else 0."""
    f = r["first"]
    if r["phase"] == "early":
        q = "lo" if f > 0 else "hi"; x, y = (l[i], h[i]) if f > 0 else (h[i], l[i])
        beyond = (c[i] < r["lo"]) if f > 0 else (c[i] > r["hi"])
        if beyond or (r["back"] is None and -f * (x - r[q]) > 0):
            if beyond and r["back"] is not None and abs(np.log(r["back"] / r[q])) >= np.log(1 + b):       # a full swing back, then a new extreme: the drive stepped on
                r["start"], r["hi" if f > 0 else "lo"] = r["back_i"], r["back"]
            z = r["far_i"]; k = z + int(l[z:i + 1].argmin() if f > 0 else h[z:i + 1].argmax()); r[q], r["far_i"], r["back"] = (l[k] if f > 0 else h[k]), k, None
        else:
            if r["back"] is None or f * (y - r["back"]) > 0: r["back"], r["back_i"] = y, i
            u = pos(r["lo"], r["hi"], r["back"])
            if u >= .8 if f > 0 else u <= .2: r["phase"], r["est"] = "established", i
    lo, hi = r["lo"], r["hi"]; W = np.log(hi / lo); elo, ehi = lo, hi
    if r["phase"] == "established":
        r["sw"] = swings(h, l, r["start"], i, max(.4 * b, .15 * W)); r["shape"], r["lines"] = channel(r["sw"], lo, hi, i)
        if r["shape"] > 0: elo = max(lo, np.exp(r["lines"][0]))                    # a rising range breaks when it loses its rising support
        if r["shape"] < 0: ehi = min(hi, np.exp(r["lines"][1]))
    s = 1 if c[i] > ehi else -1 if c[i] < elo else 0
    if s and (r["phase"] == "established" or s == f):
        if r["out"] != s: r["out"], r["out_i"], r["ext_close"] = s, i, c[i]
        r["ext_close"] = max(r["ext_close"], c[i]) if s > 0 else min(r["ext_close"], c[i])
        if s * np.log(c[i] / (ehi if s > 0 else elo)) > HOLD_BEYOND * W or i - r["out_i"] >= HOLD_DAYS: return s
    elif r["out"]:
        k = "hi" if r["out"] > 0 else "lo"
        if r["out"] * (r["ext_close"] - r[k]) > 0: r["moves"].append((i, k, r[k], r["ext_close"])); r[k] = r["ext_close"]
        r["out"] = 0
    return 0


def run(o, h, l, c, bounce):
    """-> (per-day state or None, finished + live ranges). The big range and, while it is only a drive
    that has bounced, the local range at the end of that drive are both tracked; `state` is the local
    one until price comes all the way back (then the big one) or the local one is established (then it takes over)."""
    n = len(c); days, done = [None] * n, []; d, ext, ei = 0, None, 0; r = loc = None; hi0, lo0, hi0i, lo0i = h[0], l[0], 0, 0; into = 0
    def close(x, s, i): x.update(end=x["out_i"], dir=s, conf=i, into=into); done.append(x)
    for i in range(n):
        b = bounce[i]
        if r is None:
            if d == 0:
                if h[i] > hi0: hi0, hi0i = h[i], i
                if l[i] < lo0: lo0, lo0i = l[i], i
                if hi0i < i and l[i] <= hi0 * (1 - b): d, ext, ei = 1, hi0, hi0i
                elif lo0i < i and h[i] >= lo0 * (1 + b): d, ext, ei = -1, lo0, lo0i
                else: continue
            else:
                x = h[i] if d > 0 else l[i]
                if d * (x - ext) > 0: ext, ei = x, i
            if i <= ei: continue
            far = ei + 1 + int(l[ei + 1:i + 1].argmin() if d > 0 else h[ei + 1:i + 1].argmax()); away = l[far] if d > 0 else h[far]
            if away > ext * (1 - b) if d > 0 else away < ext * (1 + b): continue
            r = _new(i, ei, d, away if d > 0 else ext, ext if d > 0 else away, far); into = d
        else:
            s = _step(r, i, h, l, c, b); f = r["first"]
            if s:
                close(r, s, i); k = r["out_i"]; ei = k + int(h[k:i + 1].argmax() if s > 0 else l[k:i + 1].argmin()); ext = h[ei] if s > 0 else l[ei]; d, r, loc = s, None, None; continue
            if r["phase"] == "established": loc = None
            elif loc is not None:
                if _step(loc, i, h, l, c, b): loc = None
                elif loc["phase"] == "established": r, loc, into = loc, None, -loc["first"] * -1
            elif np.log(r["hi"] / r["lo"]) >= 2.5 * np.log(1 + b) and r["back"] is not None and abs(np.log(r["back"] / r["lo" if f > 0 else "hi"])) >= np.log(1 + b):
                loc = _new(i, r["far_i"], -f, r["lo"] if f > 0 else r["back"], r["back"] if f > 0 else r["hi"], r["back_i"])
        z = loc or r
        days[i] = dict(id=(len(done), z["start"]), start=z["start"], lo=z["lo"], hi=z["hi"], phase=z["phase"], out=z["out"], out_i=z["out_i"], age=i - z["start"], first=z["first"], moved=len(z["moves"]), shape=z["shape"], lines=z["lines"], local=loc is not None)
    if r: done.append(r)
    return days, done


def channel(sw, lo, hi, i):
    """Slope of the swing highs and lows. (+1 rising, -1 falling, 0 flat; (support, resistance, slope) in log price at day i)"""
    W, L = np.log(hi / lo), []
    for t in (-1, 1):
        q = np.array([(a, np.log(p)) for a, p, k in sw if k == t])
        if len(q) < 2 or q[-1, 0] - q[0, 0] < 14: return 0, None
        L.append(np.polyfit(q[:, 0], q[:, 1], 1))
    g = [z[0] * 30 / W for z in L]; sh = 1 if min(g) > .1 else -1 if max(g) < -.1 else 0; m = (L[0][0] + L[1][0]) / 2
    pts = [(np.log(p) - m * a, k) for a, p, k in sw]                       # parallel lines through the outermost swings
    return sh, (min(v for v, k in pts if k < 0) + m * i, max(v for v, k in pts if k > 0) + m * i, m)
