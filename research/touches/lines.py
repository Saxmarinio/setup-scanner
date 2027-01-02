"""The user's failed-auction idea (2027-01-01), on real lines.   py research/touches/lines.py [rebuilt histories]

Line       separate swing highs (lows for support) that turned at the same price, within TOL of a normal day's range,
           with a pullback of at least SW normal days between touches and no daily close through it. Two touches make a line.
Failure A  touch number N has turned away: price is SW normal days off the line again.
Failure B  price CLOSED through a line that had N touches, then closed back inside within 5 days (a failed auction).
Full turn  price reaches the far side (the lowest low since the first touch) before a daily close through the line
           (B: through the furthest high of the failed break).
Luck       distance only: being nearer the far side makes reaching it likelier, so each event is compared with
           up / (up + down) in log distance, and the whole thing is repeated on rebuilt histories (shuffled blocks of about 10 days).
Written down before running: full turns beyond luck should RISE with N, and be clearly above luck at 4 or more touches.
Result of the first 24 rebuilt histories: no rise with N, but failure B leaned the user's way (34% against 25% by distance).
Written down before the second set (FRESH, never looked at): failure B, any number of touches, turns fully more often than
distance and than rebuilt histories; and more so after 3+ touches than after 2.
Definition repaired before the fresh set was read: drawing the events showed lines joining highs seven years apart. Now a
line goes stale GAP days after its last touch, the far side may be at most TALL normal days away, and overlapping lines that
fail on the same day count once (the one with most touches).
Written down before the third set (THIRD, never looked at; one look): only two claims, both seen on FRESH but not on the first
six markets. (1) A after 4+ touches and (2) B after 3+ touches turn fully more often than on rebuilt histories."""
import pickle, sys, time, warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
NAMES = ("BTC", "ETH", "S&P 500", "NASDAQ", "GOLD", "OIL"); TOL, SW, WAIT, GAP, TALL = .5, 2.5, 250, 60, 20

FRESH = "IWM TLT SLV UNG CPER EEM FXI XLE XLF XLU SMH DBA GDX VNQ HYG UUP FXE FXY".split()
THIRD = "EWJ EWZ EWG EWU EWA EWC EWY EWT EWW INDA XLV XLP XLI XLB XLY IBB KRE XHB CORN WEAT SOYB PALL PPLT FXB FXA LQD EMB TIP KWEB URA".split()
def fetch(names, f):
    import yfinance as yf
    o = {}
    for k in names: o[k] = yf.Ticker(k).history(period="max", auto_adjust=False)[["Open", "High", "Low", "Close"]].dropna().tz_localize(None)
    pickle.dump(o, open(f, "wb"))
def load_fresh(w):
    if w == "4h":                                                                   # BTC and ETH on 4H candles, same dates
        o = pickle.load(open("data/regime.pkl", "rb")); q = [o[k]["q"].drop_duplicates("datetime").set_index("datetime")[["open", "high", "low", "close"]] for k in ("BTC", "ETH")]; ix = q[0].index.intersection(q[1].index)
        return {k: np.log(x.loc[ix].values.astype(float)) for k, x in zip(("BTC", "ETH"), q)}
    o = pickle.load(open(f"data/touches_{w}.pkl", "rb")); days = sorted(set.intersection(*[set(d.index.normalize()) for d in o.values()]))      # same days for all, so one shuffle keeps them moving together
    out = {}
    for k, d in o.items():
        d = d.set_axis(d.index.normalize()); d = d[~d.index.duplicated()]; x = d.loc[days].values.astype(float); x[:, 1] = x.max(1); x[:, 2] = x.min(1); out[k] = np.log(x)
    return out

def load():
    o = {}
    for f in ("data/regime.pkl", "data/regime_rep.pkl"): o.update(pickle.load(open(f, "rb")))
    return {k: np.log(o[k]["d"][["open", "high", "low", "close"]].values.astype(float)) for k in NAMES}

def swings(h, l, a, sw):
    """(day, price, +1/-1, day it was known), pullback sized in normal days' ranges"""
    out, d, e, ei = [], 1, h[0], 0
    for i in range(1, len(h)):
        k = sw * a[i]
        if d > 0:
            if h[i] > e: e, ei = h[i], i
            elif l[i] < e - k: out.append((ei, e, 1, i)); d, e, ei = -1, l[i], i
        else:
            if l[i] < e: e, ei = l[i], i
            elif h[i] > e + k: out.append((ei, e, -1, i)); d, e, ei = 1, h[i], i
    return out

def race(h, l, c, i, floor, stop):
    """1 reached the far side first, 0 closed through first, None neither within WAIT days"""
    j = slice(i + 1, i + 1 + WAIT); a, b = l[j] <= floor, c[j] > stop; x, y = (int(z.argmax()) if z.any() else 9999 for z in (a, b))
    return None if min(x, y) == 9999 else float(x < y)

def events(X, tol=TOL, sw=SW, gap=GAP, lead=0):
    """-> rows (kind 0 A / 1 B, touches, full turn, luck, poked, side, day, first touch, line, floor)"""
    R = []; o, h, l, c = X.T; pc = np.r_[c[0], c[:-1]]; a = pd.Series(np.maximum(h, pc) - np.minimum(l, pc)).rolling(60, min_periods=20).median().bfill().values
    for s in (1, -1):
        H, L, C = (h, l, c) if s > 0 else (-l, -h, -c); T = [(i, p, k) for i, p, d, k in swings(H, L, a, sw) if d > 0]; used = set()
        for q, (i0, p0, k0) in enumerate(T):
            if q in used or (lead and H[max(0, i0 - lead):i0].max(initial=-np.inf) > p0): continue      # a line starts at the outermost swing
            tt, n, last = [p0], 1, k0
            for m in range(q + 1, len(T)):
                i, p, k = T[m]; y = np.mean(tt); w = tol * a[i]; stale = i - last > gap
                br = np.where(C[last:i + 1] > y + w)[0]                              # closed through before this swing topped out
                if stale and not (len(br) and br[0] <= gap): break
                if len(br):
                    j = last + int(br[0])
                    if n >= 2:
                        back = np.where(C[j + 1:j + 6] < y)[0]
                        if len(back):
                            z = j + 1 + int(back[0]); fl, top = L[i0:z + 1].min(), H[j:z + 1].max(); up, dn = top - C[z], C[z] - fl
                            if 2 * a[z] < dn < TALL * a[z] and up > 0:
                                r = race(H, L, C, z, fl, top)
                                if r is not None: R.append((1, n, r, up / (up + dn), 1, s, z, i0, y, fl))
                    break
                if abs(p - y) <= w:
                    if C[i:k + 1].max() > y + w: break
                    used.add(m); poke = p > max(tt); tt.append(p); n += 1; last = k; y = np.mean(tt); fl = L[i0:k + 1].min(); up, dn = y + w - C[k], C[k] - fl
                    if a[k] < dn < TALL * a[k] and up > 0:
                        r = race(H, L, C, k, fl, y + w)
                        if r is not None: R.append((0, n, r, up / (up + dn), float(poke), s, k, i0, y, fl))
    best = {}
    for e in R:
        k = (e[0], e[5], e[6])
        if k not in best or e[1] > best[k][1]: best[k] = e
    return np.array(list(best.values()), float).reshape(-1, 10)

CELLS = [("A", "2 touches", lambda e: (e[:, 0] == 0) & (e[:, 1] == 2)), ("A", "3 touches", lambda e: (e[:, 0] == 0) & (e[:, 1] == 3)), ("A", "4+ touches", lambda e: (e[:, 0] == 0) & (e[:, 1] >= 4)),
         ("B", "any", lambda e: e[:, 0] == 1), ("B", "2 touches", lambda e: (e[:, 0] == 1) & (e[:, 1] == 2)), ("B", "3+ touches", lambda e: (e[:, 0] == 1) & (e[:, 1] >= 3)), ("A", "3+, poked", lambda e: (e[:, 0] == 0) & (e[:, 1] >= 3) & (e[:, 4] == 1))]
def table(E): return np.array([(f(E).sum(), E[f(E), 2].mean() if f(E).any() else np.nan, E[f(E), 3].mean() if f(E).any() else np.nan) for _, _, f in CELLS])

def boot(n, rng, b):
    new = rng.random(n) < 1 / b; new[0] = True; st = rng.integers(0, n, n); ix = np.empty(n, int)
    for t in range(n): ix[t] = st[t] if new[t] else (ix[t - 1] + 1) % n
    return ix
def init(b, tol, sw, gap, lead, fresh): global D, B, P, F; B, P, F = b, (tol, sw, gap, lead), fresh; D = {k: (X[1:] - X[:-1, 3:4]) for k, X in (load_fresh(fresh) if fresh else load()).items()}
def one(seed):
    rng = np.random.default_rng(seed); E = []; same = boot(len(next(iter(D.values()))), rng, B) if F else None
    for k, r in D.items(): x = r[same if F else boot(len(r), rng, B)]; E.append(events(x + np.r_[0, np.cumsum(x[:, 3])[:-1]][:, None], *P))
    return table(np.concatenate(E))

def study(N, b=10, tol=TOL, sw=SW, gap=GAP, lead=0, fresh=None):
    X = load_fresh(fresh) if fresh else load(); E = {k: events(x, tol, sw, gap, lead) for k, x in X.items()}; real = table(np.concatenate(list(E.values())))
    with ProcessPoolExecutor(3, initializer=init, initargs=(b, tol, sw, gap, lead, fresh)) as ex: S = np.array(list(ex.map(one, range(N), chunksize=4)))
    return E, real, S
def show(real, S):
    z = []
    for j, (k, n, _) in enumerate(CELLS):
        g, G = real[j, 1] - real[j, 2], S[:, j, 1] - S[:, j, 2]; sd = np.nanstd(G); z.append((g - np.nanmean(G)) / sd)
        print(f"  {k} {n:11s} n={real[j, 0]:4.0f}  full turn {real[j, 1]:4.0%}  by distance {real[j, 2]:4.0%}  gap {g:+5.1%} | rebuilt: n={S[:, j, 0].mean():4.0f} turn {np.nanmean(S[:, j, 1]):4.0%} gap {np.nanmean(G):+5.1%} (5-95% {np.nanpercentile(G, 5):+.1%} to {np.nanpercentile(G, 95):+.1%})  beaten by {np.nanmean(G >= g):4.0%}")
    up = (real[2, 1] - real[2, 2]) - (real[0, 1] - real[0, 2]); U = (S[:, 2, 1] - S[:, 2, 2]) - (S[:, 0, 1] - S[:, 0, 2]); print(f"  A: 4+ minus 2 touches {up:+.1%}; rebuilt {np.nanmean(U):+.1%}, beaten by {np.nanmean(U >= up):.0%}")

if __name__ == "__main__":
    w, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200; t = time.time()
    if w == "fetch": fetch(THIRD, "data/touches_third.pkl"); X = load_fresh("third"); print({k: len(v) for k, v in X.items()}); sys.exit()
    if w == "settings":
        for kw in (dict(), dict(tol=.35), dict(tol=.75), dict(sw=2.), dict(sw=3.5), dict(gap=120), dict(b=20)): E, real, S = study(N, fresh=sys.argv[3], **kw); print(kw); show(real, S)
    elif w == "outer":                                                              # the user's correction: the line starts at the outermost swing of the last 60 days
        E, real, S = study(N, lead=60, fresh=None if sys.argv[3] == "first" else sys.argv[3]); print(sys.argv[3]); show(real, S)
    else:
        E, real, S = study(N, fresh=None if w == "first" else w); pickle.dump((E, real, S), open(f"data/touches_{w}_out.pkl", "wb")); show(real, S); Z = np.concatenate(list(E.values()))
        for nm, e in [("resistance", Z[Z[:, 5] == 1]), ("support", Z[Z[:, 5] == -1])] + [(k, v) for k, v in E.items()]: T = table(e); print(f"  {nm:10s}", "  ".join(f"{k} {n}: {a:.0f}, {b_:.0%} vs {c_:.0%}" for (k, n, _), (a, b_, c_) in zip(CELLS, T) if k == "B"))
    print(round(time.time() - t), "s")
