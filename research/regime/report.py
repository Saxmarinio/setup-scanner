"""Everything PREREG_2027-01-01.md asked for, nothing else.   report.py crypto|rep"""
import pickle, sys; sys.path.insert(0, "research/regime"); import test as t, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
w = sys.argv[1]; t.init(w); J = pickle.load(open(f"data/regime_out_{w}.pkl", "rb")); real, S = J["real"], J["sur"]; A, B = (np.array([s[i] for s in S]) for i in (0, 1)); R = {k: t.rows(real[k], t.LB[k]) for k in real}; x = t.stats(list(R.values())); sd = np.nanstd(A, 0); z = x / sd; top = np.nanmax(abs(A / sd), 1); q95 = np.quantile(top, .95)
side = {0: "both", 1: "low", -1: "high"}; print(f"{len(S)} rebuilt histories. Largest of 12 by luck: median {np.median(top):.2f}, 95th percentile {q95:.2f}. Real largest {np.nanmax(abs(z)):.2f} -> beaten by {100 * (top >= np.nanmax(abs(z))).mean():.0f}% of rebuilt histories\n")
def half(E, L, h):
    o = []
    for k in E:
        D, v = E[k]["date"], t.rows(E[k], L[k]); d = np.sort(np.concatenate([D[v["outrun", o_][:, 0].astype(int)] for o_ in "AB"])); m = MID; i = int(np.searchsorted(D, m)); o.append(t.rows(E[k], L[k], *((0, i) if h == 0 else (i - 1, 10 ** 9))))
    return t.stats(o)
MID = np.sort(np.concatenate([real[k]["date"][R[k]["outrun", o][:, 0].astype(int)] for k in R for o in "AB"])); MID = MID[len(MID) // 2]; h = [half(real, t.LB, i) for i in (0, 1)]; c = t.C
# sensitivity
def lab(**k): return {a: t.labels(y["iv"], y["d"].set_index("datetime").close, c, **k) for a, y in t.O.items()}
rk = (180, 730) if w == "crypto" else (126, 504); V = {f"rank window {n}": (real, lab(rank=n)) for n in rk}; V.update({f"rank cut {n}": (real, lab(cut=n)) for n in (40, 60)}); V.update({f"realised {n}d": (real, lab(rv=n)) for n in (14, 20, 45)}); V.update({f"gap cut {n:+d}": (real, lab(gap=n)) for n in (-5, 5)}); V["5-day average label"] = (real, lab(smooth=5))
V["visit within 2%"] = ({a: dict(real[a], A=t.visits(*g[a][:2], tol=.02)) for g in [{a: t.lq.ranges(y["d"], a, 2.)[:1] for a, y in t.O.items()}] for a in t.O}, t.LB) if 0 else None
Z = {a: t.lq.ranges(y["d"], a, 2.)[0] for a, y in t.O.items()}
for n, k in (("visit within 2%", dict(tol=.02)), ("visit within 8%", dict(tol=.08)), ("held = 0.31", dict(target=.31)), ("held = 0.69", dict(target=.69))): V[n] = ({a: dict(real[a], A=t.visits(t.O[a]["d"], Z[a], **k)) for a in t.O}, t.LB)
for m in (1.5, 2.5): V[f"swing x{m}"] = ({a: t.find(a, y["q"], m) for a, y in t.O.items()}, t.LB)
Y = {n: t.stats([t.rows(E[k], L[k]) for k in E]) for n, (E, L) in V.items()}
print(f"{'label':8s} {'outcome':8s} {'edge':5s} {'calm':>13s} {'stressed':>13s} {'gap':>7s} {'size':>6s} {'luck A 5..95%':>16s} {'p(A)':>5s} {'B mean':>7s} {'p(B)':>5s} {'1st half':>8s} {'2nd half':>8s} {'sens +':>7s}   verdict (split at {str(MID)[:10]})")
for j, (a, b, s) in enumerate(t.KEYS):
    y = np.concatenate([r[a, b] for r in R.values()]); y = y[y[:, 1] == s] if s else y; u, v = y[y[:, 3] == 0, 2], y[y[:, 3] == 1, 2]; f = (lambda g: f"{100 * g.mean():4.0f}% ({len(g):3d})") if b == "A" else (lambda g: f"{g.mean():+5.2f}R ({len(g):3d})"); m = 100 if b == "A" else 1; n = lambda g: f"{m * g:+.0f}" if b == "A" else f"{g:+.2f}"
    Aj, Bj = A[:, j], B[:, j]; pa = np.nanmean(abs(Aj) >= abs(x[j])); pb = np.nanmean(abs(Bj - np.nanmean(Bj)) >= abs(x[j] - np.nanmean(Bj))); nb = [q for q in (g[j] for g in Y.values()) if np.isfinite(q)]; same = np.mean([q > 0 for q in nb]); ok = [abs(z[j]) > q95, x[j] > 0, h[0][j] > 0 and h[1][j] > 0, same >= .8]
    print(f"{a:8s} {'held' if b == 'A' else 'ticket R':8s} {side[s]:5s} {f(u):>13s} {f(v):>13s} {n(x[j]):>7s} {z[j]:+6.2f} {n(np.nanquantile(Aj, .05)):>8s}..{n(np.nanquantile(Aj, .95)):<6s} {pa:5.2f} {n(np.nanmean(Bj)):>7s} {pb:5.2f} {n(h[0][j]):>8s} {n(h[1][j]):>8s} {100 * same:6.0f}%   {'PASS' if all(ok) else 'fail: ' + ', '.join(q for q, k in zip(('luck', 'sign', 'halves', 'sensitivity'), ok) if not k)}")
print("\nsensitivity, both edges"); [print(f"  {n:20s}", "  ".join(f"{a}/{'held' if b == 'A' else 'R'} {100 * g[j] if b == 'A' else g[j]:+6.2f}" for j, (a, b, s) in enumerate(t.KEYS) if s == 0)) for n, g in Y.items()]
if len(R) > 1: print("\neach asset, both edges"); [print(f"  {k:8s}", "  ".join(f"{a}/{'held' if b == 'A' else 'R'} {100 * g[j] if b == 'A' else g[j]:+6.2f}" for j, (a, b, s) in enumerate(t.KEYS) if s == 0)) for k, r in R.items() for g in [t.stats([r])]]
print("\nmechanism: volatility over the next 7 days, median (shift test: labels slid along the calendar)")
rng = np.random.default_rng(1)
for k, y in t.O.items():
    cl = y["d"].set_index("datetime").close; r = np.log(cl).diff(); yr = np.sqrt(c["yr"]) * 100; W = 7 if w == "crypto" else 5; nx = (r.rolling(W).std() * yr).shift(-W).values; tr = (r.rolling(c["rv"]).std() * yr).values
    for a, v in t.LB[k].items():
        g = np.isfinite(v) & np.isfinite(nx) & np.isfinite(tr); q = v[g]; d = lambda q, u: np.median(u[q == 1]) - np.median(u[q == 0]); ab, re = nx[g], np.log(nx[g] / tr[g]); sh = [np.roll(q, int(s)) for s in rng.integers(60, len(q) - 60, 1000)]; print(f"  {k:8s} {a:8s} next week {np.median(ab[q == 0]):5.1f} calm, {np.median(ab[q == 1]):5.1f} stressed (p {np.mean([abs(d(s, ab)) >= abs(d(q, ab)) for s in sh]):.2f}) | against its own last {c['rv']} days {100 * (np.exp(np.median(re[q == 0])) - 1):+.0f}% calm, {100 * (np.exp(np.median(re[q == 1])) - 1):+.0f}% stressed (p {np.mean([abs(d(s, re)) >= abs(d(q, re)) for s in sh]):.2f})")
print("\ntouch counts: share of ranges that broke UP (ranges) | luck average, all rebuilt histories")
X = t.cells([t.cross(real[k], t.LB[k]) for k in real])
for a in X: print(f"  {a:8s}", " | ".join(f"{n}: " + (f"{100 * X[a][i][0]:3.0f}% ({X[a][i][1]}) luck {100 * np.nanmean([s[2][a][i][0] for s in S]):.0f}%") for i, n in enumerate(("low more, calm", "low more, stressed", "high more, calm", "high more, stressed"))))
