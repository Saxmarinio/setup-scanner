#!/usr/bin/env python3
"""The entry checklist: results and randomly drawn examples.  plot_entry_rules.py a b c bars_a.pkl out.png"""
import pickle, sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import Rectangle
import entry_lab as el, target_odds as to
from detectors import living_range as lr
rng = np.random.default_rng(0); UP, DN, INK, MUT, YEL = "#26a69a", "#ef5350", "#e6e6e6", "#8a8f98", "#ffd54a"; NAMES = ("109 coins, 2022-26", "207 other coins, 2022-26", "97 coins, 2018-21"); COLS = ("#5b9bff", "#ffa94d", "#c792ea")
Q = [pd.read_pickle(p) for p in sys.argv[1:4]]; Q = [x[x.place != "edge"].reset_index(drop=True) for x in Q]
def ci(x): g = x.groupby(x.date.dt.to_period("M")).R.agg(["sum", "size"]).values; b = g[rng.integers(0, len(g), (2000, len(g)))].sum(1); return (x.R.mean(), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5]), len(x))
for T in Q: T["rise"] = (T.D_bressert_change > 0) & (T.D_ehlers_change > 0); T["fresh"] = T.visits <= 1; T["shallow"] = T.place != "0.31"; T["ok"] = T.rise & T.fresh & T.shallow; T["wd"] = T.date.dt.weekday
print("weekday of the tag, all tags / checklist only (Mon..Sun)"); [print(f"  {n:26s}", " ".join(f"{T[T.wd == k].R.mean():+.3f}" for k in range(7)), " / ", " ".join(f"{T[(T.wd == k) & T.ok].R.mean():+.2f}" for k in range(7))) for n, T in zip(NAMES, Q)]
STEP = (("every tag", lambda T: T.ok | True), ("+ daily stochastics both turning your way", lambda T: T.rise), ("+ level visited once at most", lambda T: T.rise & T.fresh), ("+ only the 0.5 and the shallow fib", lambda T: T.ok), ("+ tagged Wed to Sun (not kept)", lambda T: T.ok & (T.wd >= 2)))
fig = plt.figure(figsize=(17, 23), facecolor="#0e1013"); G = fig.add_gridspec(4, 2, left=.055, right=.975, top=.945, bottom=.025, hspace=.27, wspace=.13); fig.text(.055, .978, "Your entry rules, stacked one at a time", color=INK, fontsize=18, weight="bold"); fig.text(.055, .962, "Resting limit order at the fib, 1R stop left alone, after fees. Below: six trades picked at random, not chosen by me.", color=MUT, fontsize=12)
def dress(ax): ax.set_facecolor("#14161a"); ax.tick_params(colors=MUT, labelsize=10); [v.set_color("#2a2e35") for v in ax.spines.values()]
ax = fig.add_subplot(G[0, 0]); dress(ax)
for j, (nm, f) in enumerate(STEP):
    r = [ci(T[f(T)]) for T in Q]; print(f"{nm:44s}", " | ".join("%+.3f [%+.3f,%+.3f] n=%d" % v for v in r))
    for i, v in enumerate(r): y = -j - .2 * (i - 1); ax.plot(v[1:3], [y, y], color=COLS[i], lw=2); ax.plot(v[0], y, "o", ms=9, color=COLS[i], mec="#14161a", label=NAMES[i] if j == 0 else None)
ax.axvline(0, color=MUT, lw=1); ax.set_yticks(range(0, -len(STEP), -1)); ax.set_yticklabels([s[0] for s in STEP], color=INK, fontsize=10); ax.set_xlabel("average R per trade, with 95% range", color=MUT); ax.legend(facecolor="#14161a", edgecolor="#2a2e35", labelcolor=INK, fontsize=9, loc="upper right"); p = ax.get_position(); ax.set_position([.235, p.y0, .255, p.height])
ax = fig.add_subplot(G[0, 1]); dress(ax)
for i, T in enumerate(Q): x = T[T.ok].sort_values("date"); ax.plot(x.date, x.R.cumsum(), color=COLS[i], lw=2); ax.text(x.date.iloc[-1], x.R.sum(), f" {x.R.sum():+.0f}R", color=INK, fontsize=10, va="center"); y = T[~T.ok].sort_values("date"); ax.plot(y.date, y.R.cumsum(), color=COLS[i], lw=1, ls=":", alpha=.8)
ax.axhline(0, color=MUT, lw=.8); ax.set_title("Running total: solid = passes the first three rules, dotted = fails", color=INK, fontsize=12, loc="left"); ax.set_xlim(right=pd.Timestamp("2027-06-01"))
bars = pickle.load(open(sys.argv[4], "rb")); S = Q[0][Q[0].ok & (Q[0].date >= "2024-01-01")].sample(6, random_state=7).sort_values("date"); print("examples")
for n, r in enumerate(S.itertuples()):
    ax = fig.add_subplot(G[1 + n // 2, n % 2]); dress(ax); q = bars[r.sym].reset_index(drop=True); d = to.frame(q); s, J, e = r.side, int(r.J), r.e; H, L, C = (q[k].values for k in ("high", "low", "close")); K = e - s * r.S; tp = [e + s * v for v in (r.T1, r.T2, r.T3)]; hits, end = [], None
    for j in range(J, J + el.N):
        a, b = (L[j], H[j]) if s > 0 else (H[j], L[j])
        if s * (a - K) <= 0: end = ("stop", j, K); break
        while j > J and len(hits) < 3 and s * (b - tp[len(hits)]) >= 0: hits.append((f"TP{len(hits) + 1}", j, tp[len(hits)]))
        if len(hits) == 3: break
    got = sum(w * abs(h[2] - e) for w, h in zip(el.W3, hits)); left = 1 - sum(el.W3[:len(hits)]); got += left * (-r.S if end else s * (C[j] - e)) if left > 0 else 0; chk = (got - el.bp.FEE * e) / r.S; print("  ", r.sym, str(r.date)[:16], s, r.place, "R %+.2f redrawn %+.2f" % (r.R, chk), "" if abs(chk - r.R) < .02 else "<< MISMATCH")
    ev = hits + ([end] if end else [("60 days up", j, C[j])] if left > 0 else []); D = int(np.searchsorted(d.datetime.values, r.date.floor("D").to_datetime64())); E = int(np.searchsorted(d.datetime.values, q.datetime[ev[-1][1]].floor("D").to_datetime64())); a, b = max(0, int(r.start) - 8, D - 90), min(len(d), E + 6); X = md.date2num(d.datetime); c_ = np.where(d.close >= d.open, UP, DN); ax.vlines(X[a:b], d.low[a:b], d.high[a:b], color=c_[a:b], lw=1); ax.bar(X[a:b], np.maximum(abs(d.close - d.open), d.close * 1e-3)[a:b], .7, bottom=np.minimum(d.open, d.close)[a:b], color=c_[a:b])
    for f, col in ((0, INK), (.31, "#4caf50"), (.5, "#ff5252"), (.69, "#4caf50"), (1, INK)): y = lr.fib(r.lo, r.hi, f); ax.plot([X[max(a, int(r.start))], X[b - 1]], [y, y], color=col, lw=.8, alpha=.6); ax.text(X[b - 1] + .6, y, f"{f:g}", color=MUT, fontsize=9, va="center")
    x0, x1 = md.date2num(r.date), max(md.date2num(q.datetime[ev[-1][1]]), md.date2num(r.date) + 1.5); ax.add_patch(Rectangle((x0, min(e, tp[2])), x1 - x0, abs(tp[2] - e), color=UP, alpha=.13, lw=0)); ax.add_patch(Rectangle((x0, min(e, K)), x1 - x0, abs(K - e), color=DN, alpha=.18, lw=0)); ax.plot(x0, e, ">", ms=11, color=YEL, zorder=6)
    for m, j, y in ev: ax.plot(md.date2num(q.datetime[j]), y, "o", ms=7, color=UP if m[:2] == "TP" else DN if m == "stop" else MUT, mec="white", zorder=6); ax.annotate(m, (md.date2num(q.datetime[j]), y), xytext=(0, 11 * (s if m[:2] == "TP" else -s)), textcoords="offset points", ha="center", va="center", color=INK, fontsize=9)
    ax.set_yscale("log"); ax.yaxis.set_major_locator(plt.MaxNLocator(6)); ax.yaxis.set_minor_locator(plt.NullLocator()); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.4g}")); ax.xaxis.set_major_locator(md.AutoDateLocator(maxticks=6)); ax.xaxis.set_major_formatter(md.DateFormatter("%d %b"))
    u = r.place if s > 0 else f"{1 - float(r.place):.2g}"; ax.set_title(f"{r.sym[:-4]}  {'LONG' if s > 0 else 'SHORT'} at the {u}, {r.date:%a %d %b %Y}, range day {r.age + 1}   {r.R:+.2f}R", color=UP if r.R > 0 else DN, fontsize=12, loc="left", weight="bold")
fig.savefig(sys.argv[5], dpi=80, facecolor=fig.get_facecolor())
