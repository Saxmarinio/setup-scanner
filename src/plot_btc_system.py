#!/usr/bin/env python3
"""BTC only: robustness of the range-edge trade, the living ranges drawn, and the latest trades.  plot_btc_system.py recent.pkl older.pkl outdir"""
import pickle, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import Rectangle
import backtest_plan as bp, backtest_deviation as bd
from detectors import living_range as lr
UP, DN, INK, MUT, YEL, BLU = "#26a69a", "#ef5350", "#e6e6e6", "#8a8f98", "#ffd54a", "#5b9bff"
q = pd.concat([pickle.load(open(p, "rb"))["BTCUSDT"] for p in sys.argv[1:3]]).drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True); out = sys.argv[3]
d = q.groupby(q.datetime.dt.floor("D")).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last")).reset_index(); o, h, l, c = (d[k].values for k in ("open", "high", "low", "close"))
near = lambda T: (T.age >= 25) & ((T.age % 30 >= 25) | (T.age % 30 <= 1))

def trades(bounce=.08, stop=1., be=1, w=(.5, .25, .25), fee=bp.FEE):
    old = bp.rg.bounce_series; bp.rg.bounce_series = lambda *a, **k: bounce
    try: z = bd.one(("BTCUSDT", q))
    finally: bp.rg.bounce_series = old
    T = pd.DataFrame(z[0], columns=bd.COL); T["R"] = bp.play([np.array(x) for x in z[1:]] + [T.atrp.values], [T.T1.values, T.T2.values, T.T3.values], T.S.values * stop, be=be, w=w, fee=fee); return T
T = trades(); r = T[T.arm == "real"].reset_index(drop=True); rnd = T[T.arm == "random"]; rng = np.random.default_rng(0)
g = r.groupby(r.date.dt.to_period("M")).R.agg(["sum", "size"]).values; bs = [(lambda m: m[:, 0].sum() / m[:, 1].sum())(g[rng.integers(0, len(g), len(g))]) for _ in range(3000)]
print("BTC %s to %s: n=%d win %.0f%% R %+.3f, 95%% range [%+.3f,%+.3f]; random %+.3f" % (str(r.date.min())[:10], str(r.date.max())[:10], len(r), 100 * (r.R > 0).mean(), r.R.mean(), *np.percentile(bs, [2.5, 97.5]), rnd.R.mean()))
S = lambda n, x: print("  %-34s n=%3d win %3.0f%% R %+.3f" % (n, len(x), 100 * (x.R > 0).mean(), x.R.mean()) if len(x) else n)
for y, x in r.groupby(r.date.dt.year): S(str(y), x)
for k in ("touch", "wick", "body"): S(k, r[r.kind == k])
for n, k in (("longs", r.side > 0), ("shorts", r.side < 0), ("young range", r.phase == "early"), ("established", r.phase != "early"), ("near a 30-day multiple", near(r)), ("not near", ~near(r)), ("1-2 visits before", r.visits <= 2), ("3+ visits", r.visits > 2), ("daily stochs stretched", (r.dss <= 25) & (r.ehl <= 25)), ("not stretched", ~((r.dss <= 25) & (r.ehl <= 25))), ("not near 30 and <3 visits", ~near(r) & (r.visits <= 2))): S(n, r[k])
print("settings:"); 
for b in (.06, .07, .075, .085, .09, .10, .12): x = trades(b); S(f"swing size {b:.1%}", x[x.arm == "real"])
for n, kw in (("stop 0.75x", dict(stop=.75)), ("stop 1.5x", dict(stop=1.5)), ("stop never moved", dict(be=0)), ("all off at first target", dict(w=(1, 0, 0))), ("all to far side", dict(w=(0, 0, 1.), be=0)), ("triple fees", dict(fee=.003))): x = trades(**kw); S(n, x[x.arm == "real"])
x = r.R.sort_values(); x = trades(); x = x[x.arm == "real"]; sl_ = x["shape"]; [S(n, x[k]) for n, k in (("trade with the slope", sl_ > 0), ("against the slope", sl_ < 0), ("flat", sl_ == 0))]; x = r.R.sort_values()
print("without the best 5 trades: %+.3f" % x[:-5].mean())

def dress(ax): ax.set_facecolor("#14161a"); ax.tick_params(colors=MUT, labelsize=9); [v.set_color("#2a2e35") for v in ax.spines.values()]
def candles(ax, a, b, w=.7):
    x = md.date2num(d.datetime[a:b]); k = np.where(c[a:b] >= o[a:b], UP, DN); ax.vlines(x, l[a:b], h[a:b], color=k, lw=.9); ax.bar(x, np.maximum(abs(c[a:b] - o[a:b]), c[a:b] * .0008), w, bottom=np.minimum(o[a:b], c[a:b]), color=k); return x
Z, R = lr.run(o, h, l, c, np.full(len(d), .08)); ix = lambda s: int(np.searchsorted(d.datetime.values, np.datetime64(s)))
fig, axs = plt.subplots(3, 1, figsize=(17, 24), facecolor="#0e1013"); fig.subplots_adjust(left=.05, right=.965, top=.945, bottom=.025, hspace=.16)
fig.text(.05, .978, "Your BTC ranges, found by the code day by day (it never sees ahead)", color=INK, fontsize=17, weight="bold"); fig.text(.05, .963, "Steps in the lines = the range being adjusted after a failed body close. Triangles = daily close back inside at an edge. Grey verticals = 30-day multiples, blue = 60.", color=MUT, fontsize=12)
for ax, (s, e, t) in zip(axs, (("2024-03-14", "2024-11-20", "14 Mar 2024 to 6 Nov 2024"), ("2026-03-08", "2026-06-08", "8 Mar 2026 to 31 May 2026: rising range after a drop"), ("2026-06-05", "2026-08-26", "5 Jun 2026 to 19 Aug 2026"))):
    a, b = ix(s), ix(e); s0 = a; aa = a - 14; dress(ax); candles(ax, aa, b); rr = [z for z in R if z["start"] == a]; z1 = rr[0]["conf"] if rr and "conf" in rr[0] else b
    days = [i for i in range(a, min(b, z1)) if Z[i] is not None and Z[i]["start"] == a]; X = md.date2num(d.datetime[days])
    for f, col in ((0, INK), (.31, "#4caf50"), (.5, "#ff5252"), (.69, "#4caf50"), (1, INK)):
        y = [lr.fib(Z[i]["lo"], Z[i]["hi"], f) for i in days]; ax.step(X, y, where="post", color=col, lw=1.1, alpha=.9); ax.text(X[-1] + .6, y[-1], f"{f:g}", color=MUT, fontsize=10, va="center")
    sl = [i for i in days if Z[i]["shape"] != 0 and Z[i]["lines"]]
    for v, nm, col, side in ((1, "rising support", "#ffa94d", 0), (-1, "falling resistance", "#c792ea", 1)):
        w = [i for i in sl if Z[i]["shape"] == v]
        if len(w) > 5: y = np.exp([Z[i]["lines"][side] if Z[i]["shape"] == v else np.nan for i in range(w[0], w[-1] + 1)]); ax.plot(md.date2num(d.datetime[w[0]:w[-1] + 1]), y, color=col, lw=2, ls="--"); ax.text(md.date2num(d.datetime[w[-1]]) + .5, y[-1] * (.985 if v > 0 else 1.012), nm, color=col, fontsize=11)
    for k in range(30, b - a, 30): v = md.date2num(d.datetime[a + k]); ax.axvline(v, color=BLU if k % 60 == 0 else MUT, lw=1, alpha=.5, ls=":"); ax.text(v, .985, f" day {k}", color=BLU if k % 60 == 0 else MUT, fontsize=9, transform=ax.get_xaxis_transform(), va="top")
    for t_ in r[(r.date >= d.datetime[a]) & (r.date < d.datetime[min(b, z1)])].itertuples(): v = md.date2num(t_.date); y = l[ix(t_.date)] * .985 if t_.side > 0 else h[ix(t_.date)] * 1.015; ax.plot([v], [y], marker="^" if t_.side > 0 else "v", ms=11, color=YEL); ax.text(v, y * (.982 if t_.side > 0 else 1.018), f"{t_.R:+.1f}R", color=UP if t_.R > 0 else DN, fontsize=10, ha="center", va="center", weight="bold")
    if rr and "end" in rr[0]: v = md.date2num(d.datetime[rr[0]["end"]]); ax.annotate("broke " + ("up" if rr[0]["dir"] > 0 else "down") + f", day {rr[0]['end'] - a}", (v, c[rr[0]["end"]]), xytext=(-70, 45 if rr[0]["dir"] > 0 else -45), textcoords="offset points", color=INK, fontsize=12, arrowprops=dict(arrowstyle="->", color=INK), ha="center")
    ax.set_yscale("log"); ax.yaxis.set_major_locator(plt.MaxNLocator(8)); ax.yaxis.set_minor_locator(plt.NullLocator()); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}")); ax.xaxis.set_major_formatter(md.DateFormatter("%d %b")); ax.set_title(t, color=INK, fontsize=14, loc="left", weight="bold")
fig.savefig(out + "/A_btc_ranges.png", dpi=85, facecolor=fig.get_facecolor()); plt.close(fig)

fig = plt.figure(figsize=(17, 25), facecolor="#0e1013"); G = fig.add_gridspec(5, 2, left=.05, right=.97, top=.945, bottom=.025, hspace=.3, wspace=.12); fig.text(.05, .98, "BTC range-edge trades: every one since 2018, then the 8 most recent", color=INK, fontsize=17, weight="bold"); fig.text(.05, .965, "Enter at the daily close back inside. Stop just beyond the furthest wick. Targets: next fib, 0.5, far side; stop to entry after the first.", color=MUT, fontsize=12)
ax = fig.add_subplot(G[0, :]); dress(ax); ax.plot(r.date, r.R.cumsum(), color=UP, lw=2, drawstyle="steps-post"); ax.axhline(0, color=MUT, lw=.8); ax.set_title(f"Running total in R, after fees: {len(r)} trades, {100 * (r.R > 0).mean():.0f}% winners, average {r.R.mean():+.2f}R", color=INK, fontsize=13, loc="left", weight="bold"); ax.set_ylabel("R", color=MUT)
for n, t in enumerate(r.tail(8).itertuples()):
    ax = fig.add_subplot(G[1 + n // 2, n % 2]); dress(ax); i = ix(t.date); s = t.side; at = t.atrp * t.e; tp = [t.e + s * v * at for v in (t.T1, t.T2, t.T3)]; sl = t.e - s * t.S * at; J = int(np.searchsorted(q.datetime.values, np.datetime64(t.date + pd.Timedelta(days=1)))); stop, k, got, left, ev = sl, 0, 0., 1., []
    for j in range(J, min(J + bp.N, len(q))):
        lo_, hi_ = q.low[j], q.high[j]; bad, good = (lo_, hi_) if s > 0 else (hi_, lo_)
        if s * (bad - stop) <= 0 and not (k and ev[0][1] == j): got += left * s * (stop - t.e); ev.append(("stop" if k == 0 else "out at entry", j, stop)); left = 0; break
        while k < 3 and s * (good - tp[k]) >= 0: got += (.5, .25, .25)[k] * s * (tp[k] - t.e); left -= (.5, .25, .25)[k]; k += 1; ev.append((f"TP{k}", j, tp[k - 1])); stop = t.e
        if k == 3: break
    if left > 1e-9: got += left * s * (q.close[j] - t.e); ev.append(("60 days up", j, q.close[j]))
    chk = (got - bp.FEE * t.e) / (t.S * at); print("trade", str(t.date)[:10], "L" if s > 0 else "S", t.kind, "backtest %+.2f redrawn %+.2f" % (t.R, chk), "" if abs(chk - t.R) < .04 else "<<< MISMATCH")
    e_ = ix(q.datetime[ev[-1][1]].floor("D")); a, b = max(0, i - min(int(t.age), 45) - 3), min(len(d), max(e_ + 5, i + 12)); X = candles(ax, a, b); x0, x1 = md.date2num(t.date) + .5, md.date2num(q.datetime[ev[-1][1]]); wd = max(x1 - x0, 1.5)
    ax.add_patch(Rectangle((x0, min(t.e, tp[2])), wd, abs(tp[2] - t.e), color=UP, alpha=.17, lw=0)); ax.add_patch(Rectangle((x0, min(t.e, sl)), wd, abs(sl - t.e), color=DN, alpha=.3, lw=0))
    for f, col in ((0, INK), (.31, "#4caf50"), (.5, "#ff5252"), (.69, "#4caf50"), (1, INK)): y = lr.fib(t.lo, t.hi, f); ax.plot([X[0], X[-1]], [y, y], color=col, lw=.9, alpha=.8); ax.text(X[-1] + .4, y, f"{f:g}", color=MUT, fontsize=9, va="center")
    ax.plot([x0], [t.e], ">", ms=10, color=YEL, zorder=5); [(ax.plot([md.date2num(q.datetime[j])], [p], "o", ms=6, color=UP if m[:2] == "TP" else DN if m == "stop" else MUT, mec="white", zorder=6), ax.annotate(m, (md.date2num(q.datetime[j]), p), xytext=(0, 10 * (s if m[:2] == "TP" else -s)), textcoords="offset points", color=INK, fontsize=9, ha="center", va="center")) for m, j, p in ev]
    ax.set_yscale("log"); ax.yaxis.set_major_locator(plt.MaxNLocator(6)); ax.yaxis.set_minor_locator(plt.NullLocator()); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}")); ax.xaxis.set_major_locator(md.AutoDateLocator(maxticks=6)); ax.xaxis.set_major_formatter(md.DateFormatter("%d %b"))
    ax.set_title(f"{n + 1}. {'LONG' if s > 0 else 'SHORT'} {t.date:%d %b %Y}, {dict(touch='touch', wick='wick deviation', body='failed body break')[t.kind]}, range day {t.age + 1}   {t.R:+.2f}R", color=UP if t.R > 0 else DN, fontsize=12, loc="left", weight="bold")
fig.savefig(out + "/B_btc_edge_trades.png", dpi=85, facecolor=fig.get_facecolor())
