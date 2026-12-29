#!/usr/bin/env python3
"""Draw trades exactly as backtest_plan.py took them.
  python src/plot_trades.py bars.pkl[,more.pkl] trades.npz[,more.npz] outdir"""
import pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import Rectangle
import backtest_plan as bp
from detectors import oscillators as osc
UP, DN, INK, MUT, BLU, ORA = "#26a69a", "#ef5350", "#e6e6e6", "#8a8f98", "#5b9bff", "#ffa94d"


def detail(job):
    sym, q = job; z = bp.one((sym, q)); T = pd.DataFrame(z[0], columns=bp.COL); T["R"] = bp.play([np.array(x) for x in z[1:]] + [T.atrp.values], [T.T1.values, T.T2.values, T.T3.values], T.T3.values)
    return T[(T.arm == "real") & (T.how == "touch")]


def walk(q, r):
    """Replay one trade bar by bar, separately from the backtest's own arithmetic."""
    s, e, at = r.side, r.e, r.atrp * r.e; tp = [e + s * t * at for t in (r.T1, r.T2, r.T3)]; stop = sl = e - s * r.T3 * at; w, k, got, ev, left = (.5, .25, .25), 0, 0., [], 1.
    for j in range(r.J, min(r.J + bp.N, len(q))):
        h, l = q.high.values[j], q.low.values[j]; bad, good = (l, h) if s > 0 else (h, l)
        if s * (bad - stop) <= 0 and not (k and ev[0][1] == j): got += left * s * (stop - e); ev.append(("stop" if k == 0 else "out at entry", j, stop)); left = 0; break
        while j > r.J and k < 3 and s * (good - tp[k]) >= 0: got += w[k] * s * (tp[k] - e); left -= w[k]; k += 1; ev.append((f"TP{k}", j, tp[k - 1])); stop = e
        if k == 3: break
    if left > 1e-9 and (not ev or ev[-1][0][:2] == "TP"): p = q.close.values[j]; got += left * s * (p - e); ev.append(("60 days up", j, p))
    return ev, tp, sl, (got - bp.FEE * e) / (r.T3 * at)


def draw(fig, gs, q, r, title):
    ev, tp, sl, R = walk(q, r); ok = abs(R - r.R) < .03; g = gs.subgridspec(3, 1, height_ratios=[5, 1, 1], hspace=.06); ax = fig.add_subplot(g[0]); s = r.side; day = q.datetime.dt.floor("D")
    d = q.groupby(day).agg(high=("high", "max"), low=("low", "min"), close=("close", "last")).reset_index(); t0 = d.datetime[int(r.i0)] if r.i0 >= 0 else q.datetime[r.J] - pd.Timedelta(days=30)
    a, b = max(0, int(np.searchsorted(q.datetime.values, np.datetime64(t0 - pd.Timedelta(days=8))))), min(len(q), ev[-1][1] + 36); z = q.iloc[a:b]; x = md.date2num(z.datetime); c = np.where(z.close >= z.open, UP, DN)
    ax.vlines(x, z.low, z.high, color=c, lw=.7); ax.bar(x, (z.close - z.open).abs().clip(lower=(z.high.max() - z.low.min()) * .0008), .13, bottom=z[["open", "close"]].min(axis=1), color=c)
    X = lambda j: md.date2num(q.datetime[j]); x0, x1 = X(r.J), X(ev[-1][1]); wd = max(x1 - x0, 1.2)
    ax.add_patch(Rectangle((x0, min(r.e, tp[2])), wd, abs(tp[2] - r.e), color=UP, alpha=.17, lw=0)); ax.add_patch(Rectangle((x0, min(r.e, sl)), wd, abs(sl - r.e), color=DN, alpha=.17, lw=0))
    for f, col in ((0, INK), (.31, "#4caf50"), (.5, "#ff5252"), (.69, "#4caf50"), (1, INK)):
        y = r.rlo * (r.rhi / r.rlo) ** f if s > 0 else r.rhi * (r.rlo / r.rhi) ** f; ax.plot([md.date2num(t0), x[-1]], [y, y], color=col, lw=.8, alpha=.75); ax.text(x[-1] + .2, y, f"{f:g}", color=MUT, fontsize=8, va="center")
    if r.i0 >= 0:
        lowfirst = d.low[int(r.i0)] <= r.rlo * 1.0001; p = (r.rlo, r.rhi) if lowfirst else (r.rhi, r.rlo)
        pin = lambda i, y, col: X(int(day[day == d.datetime[int(i)]].index[np.argmin(np.abs(q[col][day == d.datetime[int(i)]].values - y))]))
        ax.plot([pin(r.i0, p[0], "low" if lowfirst else "high"), pin(r.i1, p[1], "high" if lowfirst else "low")], p, color=INK, lw=1.4, ls="--")
    ax.plot([x0], [r.e], marker=">", ms=9, color="#ffd54a", zorder=5); ax.annotate("in", (x0, r.e), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", color="#ffd54a", fontsize=10, weight="bold")
    for n, (nm, j, p) in enumerate(ev): ax.plot([X(j)], [p], "o", ms=6, color=UP if nm[:2] == "TP" else DN if nm == "stop" else MUT, mec="white", mew=.8, zorder=6); ax.annotate(nm, (X(j), p), xytext=(0, 9 * (s if nm[:2] == "TP" else -s)), textcoords="offset points", ha="center", va="center", color=INK, fontsize=9)
    lo, hi = min(z.low.min(), sl, tp[2]), max(z.high.max(), sl, tp[2]); ax.set_yscale("log"); v = hi / lo; ax.set_ylim(lo / v ** .05, hi * v ** .07); ax.yaxis.set_major_locator(plt.MaxNLocator(7)); ax.yaxis.set_minor_locator(plt.NullLocator()); ev[-1][0] == "stop" or ax.text(x0 + wd, sl, " stop", color=DN, fontsize=9, va="center")
    ax.set_title(f"{title}{r.sym[:-4]} {'LONG' if s > 0 else 'SHORT'} at {r.place}, {q.datetime[r.J]:%d %b %Y}   {r.R:+.2f}R", color=UP if r.R > 0 else DN, fontsize=12, loc="left", weight="bold")
    A = [ax]
    for i, (src, nm, tm) in enumerate(((d, "Daily", d.datetime + pd.Timedelta(days=1)), (q, "4H", q.datetime + pd.Timedelta(hours=4)))):
        y = fig.add_subplot(g[i + 1], sharex=ax); A.append(y); k = (tm >= z.datetime.iloc[0]) & (tm <= z.datetime.iloc[-1])
        y.plot(md.date2num(tm[k]), osc.dss(src)[k], color=BLU, lw=1.4); y.plot(md.date2num(tm[k]), osc.ehlers_stoch(src)[k], color=ORA, lw=1.4); y.axhspan(0, 25 if i == 0 else 20, color=UP, alpha=.10, lw=0); y.axhspan(75 if i == 0 else 80, 100, color=DN, alpha=.10, lw=0); y.set_ylim(-4, 104); y.set_yticks([0, 50, 100]); y.set_ylabel(nm, color=MUT, fontsize=9)
    for y in A:
        y.set_facecolor("#14161a"); y.tick_params(colors=MUT, labelsize=8, labelbottom=y is A[-1]); y.axvline(x0, color="#ffd54a", lw=.9, ls=":"); [v.set_color("#2a2e35") for v in y.spines.values()]
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.5g}" if v < 1e4 else f"{v:,.0f}")); A[-1].xaxis.set_major_locator(md.AutoDateLocator(maxticks=7)); A[-1].xaxis.set_major_formatter(md.DateFormatter("%d %b")); ax.set_xlim(x[0], x[-1] + (x[-1] - x[0]) * .05)
    return ok, R


def page(path, head, rows, o, cols=2):
    n = -(-len(rows) // cols); fig = plt.figure(figsize=(17, 7.2 * n + .9), facecolor="#0e1013"); G = fig.add_gridspec(n, cols, hspace=.16, wspace=.13, left=.045, right=.985, top=1 - .95 / (7.2 * n + .9), bottom=.35 / (7.2 * n + .9)); H = 7.2 * n + .9
    fig.text(.045, 1 - .3 / H, head, color=INK, fontsize=15, weight="bold", va="center"); x = .045
    for t, c in (("dashed: the swing measured", INK), ("green box: to range edge (1R)", UP), ("red box: to stop", DN), ("Bressert DSS", BLU), ("Ehlers stochastic", ORA), ("dotted: moment of entry", "#ffd54a")): fig.text(x, 1 - .6 / H, "■ " + t, color=c, fontsize=11, va="center"); x += .012 + .0058 * len(t)
    for i, r in enumerate(rows): ok, R = draw(fig, G[i // cols, i % cols], o[r.sym], r, f"{i + 1}. "); print(path[-14:], i + 1, r.sym, str(r.date)[:13], r.place, "L" if r.side > 0 else "S", "backtest %+.2f redrawn %+.2f" % (r.R, R), "" if ok else "<<< MISMATCH")
    fig.savefig(path, dpi=90, facecolor=fig.get_facecolor()); plt.close(fig)


if __name__ == "__main__":
    o = {}; [o.update(pickle.load(open(f, "rb"))) for f in sys.argv[1].split(",")]; o = {k: v.reset_index(drop=True) for k, v in o.items()}
    T = pd.concat([pd.read_pickle(f + ".pkl") for f in sys.argv[2].split(",")]); T = T[(T.arm == "real") & (T.how == "touch") & (T.place != "edge") & (T.phase == "new swing") & (T.tdssD > 0) & (T.tehlD > 0)]
    # the draw: 25 coins at random (seed = today's date), then one random trade from each
    rng = np.random.default_rng(20261229); S = list(rng.choice(sorted(T.sym.unique()), 25, replace=False))
    with ProcessPoolExecutor(5) as ex: D = pd.concat(ex.map(detail, [(k, o[k]) for k in ["BTCUSDT"] + [k for k in S if k != "BTCUSDT"]]), ignore_index=True)
    you = D[(D.sym == "BTCUSDT") & (D.date >= "2026-06-18 12:00") & (D.date <= "2026-06-24 12:00") & (D.side > 0) & (((D.place == "0.5") & (D.date < "2026-06-19")) | (D.place == "0.31"))]
    L = D[D.sym.isin(S) & (D.place != "edge") & (D.phase == "new swing") & (D.tdssD > 0) & (D.tehlD > 0)]; print("setups on the drawn coins", len(L), "win %.0f%% avg %+.3f" % (100 * (L.R > 0).mean(), L.R.mean()))
    print("your first long: entry %.0f, stop %.0f" % (you.e.iloc[0], you.e.iloc[0] * (1 - you.T3.iloc[0] * you.atrp.iloc[0])))
    one_each = L.sample(frac=1, random_state=20261229).drop_duplicates("sym"); a = one_each.head(8); lose = L[(L.R < 0) & ~L.sym.isin(a.sym)].sample(frac=1, random_state=20261229).drop_duplicates("sym").head(4); out = sys.argv[3]
    page(out + "/1_your_trades.png", "Your two BTC trades, as the backtest now takes them", list(you.itertuples()), o)
    page(out + "/2_random_draw.png", "The setup: 8 trades drawn at random, one per coin", list(a.itertuples()), o)
    btc = D[(D.sym == "BTCUSDT") & (D.place != "edge") & (D.phase == "new swing") & (D.tdssD > 0) & (D.tehlD > 0)].sort_values("date"); print("BTC setups", len(btc), "avg %+.3f" % btc.R.mean())
    page(out + "/4_btc_latest.png", "The setup on BTC: the 6 most recent, good or bad", list(btc.tail(6).itertuples()), o)
    page(out + "/3_losers.png", "The setup: 4 losing trades drawn at random", list(lose.itertuples()), o)
