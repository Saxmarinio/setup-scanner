#!/usr/bin/env python3
"""The user's 12 marked setups with the outcome shown, and every short that arrived fast.   plot_marked.py bars.pkl tickets.pkl outdir"""
import sys
import numpy as np, pandas as pd
import plot_tickets as pt, break_look as bl, edge_ticket as et, liquid_ticket as lt
from detectors import living_range as lr
plt, md, fm = pt.plt, pt.md, pt.fm; T, G, o, D = bl.load(*sys.argv[1:3]); OUT = sys.argv[3]
def after(ax, x, back, fwd, small=False):
    r = x["r"]; k, s, i = r["name"], r["side"], r["i"]; d, Z, done, X = pt.B[k]; a, b = max(0, min(i - back, r["start"] - 3)) if not small else max(0, i - back), min(len(d), i + fwd); pt.candles(ax, d, X, a, b, .8); stop = r["e"] - s * r["S"]; L, H = min(d.low[a:b].min(), r["lo"]), max(d.high[a:b].max(), r["hi"], stop); pt.dress(ax, L * .97, H * 1.03, 5)
    q = max(r["start"], a); ax.fill_between([X[q], X[i]], r["lo"], r["hi"], color=pt.YEL, alpha=.07, lw=0); ax.axvline(X[i], color=pt.YEL, lw=.8, ls=":")
    for f, c in pt.FIB: y = lr.fib(r["lo"], r["hi"], f); ax.plot([X[q], X[b - 1]], [y, y], color=c, lw=.9, alpha=.8)
    e = min(b - 1, i + 1 + x["stopped"] // 6) if x["stopped"] < 9999 else min(b - 1, i + 91); ax.plot([X[i], X[e]], [stop, stop], color=pt.DN, lw=2); ax.plot(X[i], r["e"], ">", ms=8 if small else 11, color=pt.YEL, zorder=7)
    for u, h, dd, v in zip(et.LV, x["hit"], x["days"], et.SPLIT[x["grade"]]):
        if h and v and i + 1 + dd // 6 < b: ax.plot(X[i + 1 + dd // 6], lt.target(r, u)[0], "o", ms=6 if small else 9, color=pt.YEL, mec=pt.BG, zorder=8)
    if x["stopped"] < 9999 and i + 1 + x["stopped"] // 6 < b: ax.plot(X[e], stop, "x", ms=7 if small else 10, mew=2.5, color=pt.DN, zorder=8)
    ax.set_xlim(X[a] - 1, X[b - 1] + 2); ax.xaxis.set_major_locator(md.AutoDateLocator(maxticks=5)); ax.xaxis.set_major_formatter(md.DateFormatter("%d %b"))
M = {int(n): D[j] for j, n in enumerate(T.no) if n}; R = {n: pt.result(x) for n, x in M.items()}
fig, A = plt.subplots(6, 2, figsize=(19, 31), facecolor=pt.BG); fig.subplots_adjust(left=.04, right=.985, top=.95, bottom=.02, hspace=.26, wspace=.11); fig.text(.04, .983, "Your 12 calls, with what happened next", color=pt.INK, fontsize=22, weight="bold", va="center"); fig.text(.04, .968, "Dotted line = entry day. Yellow dot = part sold at a target. Red line = stop, red cross = stopped out.", color=pt.MUT, fontsize=13, va="center")
for n, ax in zip(range(1, 13), A.T.ravel()):
    x = M[n]; r = x["r"]; after(ax, x, 90, 92); y = "skip" if n in bl.SKIP else "take"; ax.set_title(f"{n}. {r['name']} {'LONG' if r['side'] > 0 else 'SHORT'}  {r['date']:%d %b %Y}   you: {y}   result {R[n]:+.1f}R", color=pt.UP if R[n] > 0 else pt.DN, fontsize=14, loc="left", weight="bold")
fig.savefig(f"{OUT}/marked.png", dpi=72, facecolor=pt.BG); plt.close(fig)
J = [j for j in np.where((T.side < 0) & (T.run5 > 1.7) & T.closed)[0]]; c = 5; rows = -(-len(J) // c); fig, A = plt.subplots(rows, c, figsize=(24, 3.5 * rows + 1.4), facecolor=pt.BG); top = 1 - 1.55 / (3.5 * rows + 1.4); fig.subplots_adjust(left=.03, right=.99, top=top, bottom=.015, hspace=.33, wspace=.2); t = T.loc[J].R
fig.text(.03, 1 - .45 / (3.5 * rows + 1.4), f"Every short after a fast rise into the high: {len(J)} trades, {t.sum():+.0f}R", color=pt.INK, fontsize=23, weight="bold", va="center"); fig.text(.03, 1 - .95 / (3.5 * rows + 1.4), "The kind you skipped. Fast = rose more than 1.7 average days' range in 5 days. Dotted line = entry, yellow dot = part sold, red cross = stopped out.", color=pt.MUT, fontsize=14, va="center"); [a.axis("off") for a in A.ravel()[len(J):]]
for j, ax in zip(J, A.ravel()): x = D[j]; y = T.R[j]; after(ax, x, 45, 60, True); ax.tick_params(labelsize=8.5); ax.set_title(f"{x['r']['name']} {x['r']['date']:%d %b %Y}  {y:+.1f}R" + (f"  (your {T.no[j]})" if T.no[j] else ""), color=pt.UP if y > 0 else pt.DN, fontsize=12, loc="left", weight="bold")
fig.savefig(f"{OUT}/fast_shorts.png", dpi=66, facecolor=pt.BG); print(len(J), round(t.sum(), 1), "winners", int((t > 0).sum()), "| 12:", {n: round(v, 1) for n, v in sorted(R.items())})
