"""The latest failed auctions after 3+ touches, whatever they did next.   draw.py out.png"""
import sys, pickle; sys.path.insert(0, "research/touches")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, lines as L
o = {}
for f in ("data/regime.pkl", "data/regime_rep.pkl"): o.update(pickle.load(open(f, "rb")))
E = []
for k, x in L.load().items():
    for e in L.events(x):
        if e[0] == 1 and e[1] >= 3: E.append((o[k]["d"].datetime.iloc[int(e[6])], k, e))
E = sorted(E, key=lambda v: v[0])[-6:]; fig, ax = plt.subplots(3, 2, figsize=(17, 14), facecolor="#131722")
for a, (t, k, e) in zip(ax.flat, E):
    d = o[k]["d"]; s, z, i0 = e[5], int(e[6]), int(e[7]); y, fl = np.exp(s * e[8]), np.exp(s * e[9]); h, l = d.high.values, d.low.values
    hit = np.where(l[z + 1:z + 251] <= fl if s > 0 else h[z + 1:z + 251] >= fl)[0]; end = min(len(d) - 1, z + (int(hit[0]) + 8 if len(hit) and e[2] else 45)); b0 = max(0, i0 - 12); a.set_facecolor("#131722")
    for i in range(b0, end + 1): c = "#26a69a" if d.close[i] >= d.open[i] else "#ef5350"; a.plot([i, i], [l[i], h[i]], c=c, lw=.9); a.plot([i, i], [d.open[i], d.close[i]], c=c, lw=3)
    a.plot([i0, end], [y, y], c="#ffa726", lw=2); a.plot([i0, end], [fl, fl], c="#4c9aff", lw=1.6, ls="--"); a.axvline(z, c="#fff", lw=1, ls=":")
    a.set_title(f"{k}: {int(e[1])} touches of {'resistance' if s > 0 else 'support'}, closed back inside {t:%d %b %Y}  ->  {'FULL TURN' if e[2] else 'no full turn'}", color="#22c55e" if e[2] else "#ff8a80", fontsize=12)
    q = range(b0, end, max(1, (end - b0) // 7)); a.set_xticks(list(q), [f"{d.datetime[i]:%d %b %y}" for i in q], fontsize=9); a.tick_params(colors="#8b909c"); [v.set_color("#2a2e39") for v in a.spines.values()]
fig.text(.5, .985, "Orange = the line, blue dashes = the far side, white dots = the day price closed back inside", color="#d1d4dc", ha="center", fontsize=13); plt.tight_layout(rect=(0, 0, 1, .975)); plt.savefig(sys.argv[1], dpi=80)
