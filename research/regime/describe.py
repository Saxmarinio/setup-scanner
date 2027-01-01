"""Describe the volatility series. No range outcome is read here."""
import pickle, sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, vol_regime as vr
o = pickle.load(open("data/regime.pkl", "rb")); M = {}
def spells(b):
    b = b.dropna(); k = (b != b.shift()).cumsum(); g = b.groupby(k); return pd.DataFrame(dict(v=g.first(), n=g.size()))
for k, x in o.items():
    m = M[k] = vr.measures(x["iv"], x["d"].set_index("datetime").close); print(f"\n== {k}  {len(m)} days")
    for c in ("iv", "rv", "vrp", "rank"):
        s = m[c].dropna(); q = s.quantile([.05, .25, .5, .75, .95]).round(1).tolist(); ac = [round(s.autocorr(l), 2) for l in (1, 7, 30, 90)]; print(f"{c:5s} n={len(s)} mean {s.mean():6.1f}  5/25/50/75/95% {q}  autocorr 1/7/30/90d {ac}")
    for n, b in (("rank>50", (m["rank"] > 50).where(m["rank"].notna())), ("vrp<0", (m.vrp < 0))):
        p = spells(b.astype(float)); t = p[p.v == 1]; u = p[p.v == 0]; yrs = len(b.dropna()) / 365
        print(f"{n:8s} on {100 * b.dropna().mean():.0f}% of days | flips {len(p) - 1} = {(len(p) - 1) / yrs:.1f} a year | spell length on: median {t.n.median():.0f} mean {t.n.mean():.0f} max {t.n.max()} | off: median {u.n.median():.0f} mean {u.n.mean():.0f} max {u.n.max()} | spells under 4 days {100 * (p.n < 4).mean():.0f}% | effective n ~ {len(p)}")
        print("          by year", {int(y): f"{100 * v:.0f}%" for y, v in b.dropna().astype(float).groupby(b.dropna().index.year).mean().items()})
    print("rank vs vrp corr", round(m["rank"].corr(m.vrp), 2), " vrp vs rv", round(m.vrp.corr(m.rv), 2), " iv vs rv", round(m.iv.corr(m.rv), 2), " last day", m.iloc[-1].round(1).to_dict())
a, b = M["BTC"], M["ETH"]; print("\nBTC vs ETH: iv", round(a.iv.corr(b.iv), 2), "vrp", round(a.vrp.corr(b.vrp), 2), "rank", round(a["rank"].corr(b["rank"]), 2), "| same vrp sign", round(((a.vrp < 0) == (b.vrp < 0)).mean(), 2))
