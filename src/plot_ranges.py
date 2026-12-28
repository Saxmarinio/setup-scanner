#!/usr/bin/env python3
"""Picture of what the range engine saw, as it saw it. Two PNGs:
  <out>_history.png  every range since --since, with the edges as KNOWN each day
  <out>_now.png      the live range with its levels, fork and plans

  python src/plot_ranges.py BTCUSDT out/btc --since 2026-06-01
"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, yaml
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(__file__))
from detectors import noodle, pitchfork as pf, range_system as rs, ranges as rg
from fetch import crypto

UP, DN, INK, DIM, BLUE, AMB, VIO = "#26a69a", "#ef5350", "#e4e7ee", "#8b909c", "#4c9aff", "#ffa726", "#d58cff"
plt.rcParams.update({"figure.facecolor": "#131722", "axes.facecolor": "#131722", "text.color": INK, "axes.labelcolor": DIM,
                     "xtick.color": DIM, "ytick.color": DIM, "axes.edgecolor": "#2a2e39", "grid.color": "#20242f",
                     "font.size": 11, "font.family": ["Segoe UI", "DejaVu Sans"]})


def candles(ax, d, i0):
    for i in range(i0, len(d)):
        o, h, l, c = (float(d[k].iloc[i]) for k in ("open", "high", "low", "close"))
        col = UP if c >= o else DN
        ax.vlines(i, l, h, color=col, lw=1, zorder=4)
        ax.add_patch(Rectangle((i - .33, min(o, c)), .66, max(abs(c - o), 1), color=col, zorder=5, lw=0))


def dates(ax, d, i0, i1, step):
    t = list(range(len(d) - 1, i0 - 1, -step))
    ax.set_xticks(t, [d.datetime.iloc[i].strftime("%d %b").lstrip("0") for i in t]); ax.set_xlim(i0 - 1, i1)


def spread(ys, gap):
    """Nudge sorted label heights apart so they never overlap."""
    ys = list(ys)
    for _ in range(300):
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < gap:
                m = (ys[i] + ys[i - 1]) / 2; ys[i - 1], ys[i] = m - gap / 2, m + gap / 2
    return ys


def history(d, A, i0, out, sym):
    R, n = A["engine"], len(d)
    fig, (ax, cx) = plt.subplots(2, 1, figsize=(20, 12), dpi=100, sharex=True, gridspec_kw=dict(height_ratios=[4.2, 1], hspace=.05))
    fig.subplots_adjust(left=.045, right=.985, top=.9, bottom=.045)
    lo, hi = d.low.iloc[i0:].min(), d.high.iloc[i0:].max(); H = hi - lo
    ax.set_ylim(lo - .13 * H, hi + .13 * H); ax.grid(True); candles(ax, d, i0)
    day = lambda i: d.datetime.iloc[i].strftime("%d %b").lstrip("0")
    k = 0
    for r in R["ranges"]:
        end = r["end_i"] if r["end_i"] is not None else n - 1
        if end < i0: continue
        k += 1
        ax.add_patch(Rectangle((r["start_i"], r["lo"]), end - r["start_i"], r["hi"] - r["lo"], fc=BLUE, alpha=.08, zorder=1, lw=0))
        ax.add_patch(Rectangle((r["start_i"], r["lo"]), end - r["start_i"], r["hi"] - r["lo"], fill=False, ec=BLUE, alpha=.55, ls=(0, (4, 3)), zorder=2, lw=1))
        days = (d.datetime.iloc[end] - d.datetime.iloc[r["start_i"]]).days
        ax.text((r["start_i"] + end) / 2, r["hi"] + .045 * H,
                f"Range {k}: {r['lo']:,.0f} – {r['hi']:,.0f}\n{(r['hi'] / r['lo'] - 1) * 100:.0f}% tall, {days} days" + (" so far" if r["brk_i"] is None else ""),
                ha="center", va="bottom", fontsize=12, fontweight="bold", zorder=9)
        marks = [(r["form_i"], "F"), (r["est_i"], "E")] + ([(r["conf_i"], "C")] if r["conf_i"] else [])
        for i, m in marks:
            ax.vlines(i, r["lo"] - .03 * H, r["hi"], color=INK, lw=.8, ls=":", alpha=.6, zorder=3)
            ax.text(i, r["lo"] - .035 * H, m, ha="center", va="top", fontsize=10, fontweight="bold", color="#131722", zorder=9,
                    bbox=dict(boxstyle="round,pad=.22", fc={"F": AMB, "E": BLUE, "C": UP}[m], ec="none"))
        for b in r["breaks"]:
            if b["result"] == "failed" and len(b["path"]) < 3 and b["i"] < i0: continue
            bad, e = b["result"] == "failed", b["hi"] if b["dir"] > 0 else b["lo"]
            col = AMB if bad else (UP if b["dir"] > 0 else DN)
            ax.plot(b["i"], d.close.iloc[b["i"]], marker="^" if b["dir"] > 0 else "v", ms=13, color=col, mec="#131722", zorder=10)
            ax.annotate(f"{day(b['i'])}: closes {'above' if b['dir'] > 0 else 'below'} {e:,.0f}" + ("\nbreak fails, range resumes" if bad else "\nbreak holds"),
                        (b["i"], d.close.iloc[b["i"]]), xytext=(-14, -44 if b["dir"] < 0 else 20), textcoords="offset points", ha="right", color=col, fontsize=10.5, zorder=11)
            x, y = zip(*b["path"])
            cx.plot(x, y, color=col, lw=2, marker="o", ms=3.5)
            cx.text(x[-1] + .6, y[-1], str(y[-1]), color=col, fontsize=10, va="center")
    s = slice(i0, n); x = np.arange(i0, n)
    ax.step(x, R["box_hi"][s], where="mid", color=BLUE, lw=2.2, zorder=6); ax.step(x, R["box_lo"][s], where="mid", color=BLUE, lw=2.2, zorder=6)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    cx.axhline(50, color="#3a4050", lw=1, ls="--"); cx.set_ylim(-6, 106); cx.set_ylabel("Break confidence"); cx.grid(True)
    dates(cx, d, i0, n + 3, 14)
    fig.text(.045, .967, f"{sym.replace('USDT', '')} daily: what the range engine saw", fontsize=19, fontweight="bold")
    fig.text(.045, .93, "Solid blue = the edges as known on that day. Dashed box = the finished range.   F forming (8% off a wick)    E established (both edges known)    C confirmed (third turn inside)    ▲▼ first close outside", fontsize=11.5, color="#b6bcc8")
    fig.savefig(out + "_history.png"); plt.close(fig)


def now(d, A, out, sym):
    r, n, a = A["engine"]["active"], len(d), A["atr"]
    if not r: return print("no live range to draw")
    i0, i1, H = r["start_i"] - 9, n + 9, r["hi"] - r["lo"]
    fig, axs = plt.subplots(3, 1, figsize=(20, 13), dpi=100, sharex=True, gridspec_kw=dict(height_ratios=[5, .9, .9], hspace=.05))
    ax = axs[0]; fig.subplots_adjust(left=.045, right=.80, top=.9, bottom=.04)
    y0, y1 = r["lo"] - .2 * H, r["hi"] + .3 * H
    ax.set_ylim(y0, y1); ax.grid(True); candles(ax, d, i0)
    ax.add_patch(Rectangle((r["start_i"], r["lo"]), i1 - r["start_i"], H, fc=BLUE, alpha=.08, ec=BLUE, lw=0, zorder=1))
    nd = noodle.money_noodle(d); x = np.arange(i0, n)
    ax.fill_between(x, nd["lower"].iloc[i0:], nd["upper"].iloc[i0:], color="#b388ff", alpha=.22, zorder=2, lw=0)
    lab = [(r["hi"], "range high", BLUE), (r["lo"], "range low", BLUE)] + [(r["lo"] + f * H, f"{f:g}", "#a9bbd8") for f in rs.FIBS] + [(A["price"], "price now", "#ffffff")]
    for y, t, c in lab: ax.hlines(y, i0 if t == "price now" else r["start_i"], i1, color=c, lw=2 if "range" in t else 1.1, ls=":" if t == "price now" else "-" if "range" in t or t == "0.5" else "--", zorder=3)
    for z in A["levels"]:
        if not (z["hi"] > y0 and z["lo"] < y1): continue
        c = UP if z["side"] > 0 else DN
        if z["group"] in ("fvg", "order block"):
            ob = z["group"] == "order block"
            ax.add_patch(Rectangle((max(i0, z["i"]), z["lo"]), i1, z["hi"] - z["lo"], fc=c, alpha=.10, zorder=1.5, ec=c, lw=1.2 if ob else 0))
            ax.text(i1 - .3, min(z["hi"], y1) - .012 * H, z["label"], color=c, fontsize=9.5, ha="right", va="top", zorder=8)
        elif z["group"] not in ("pitchfork", "noodle D", "noodle 4H"):
            ax.hlines(z["lo"], i0, i1, color="#ffd54f", lw=1.2, zorder=3); lab.append((z["lo"], z["label"], "#ffd54f"))
    for nm, c in (("range", AMB), ("macro", VIO)):
        g = A["forks"].get(nm)
        if not g: continue
        X = np.array([max(i0, g["x0"]), i1])
        for ln, w in (("upper", 1.3), ("uq", 1), ("median", 2.2), ("lq", 1), ("lower", 1.3)):
            Y = np.array([pf.at(g, ln, v) for v in X]); ax.plot(X, Y, color=c, lw=w, ls="--" if ln in ("uq", "lq") else "-", alpha=.85, zorder=3)
            e = pf.at(g, ln, i1)
            if y0 < e < y1: lab.append((e, f"{nm} fork {dict(uq='upper qtr', lq='lower qtr').get(ln, ln)}", c))
    for p in A["plans"]:
        if p["system"] != "range": continue
        c = UP if p["side"] > 0 else DN
        ax.plot(n + 1.2, p["entry"], marker=">" if p["side"] > 0 else "<", color=c, ms=12, zorder=9)
    lab.sort(); ys = spread([v[0] for v in lab], (y1 - y0) / 44)
    for (v, t, c), y in zip(lab, ys):
        ax.annotate(f"{v:,.0f}  {t}", (i1, v), xytext=(i1 + .7, y), textcoords="data", color=c, fontsize=11, va="center", annotation_clip=False,
                    fontweight="bold" if t in ("range high", "range low", "price now") else "normal", arrowprops=dict(arrowstyle="-", color=c, lw=.7, alpha=.6))
    for k in (30, 60):
        if r["start_i"] + k < i1 and sym == "BTCUSDT":
            ax.axvline(r["start_i"] + k, color=AMB, ls=":", lw=1.4); ax.text(r["start_i"] + k, y0 + .02 * H, f" day {k}", color=AMB, va="bottom")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    for q, ser, lv, nm in ((axs[1], [("RSI", "#b388ff")], (30, 70), "RSI 14"), (axs[2], [("DSS", BLUE), ("Ehlers stoch", AMB)], (20, 80), "DSS / Ehlers")):
        for k, c in ser: q.plot(x, A["series"][k][i0:], color=c, lw=1.8, label={"DSS": "DSS Bressert", "Ehlers stoch": "Ehlers stochastic"}.get(k, k))
        for v in lv: q.axhline(v, color="#3a4050", ls="--", lw=1)
        q.set_ylim(-3, 103); q.set_ylabel(nm)
        if len(ser) > 1: q.legend(loc="lower left", frameon=False, ncol=2, fontsize=10)
    dates(axs[2], d, i0, i1, 4)
    b = A["bias"]; tf = "  ".join(f"{k} {'green' if v > 0 else 'red'}" for k, v in b["tf"].items() if v)
    fig.text(.045, .967, f"{sym.replace('USDT', '')} live range: {r['lo']:,.0f} – {r['hi']:,.0f}, day {A['age']}", fontsize=19, fontweight="bold")
    fig.text(.045, .932, f"Last closed candles: {tf}, so the bias is {b['word']}.   Arrows on the right of price = entry levels (green long, red short).", fontsize=12, color="#b6bcc8")
    fig.savefig(out + "_now.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("symbol"); ap.add_argument("out"); ap.add_argument("--since", default="2026-06-01")
    a = ap.parse_args(); cfg = yaml.safe_load(open("config/ranges.yaml", encoding="utf-8"))
    d, w, h = (crypto.klines(a.symbol, t) for t in ("1d", "1w", "4h")); d = d.reset_index(drop=True)
    b = rg.bounce_series(d, mult=cfg["bounce_atr_mult"], fixed=cfg["bounce_btc"] if a.symbol == "BTCUSDT" else None)
    A = rs.assess(a.symbol, d, w, h, b, cfg)
    history(d, A, int((d.datetime >= a.since).values.argmax()), a.out, a.symbol); now(d, A, a.out, a.symbol)
    for p in A["plans"]: print(p["name"], p["side"], round(p["entry"]), round(p["sl"]), p["state"], p["turned"], p["score"], [(t["label"], round(t["p"]), t["rr"]) for t in p["tps"]])
    print("price", A["price"], "last daily", d.datetime.iloc[-1])
