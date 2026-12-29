#!/usr/bin/env python3
"""Zoomed-out setups (results hidden), worked tickets, and today's map.   plot_tickets.py bars.pkl tickets.pkl outdir"""
import pickle, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
import liquid as lq, liquid_ticket as lt, edge_ticket as et
from detectors import living_range as lr
UP, DN, INK, MUT, YEL, BG, PAN = "#26a69a", "#ef5350", "#e6e6e6", "#9aa0a8", "#ffd54a", "#0e1013", "#14161a"
FIB = ((1, INK), (.69, "#4caf50"), (.5, "#ff5252"), (.31, "#4caf50"), (0, INK)); fm = lambda v: f"{v:,.0f}"
o = pickle.load(open(sys.argv[1], "rb")); D, w_, cuts = pickle.load(open(sys.argv[2], "rb")); OUT = sys.argv[3]; B = {}
for k in ("BTC", "ETH"): d = lq.daily(o[k]); Z, done = lq.ranges(d, k, lt.MULT); B[k] = (d, Z, done, md.date2num(d.datetime))

def candles(ax, d, X, a, b, lw):
    q = slice(a, b); c = np.where(d.close >= d.open, UP, DN)[q]; ax.vlines(X[q], d.low[q], d.high[q], color=c, lw=lw); ax.bar(X[q], np.maximum(abs(d.close - d.open), d.close * 1e-3)[q], .72, bottom=np.minimum(d.open, d.close)[q], color=c)
def dress(ax, lo, hi, n=7):
    ax.set_facecolor(PAN); ax.set_yscale("log"); ax.set_ylim(lo, hi); ax.tick_params(colors=MUT, labelsize=10); [v.set_color("#2a2e35") for v in ax.spines.values()]; ax.yaxis.set_major_locator(plt.MaxNLocator(n)); ax.yaxis.set_minor_locator(plt.NullLocator()); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fm(v))); ax.grid(color="#20242a", lw=.6)
def before(k, i):
    """Finished ranges whose break was already confirmed by day i."""
    return [x for x in B[k][2] if "conf" in x and x["conf"] <= i and x["end"] - x["start"] >= 10]
def wide(ax, k, i, st, lo, hi, end, back=420, pre=200):
    d, Z, done, X = B[k]; a = max(0, min(i - back, st - pre)); candles(ax, d, X, a, end + 1, .9); y0, y1 = min(d.low[a:end + 1].min(), lo), max(d.high[a:end + 1].max(), hi); e = X[end] + (end - a) * .06; dress(ax, y0 * .96, y1 * 1.04)
    for x in before(k, i):
        if x["end"] > a: s = max(x["start"], a); ax.fill_between([X[s], X[x["end"]]], x["lo"], x["hi"], color="#7986cb", alpha=.10, lw=0); ax.plot([X[s], X[x["end"]], X[x["end"]], X[s], X[s]], [x["lo"], x["lo"], x["hi"], x["hi"], x["lo"]], color="#7986cb", lw=.8, alpha=.6)
    ax.fill_between([X[st], X[i]], lo, hi, color=YEL, alpha=.06, lw=0)
    for f, c in FIB: y = lr.fib(lo, hi, f); ax.plot([X[st], e], [y, y], color=c, lw=1.2, alpha=.85); ax.text(e, y, f" {f:g}   {fm(y)}", color=c, fontsize=9.5, va="center")
    ax.set_xlim(X[a] - 2, e + (end - a) * .085); ax.xaxis.set_major_locator(md.MonthLocator(interval=max(1, (end - a) // 270 + 1))); ax.xaxis.set_major_formatter(md.DateFormatter("%b %y")); return X, d
def ladder(ax, r, ys=None):
    s = r["side"]; stop = r["e"] - s * r["S"]; return stop

def blind(k, seed, first):
    Q = [x for x in D if x["r"]["name"] == k and x["r"]["date"] < pd.Timestamp("2026-10-01") and x["r"]["i"] > 330]; idx = np.sort(np.random.default_rng(seed).choice(len(Q), 6, replace=False)); fig = plt.figure(figsize=(18, 30), facecolor=BG); G = fig.add_gridspec(6, 2, width_ratios=[3.6, 1], left=.045, right=.985, top=.945, bottom=.02, hspace=.24, wspace=.13)
    fig.text(.045, .981, f"{k}: would you take it?  Results hidden", color=INK, fontsize=22, weight="bold", va="center"); fig.text(.045, .963, "Left: up to 14 months of daily candles. Yellow = the range as the code saw it that day, blue = earlier ranges. Right: last 40 days. Yellow arrow = entry, red line = stop.", color=MUT, fontsize=12.5, va="center"); keep = []
    for n, j in enumerate(idx):
        r = Q[j]["r"]; i, s = r["i"], r["side"]; st = r["start"]; ax = fig.add_subplot(G[n, 0]); X, d = wide(ax, k, i, st, r["lo"], r["hi"], i); stop = r["e"] - s * r["S"]; ax.plot(X[i] + 5, r["e"], "<", ms=12, color=YEL, zorder=6); ax.set_title(f"{first + n}. {k} {'LONG' if s > 0 else 'SHORT'}   {r['date']:%d %b %Y}   day {r['age'] + 1} of the range", color=INK, fontsize=14, loc="left", weight="bold")
        z = fig.add_subplot(G[n, 1]); a = i - 40; candles(z, d, X, a, i + 1, 1.4); L, H = min(d.low[a:i + 1].min(), stop), max(d.high[a:i + 1].max(), stop); dress(z, L * .985, H * 1.015, 5); z.plot([X[i] - 6, X[i] + 5], [stop, stop], color=DN, lw=2.2); z.plot(X[i] + 2, r["e"], "<", ms=12, color=YEL, zorder=6)
        for f, c in FIB: y = lr.fib(r["lo"], r["hi"], f); L * .985 < y < H * 1.015 and z.axhline(y, color=c, lw=1, alpha=.8)
        z.set_xlim(X[a] - 1, X[i] + 6); z.xaxis.set_major_locator(md.AutoDateLocator(maxticks=4)); z.xaxis.set_major_formatter(md.DateFormatter("%d %b")); keep.append(Q[j])
    fig.savefig(f"{OUT}/setups_{k}.png", dpi=75, facecolor=BG); plt.close(fig); return keep

def table(ax, x, live=False):
    r, L = x["r"], x["L"]; s = r["side"]; sp = et.SPLIT[x["grade"]]; stop = r["e"] - s * r["S"]; ax.axis("off"); T = lambda a, b, t, c=INK, z=12, **k: ax.text(a, b, t, color=c, fontsize=z, transform=ax.transAxes, va="top", **k); pc = lambda v: "–" if v is None or not np.isfinite(v) else f"{100 * v:.0f}%"
    T(0, 1, f"{'LONG' if s > 0 else 'SHORT'} {r['name']}   {r['date']:%d %b %Y}", z=16, weight="bold"); T(0, .915, f"Entry {fm(r['e'])}     Stop {fm(stop)}  ({100 * r['S'] / r['e']:.1f}% away = 1R)", z=12.5); T(0, .85, f"Risk grade: {x['grade'].upper()}", {"riskier": DN, "normal": YEL, "stronger": UP}[x["grade"]], 12.5, weight="bold")
    c = (0, .235, .40, .52, .66, .80, .94); [T(a, .765, h, MUT, 10) for a, h in zip(c, ("Target", "Price", "Pays", "Chance", "BD week", "BD month", "Sell"))]
    for n, u in enumerate(et.LV): y = .705 - .072 * n; f = u if s > 0 else 1 - u; lab = {.31: f"TP1  {f:.2g}", .5: "TP2  0.5", 1.: f"TP3  {'high' if s > 0 else 'low'}", 1.5: "Runner"}[u]; [T(a, y, t, k, 11.5, weight=w) for a, t, k, w in zip(c, (lab, fm(lt.target(r, u)[0]), f"{x['ts'][n]:.1f}R", pc(x["p"][n]), pc(L["w"][u]), pc(L["m"][u]), f"{100 * sp[n]:.0f}%"), (INK, INK, INK, INK, MUT, MUT, YEL), ("normal",) * 6 + ("bold",))]
    T(0, .405, f"Brighter Data, chance the stop price trades by period end:\nweek {pc(L['ws'])}, month {pc(L['ms'])}", MUT, 10.5); return T
def result(x):
    sp = np.array(et.SPLIT[x["grade"]]); return float(np.array(x["one"]) @ sp)
def tickets(P, name, title):
    fig = plt.figure(figsize=(19, 6.6 * len(P) + 1), facecolor=BG); G = fig.add_gridspec(len(P), 2, width_ratios=[2.2, 1], left=.04, right=.985, top=1 - 1 / (6.6 * len(P) + 1), bottom=.03, hspace=.2, wspace=.13); fig.text(.04, 1 - .4 / (6.6 * len(P) + 1), title, color=INK, fontsize=20, weight="bold", va="center")
    for n, x in enumerate(P):
        r = x["r"]; k, s, i = r["name"], r["side"], r["i"]; d, Z, done, X = B[k]; last = max([v for v in x["days"] if v is not None] + [0]); per = 6; stopd = i + 1 + x["stopped"] // per if x["stopped"] < 9999 else i + 91; end = min(len(d) - 1, i + 91, max(stopd, i + 15) + 5); ax = fig.add_subplot(G[n, 0]); wide(ax, k, i, r["start"], r["lo"], r["hi"], end, back=300, pre=120); stop = r["e"] - s * r["S"]; e = X[min(end, stopd)]
        ax.plot([X[i], e], [stop, stop], color=DN, lw=2.2); ax.plot(X[i], r["e"], ">", ms=11, color=YEL, zorder=7)
        for u, t, h, dd, v in zip(et.LV, x["ts"], x["hit"], x["days"], et.SPLIT[x["grade"]]):
            y = lt.target(r, u)[0]
            if h and v: ax.plot(X[min(i + 1 + dd // per, end)], y, "o", ms=10, color=YEL, mec=BG, mew=1.5, zorder=8); ax.annotate(f"sell {100 * v:.0f}%", (X[min(i + 1 + dd // per, end)], y), xytext=(-9, -4), textcoords="offset points", color=YEL, fontsize=10.5, ha="right", weight="bold")
        if x["stopped"] < 9999: ax.plot(X[min(stopd, end)], stop, "x", ms=11, mew=3, color=DN, zorder=8)
        T = table(fig.add_subplot(G[n, 1]), x); R = result(x); T(0, .27, f"What happened: {R:+.1f}R", UP if R > 0 else DN, 14, weight="bold")
        T(0, .20, "\n".join(f"{('TP1', 'TP2', 'TP3', 'Runner')[j]} {'hit after ' + str(max(1, dd // per + 1)) + ' days' if h else 'not hit'}" for j, (h, dd) in enumerate(zip(x["hit"], x["days"])) if et.SPLIT[x["grade"]][j]), MUT, 10.5); T(.55, .20, "Yellow dot = part sold\nRed cross = rest stopped out", MUT, 10.5)
    fig.savefig(f"{OUT}/{name}.png", dpi=72, facecolor=BG); plt.close(fig)

def maybe(k, s):
    """The ticket if price wicks half a percent past this edge and the day closes half a percent back inside."""
    d, Z, done, X = B[k]; T, *_ = lq.book(k, o[k], lt.MULT, pct=et.STOP); i = len(d) - 1; z = Z[i]; E = z["lo"] if s > 0 else z["hi"]; e = E * (1 + s * .005); S = abs(e - E * (1 - s * .005) * (1 - s * et.STOP)); a = float((d.high - d.low).rolling(14).mean().iloc[-1]); W = np.log(z["hi"] / z["lo"])
    r = dict(name=k, cls="crypto", date=d.datetime[i], i=i, side=s, e=e, S=S, lo=z["lo"], hi=z["hi"], start=z["start"], age=z["age"], phase=z["phase"], slope=z["shape"] * s, stop_atr=S / a, height=W / float(np.log(1 + lq.swing(d, k, lt.MULT))[i]), dss=50, ehl=50); nan = dict.fromkeys(lt.LV, np.nan); L = dict(w=nan, m=nan, ws=np.nan, ms=np.nan)
    x = dict(r=r, L=L, ts=[lt.target(r, u)[1] for u in et.LV]); x["rows"] = [et.feats(r, u, t, L) for u, t in zip(et.LV, x["ts"])]; x["p"] = et.chance(x, w_); x["grade"] = et.grade(x["p"][0], cuts); return x
def today():
    fig = plt.figure(figsize=(19, 17), facecolor=BG); G = fig.add_gridspec(2, 2, width_ratios=[2.1, 1], left=.04, right=.985, top=.94, bottom=.03, hspace=.16, wspace=.13); fig.text(.04, .975, f"BTC and ETH now, {o['BTC'].datetime.iloc[-1]:%d %b %Y}: the system's tickets", color=INK, fontsize=20, weight="bold", va="center")
    for n, k in enumerate(("BTC", "ETH")):
        d, Z, done, X = B[k]; i = len(d) - 1; z = Z[i]; ax = fig.add_subplot(G[n, 0]); wide(ax, k, i, z["start"], z["lo"], z["hi"], i); c = float(d.close[i]); ax.set_title(f"{k} {fm(c)}.  Range {fm(z['lo'])} to {fm(z['hi'])}, day {(d.datetime[i] - d.datetime[z['start']]).days + 1}, price at {lr.pos(z['lo'], z['hi'], c):.2f}", color=INK, fontsize=14, loc="left", weight="bold")
        live = [x for x in D if x["r"]["name"] == k and x["open"] and x["stopped"] == 9999 and x["r"]["start"] == z["start"]]; H = G[n, 1].subgridspec(2, 1, hspace=.02)
        for v, (x, t) in enumerate([(live[-1], "OPEN NOW") if live else (maybe(k, -1), "WAITING, if the high rejects"), (maybe(k, 1), "WAITING, if the low rejects")]):
            a = fig.add_subplot(H[v]); a.axis("off"); r = x["r"]; s = r["side"]; sp = et.SPLIT[x["grade"]]; T = lambda q, y, w, c_=INK, f=11, **g: a.text(q, y, w, color=c_, fontsize=f, transform=a.transAxes, va="top", **g); T(0, .97, f"{'LONG' if s > 0 else 'SHORT'} {k}   {t}", UP if s > 0 else DN, 14, weight="bold"); T(0, .84, f"Entry {'' if t[0] == 'O' else 'about '}{fm(r['e'])}   Stop {fm(r['e'] - s * r['S'])}   1R = {100 * r['S'] / r['e']:.1f}%   Grade: {x['grade']}"); cc = (0, .30, .47, .62, .76, .90); hd = ("Target", "Price", "Pays", "Chance", "BD month", "Sell"); [T(q, .72, w, MUT, 9.5) for q, w in zip(cc, hd)]
            for m, u in enumerate(et.LV): f = u if s > 0 else 1 - u; b = x["L"]["m"][u]; [T(q, .64 - .105 * m, w, c_, 11, weight="bold" if q == .90 else "normal") for q, w, c_ in zip(cc, ({.31: f"TP1  {f:.2g}", .5: "TP2  0.5", 1.: "TP3  " + ("high" if s > 0 else "low"), 1.5: "Runner"}[u], fm(lt.target(r, u)[0]), f"{x['ts'][m]:.1f}R", f"{100 * x['p'][m]:.0f}%", "–" if not np.isfinite(b) else f"{100 * b:.0f}%", f"{100 * sp[m]:.0f}%"), (INK, INK, INK, INK, MUT, YEL))]
            print(k, t, s, x["grade"], "entry %.0f stop %.0f" % (r["e"], r["e"] - s * r["S"]), [round(lt.target(r, u)[0]) for u in et.LV], np.round(x["p"], 2), str(r["date"])[:10])
    fig.savefig(f"{OUT}/today.png", dpi=72, facecolor=BG); plt.close(fig)
def tradfi():
    K = ("GOLD", "SILVER", "OIL", "S&P 500"); fig, A = plt.subplots(4, 1, figsize=(18, 25), facecolor=BG); fig.subplots_adjust(left=.045, right=.985, top=.955, bottom=.02, hspace=.16); fig.text(.045, .982, "Same range code on metals, oil and the S&P 500, last four years", color=INK, fontsize=20, weight="bold", va="center"); fig.text(.045, .968, "Blue = finished ranges, yellow = the current one", color=MUT, fontsize=12.5, va="center")
    for ax, k in zip(A, K): d = o[k]; Z, done = lq.ranges(d, k, lt.MULT); B[k] = (d, Z, done, md.date2num(d.datetime)); i = len(d) - 1; z = Z[i]; wide(ax, k, i, z["start"] if z else i, *((z["lo"], z["hi"]) if z else (d.low[i], d.high[i])), i, back=1000); ax.set_title(k, color=INK, fontsize=14, loc="left", weight="bold")
    fig.savefig(f"{OUT}/tradfi.png", dpi=72, facecolor=BG); plt.close(fig)

if __name__ == "__main__":
    K = blind("BTC", 5, 1) + blind("ETH", 6, 7); pickle.dump([(n + 1, x["r"]["name"], x["r"]["date"], result(x)) for n, x in enumerate(K)], open("data/blind_key2.pkl", "wb")); print("ranges:", {k: (int(np.median([x["end"] - x["start"] for x in B[k][2] if "conf" in x])), len(B[k][2])) for k in B})
    shut = [x for x in D if x["r"]["date"] < pd.Timestamp("2026-10-01") and x["r"]["date"] > pd.Timestamp("2022-06-01") and x["r"]["i"] not in {y["r"]["i"] for y in K if y["r"]["name"] == x["r"]["name"]}]; f = lambda k, t: next(x for x in D if x["r"]["name"] == k and x["r"]["date"] == pd.Timestamp(t))
    big = f("BTC", "2026-09-22"); mid = [x for x in shut if x["r"]["name"] == "ETH" and x["hit"][1] and not x["hit"][2]][-1]; rng = np.random.default_rng(3); lose = [x for x in shut if x["r"]["name"] == "BTC" and not x["hit"][0] and x["grade"] == "stronger"]; strong = [x for x in shut if x["r"]["name"] == "ETH" and x["grade"] == "stronger" and x["hit"][2]][-1]
    P = [big, mid, lose[int(rng.integers(len(lose)))], strong]; tickets(P[:2], "tickets_1", "Worked tickets: a big winner and a part winner"); tickets(P[2:], "tickets_2", "Worked tickets: a loser and a stronger-graded trade"); today()
    tradfi(); Q = [x for x in D if x['r']['date'] < pd.Timestamp('2026-10-01')]; y = np.array([result(x) for x in Q]); run = best = 0
    for v in y: run = run + 1 if v <= 0 else 0; best = max(best, run)
    yr = pd.Series(y).groupby([x['r']['date'].year for x in Q]).agg(['sum', 'size']).round(1); print('longest losing run', best, '| total %.0fR, top ten trades %.0fR' % (y.sum(), np.sort(y)[-10:].sum())); print(yr.T.to_string())
