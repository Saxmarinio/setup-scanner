#!/usr/bin/env python3
"""Draw trade tickets for BTC exactly as they would have printed at a given moment.  show_ticket.py inside_odds.pkl edge_odds.pkl recent.pkl older.pkl outdir"""
import pickle, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import Rectangle
import backtest_plan as bp, target_odds as to, ticket as tk, edge_odds as eo
from backtest_living import visits
from detectors import living_range as lr, oscillators as osc
UP, DN, INK, MUT, YEL, BLU = "#26a69a", "#ef5350", "#e6e6e6", "#8a8f98", "#ffd54a", "#5b9bff"; W3 = (.5, .25, .25)
NM = dict(fib="fib", ob="order block", wicks="stacked wicks", equal="equal highs/lows", ma="moving average", noodle="noodle", open="period open", edge="range edge")

def plan(q, sym, wi, we):
    """Tickets from the bars in q and nothing later. Returns (state, tickets)."""
    q = q.reset_index(drop=True); full = q.datetime.iloc[-1].hour == 20; d = to.frame(q); D = len(d) - 1 if full else len(d) - 2
    b = np.broadcast_to(bp.rg.bounce_series(d, mult=bp.CFG["bounce_atr_mult"], fixed=.08 if sym == "BTCUSDT" else None), len(d)); o, h, l, c = (d[k].values for k in ("open", "high", "low", "close")); Z, _ = lr.run(o[:D + 1], h[:D + 1], l[:D + 1], c[:D + 1], b[:D + 1]); z = Z[D]
    if z is None: return None, []
    Lv, dy = to.Levels(d, sym), to.Day(q); at = Lv.a[D]; lo, hi, n = z["lo"], z["hi"], z["age"]; j = len(q) - 1; px = q.close.iloc[-1]; W = np.log(hi / lo); X = [np.asarray(f(q), float) for f in (osc.dss, osc.ehlers_stoch)]; Y = [np.asarray(f(d.iloc[:D + 1]), float) for f in (osc.dss, osc.ehlers_stoch)]; t4, tD = [bp.turns(x)[-1] for x in X], [bp.turns(x)[-1] for x in Y]
    st = dict(z=z, d=d, D=D, px=px, at=at, to60=60 - n % 60, near30=n >= 25 and (n % 30 >= 25 or n % 30 <= 1)); out = []
    for s in (1, -1):
        if z["out"]: break
        g = lambda v: v if s > 0 else 100 - v; f = lambda u: lr.fib(lo, hi, u) if s > 0 else lr.fib(lo, hi, 1 - u); vis = lambda y: visits(h[z["start"]:D + 1], l[z["start"]:D + 1], y, s, W); lv = lambda: Lv.at(D, lo, hi, z["start"], s); base = dict(side=s, age=n, phase=z["phase"], swing=z["first"] * s < 0, slope=z["shape"] * s, dss4=g(X[0][-1]), ehl4=g(X[1][-1]), dssD=g(Y[0][-1]), ehlD=g(Y[1][-1]), t4=float(sum(v == s for v in t4)), tD=float(sum(v == s for v in tD)))
        E = lo if s > 0 else hi; far = l[D] if s > 0 else h[D]; pz = Z[D - 1]
        if full and s * (c[D] - E) > 0 and s * (f(.31) - c[D]) >= .3 * at and pz is not None and (s * (far - E) < 0 or s * np.log(far / E) < .02 * W or pz["out"] == -s):              # closed back inside at the edge today
            if pz["out"] == -s: k = pz["out_i"]; far = l[k:D + 1].min() if s > 0 else h[k:D + 1].max()
            tr = dict(base, e=px, stop_dist=s * (px - far) + .25 * at, far_dist=s * (f(1.) - px), place="edge", visits=vis(E)); ZN = tk.zones(tr, lv(), dy.near(j, s), at, wi)
            q_ = 1.
            for v in ZN: x = eo.feats(v["T"], tr["stop_dist"] / at, tr["far_dist"] / at, tr["dssD"], tr["ehlD"], tr["tD"], tr["visits"], n, tr["slope"], pz["out"] == -s, sym == "BTCUSDT"); q_ = v["p"] = min(q_, 1 / (1 + np.exp(-(we[0] + sum(a * x[k] for a, k in zip(we[1:], eo.F)))))); v["ev"] = (v["p"] * v["T"] * at - (1 - v["p"]) * tr["stop_dist"]) / tr["stop_dist"]
            out.append(dict(tr, kind="edge", name="Range %s: closed back inside" % ("low" if s > 0 else "high"), Z=ZN, tag=None))
        c_ = [(u, f(u)) for u in (.69, .5, .31) if s * (px - f(u)) > .15 * at]                                                        # nearest resting level on this side
        if z["phase"] == "early" and base["swing"]: c_ = [x for x in c_ if x[0] != .69]                                                # new range: skip the first 0.69, wait for the 0.5
        for u, y in c_[:1]:
            tr = dict(base, e=y, stop_dist=s * (f(1.) - y), far_dist=s * (f(1.) - y), place=f"{u:g}", visits=vis(y)); m = dy.near(j, -s); out.append(dict(tr, kind="limit", name="%g pullback" % (u if s > 0 else round(1 - u, 2)), Z=tk.zones(tr, lv(), dy.near(j, s), at, wi), tag=float(to.Day.share(m, -s, y))))
    for t in out:
        a, b_, e_ = tk.pick(t["Z"], "value", n); P = sorted({id(v): v for v in (a, b_, e_)}.values(), key=lambda v: v["frac"]); wt = W3 if len(P) == 3 else (.5, .5) if len(P) == 2 else (1.,); t["tp"] = list(zip(P, wt)); t["stop"] = t["e"] - t["side"] * t["stop_dist"]; t["ev"] = sum(k * v["ev"] for v, k in t["tp"]) - bp.FEE * t["e"] / t["stop_dist"]
    return st, out

def outcome(q, t, J):
    s, left, got, ev = t["side"], 1., 0., []; tp = list(t["tp"]); tagged = t["kind"] == "edge"; j0 = J
    for j in range(J, min(J + bp.N, len(q))):
        a, b = (q.low[j], q.high[j]) if s > 0 else (q.high[j], q.low[j]); new = False
        if not tagged:
            if s * (a - t["e"]) <= 0: tagged = new = True; j0 = j; ev.append(("in", j, t["e"]))
            else: continue
        if s * (a - t["stop"]) <= 0: got -= left; ev.append(("stop", j, t["stop"])); left = 0; break
        while not new and tp and s * (b - tp[0][0]["y"]) >= 0: v, k = tp.pop(0); got += k * abs(v["y"] - t["e"]) / t["stop_dist"]; left -= k; ev.append((f"TP{len(t['tp']) - len(tp)}", j, v["y"]))
        if not tp: break
    if not tagged: return None, [], j0
    if left > 1e-9: got += left * s * (q.close[j] - t["e"]) / t["stop_dist"]; ev.append(("open", j, q.close[j]))
    return got - bp.FEE * t["e"] / t["stop_dist"], ev, j0

def draw(title, q, J, st, ts, path, after=True):
    z, d, D = st["z"], st["d"], st["D"]; fig = plt.figure(figsize=(17, 6.3 * len(ts) + .9), facecolor="#0e1013"); fig.text(.03, 1 - .32 / fig.get_figheight(), title, color=INK, fontsize=17, weight="bold", va="center"); G = fig.add_gridspec(len(ts), 2, width_ratios=(1.55, 1), left=.045, right=.985, top=1 - .85 / fig.get_figheight(), bottom=.45 / fig.get_figheight(), hspace=.2, wspace=.09); all_ = to.frame(q)
    for n, t in enumerate(ts):
        s = t["side"]; ax = fig.add_subplot(G[n, 0]); ax.set_facecolor("#14161a"); ax.tick_params(colors=MUT); [v.set_color("#2a2e35") for v in ax.spines.values()]; R, ev, j0 = outcome(q, t, J) if after else (None, [], J)
        i1 = int(np.searchsorted(all_.datetime.values, q.datetime[ev[-1][1]].to_datetime64())) + 5 if ev else D + 14; a = max(0, D - min(z["age"], 110) - 6); X = md.date2num(all_.datetime); K = slice(a, min(len(all_), i1)); C = np.where(all_.close >= all_.open, UP, DN); al = np.where(np.arange(len(all_)) > D, .45, 1.)
        for i in range(*K.indices(len(all_))): ax.vlines(X[i], all_.low[i], all_.high[i], color=C[i], lw=1, alpha=al[i]); ax.add_patch(Rectangle((X[i] - .35, min(all_.open[i], all_.close[i])), .7, max(abs(all_.close[i] - all_.open[i]), 1e-3 * all_.close[i]), color=C[i], alpha=al[i], lw=0))
        now = X[D] + .5; x1 = max(X[min(len(all_) - 1, i1 - 1)], now + 12); ax.axvline(now, color=YEL, lw=1, ls="--"); ax.text(now, 1.01, "ticket printed", color=YEL, fontsize=10, transform=ax.get_xaxis_transform(), ha="center")
        for f_, c_ in ((0, INK), (.31, "#4caf50"), (.5, "#ff5252"), (.69, "#4caf50"), (.75, "#4caf50"), (1, INK)): y = lr.fib(z["lo"], z["hi"], f_); ax.plot([X[z["start"]], x1], [y, y], color=c_, lw=.8, alpha=.55); ax.text(X[max(a, z["start"])], y, f"{f_:g} ", color=MUT, fontsize=9, ha="right", va="center")
        for k in range(30, z["age"] + 40, 30): v = X[0] + (d.datetime[z["start"]] - all_.datetime[0]).days + k; (ax.axvline(v, color=BLU if k % 60 == 0 else MUT, lw=1, ls=":", alpha=.6), ax.text(v, .985, f" day {k}", color=BLU if k % 60 == 0 else MUT, fontsize=9, transform=ax.get_xaxis_transform(), va="top")) if X[a] < v < x1 else None
        far = t["tp"][-1][0]["y"]; ax.add_patch(Rectangle((now, min(t["e"], far)), x1 - now, abs(far - t["e"]), color=UP, alpha=.12, lw=0)); ax.add_patch(Rectangle((now, min(t["e"], t["stop"])), x1 - now, t["stop_dist"], color=DN, alpha=.16, lw=0)); ax.plot([now, x1], [t["e"]] * 2, color=YEL, lw=1.6); ax.plot([now, x1], [t["stop"]] * 2, color=DN, lw=1.6)
        for i, (v, k) in enumerate(t["tp"]): ax.plot([now, x1], [v["y"]] * 2, color=UP, lw=1.6); ax.text(x1 + .3, v["y"], f"TP{i + 1}", color=INK, fontsize=10, va="center")
        ax.text(x1 + .3, t["e"], "entry", color=INK, fontsize=10, va="center"); ax.text(x1 + .3, t["stop"], "stop", color=INK, fontsize=10, va="center"); [ax.plot(md.date2num(q.datetime[j]), y, "o", ms=8, color=YEL if k == "in" else UP if k[:2] == "TP" else DN if k == "stop" else MUT, mec="white", zorder=6) for k, j, y in ev]
        ys = np.r_[all_.low[K], all_.high[K], t["stop"], far]; ax.set_ylim(ys.min() * .985, ys.max() * 1.02); ax.set_xlim(X[a] - 4, x1 + 5); ax.set_yscale("log"); ax.yaxis.set_major_locator(plt.MaxNLocator(7)); ax.yaxis.set_minor_locator(plt.NullLocator()); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}")); ax.xaxis.set_major_formatter(md.DateFormatter("%d %b")); ax.xaxis.set_major_locator(md.AutoDateLocator(maxticks=8))
        p = fig.add_subplot(G[n, 1]); p.set_axis_off(); p.set(xlim=(0, 1), ylim=(0, 1)); p.add_patch(Rectangle((0, 0), 1, 1, color="#14161a")); T = lambda x, y, m, c=INK, z_=12, **k: p.text(x, y, m, color=c, fontsize=z_, va="center", **k)
        T(.03, .945, ("LONG" if s > 0 else "SHORT") + "  " + t["name"], UP if s > 0 else DN, 16, weight="bold"); T(.03, .875, "Enter now at the close" if t["kind"] == "edge" else f"Limit order. Chance it tags today: {100 * t['tag']:.0f}%", MUT, 11)
        for i, (a_, b_, c_) in enumerate((("Entry", t["e"], ""), ("Stop", t["stop"], f"{100 * t['stop_dist'] / t['e']:.1f}% away = 1R, leave it there"))): T(.03, .80 - .065 * i, a_, MUT); T(.17, .80 - .065 * i, f"{b_:,.0f}", INK, 14, weight="bold"); T(.40, .80 - .065 * i, c_, MUT, 11)
        [T(x, .655, m, MUT, 10) for x, m in ((.03, "Target"), (.17, "Price"), (.33, "Sell"), (.45, "Pays"), (.58, "Chance"), (.72, "What is there"))]
        for i, (v, k) in enumerate(t["tp"]): y = .595 - .065 * i; T(.03, y, f"TP{i + 1}"); T(.17, y, f"{v['y']:,.0f}", INK, 14, weight="bold"); T(.33, y, f"{100 * k:.0f}%"); T(.45, y, f"{abs(v['y'] - t['e']) / t['stop_dist']:.2f}R"); T(.58, y, f"{100 * v['p']:.0f}%", UP, 14, weight="bold"); K_ = [NM[x] for x in NM if x in v["kinds"]]; T(.72, y, "\n".join(", ".join(K_[a:a + 2]) for a in range(0, len(K_), 2)), MUT, 9)
        T(.03, .385, f"Average result if taken many times: {t['ev']:+.2f}R", UP if t["ev"] > 0.02 else DN if t["ev"] < -.02 else INK, 13, weight="bold"); g = lambda v: "stretched" if v <= 25 else "against" if v >= 75 else "middling"
        N = [f"Range day {z['age'] + 1}, {'new' if z['phase'] == 'early' else 'established'}, {dict([(0, 'flat'), (1, 'rising'), (-1, 'falling')])[z['shape']]}. Next 60-day line in {st['to60']} days." + ("  BREAK ALERT" if st["to60"] <= 14 or z["age"] % 60 <= 1 and z["age"] > 50 else ""), f"Bressert daily {g(t['dssD'])}, 4H {g(t['dss4'])}.  Ehlers daily {g(t['ehlD'])}, 4H {g(t['ehl4'])}.", f"Visits to this level so far: {t['visits']}" + (" (worn)" if t["visits"] >= 3 else " (fresh)" if t["visits"] <= 1 else "")]
        [T(.03, .315 - .055 * i, m, YEL if "ALERT" in m or "worn" in m else MUT, 11) for i, m in enumerate(N)]
        if after: T(.03, .10, "What happened: " + ("never tagged" if R is None else " > ".join({"in": "filled"}.get(k, k) + f" {q.datetime[j]:%d %b}" for k, j, _ in ev)), INK, 10.5); T(.03, .045, "" if R is None else f"Result {R:+.2f}R after fees", UP if R and R > 0 else DN, 13, weight="bold")
    fig.savefig(path, dpi=80, facecolor=fig.get_facecolor()); plt.close(fig)

if __name__ == "__main__":
    I, E = pd.read_pickle(sys.argv[1]), pd.read_pickle(sys.argv[2]); q = pd.concat([pickle.load(open(p, "rb"))["BTCUSDT"] for p in sys.argv[3:5]]).drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True); out = sys.argv[5]; I = I[I.sym != "BTCUSDT"]
    for name, when, keep, title in (("1_new_range_0.5", "2026-06-17 20:00", ("limit", 1), "BTC, 17 Jun 2026: new range, limit order at the 0.5"), ("2_range_high_short", "2024-10-29 20:00", ("edge", -1), "BTC, 29 Oct 2024: your range-high short"), ("3_range_low_long", "2026-06-24 20:00", ("edge", 1), "BTC, late June 2026: range low"), ("4_now", None, None, "BTC now")):
        w = pd.Timestamp(when) if when else q.datetime.iloc[-1]; tr = I[I.date < w - pd.Timedelta(days=60)]; tr = tr.sample(min(150000, len(tr)), random_state=0); wi, we = tk.learn(tr), eo.learn(E[E.date < w - pd.Timedelta(days=60)])
        tries = [w] if when is None or name[0] != "3" else [w + pd.Timedelta(days=k) for k in range(0, 8)]
        for w in tries:
            J = int(np.searchsorted(q.datetime.values, w.to_datetime64())) + 1; st, ts = plan(q.iloc[max(0, J - 6000):J], "BTCUSDT", wi, we); ts = [t for t in ts if keep is None or (t["kind"], t["side"]) == keep]
            if ts: break
        if st is None: print(name, "no range"); continue
        zz = st["z"]; print(name, w, "price %.0f range %.0f-%.0f day %d %s out %s shape %s" % (st["px"], zz["lo"], zz["hi"], zz["age"], zz["phase"], zz["out"], zz["shape"])); off = max(0, J - 6000)
        for t in ts: print("   ", "L" if t["side"] > 0 else "S", t["name"], "e %.0f stop %.0f" % (t["e"], t["stop"]), " ".join(f"{v['y']:.0f}@{100 * v['p']:.0f}%x{k}" for v, k in t["tp"]), "ev %+.2f" % t["ev"], "result", outcome(q.iloc[off:].reset_index(drop=True), t, J - off)[0] if when else "")
        if ts: draw(title + (f" ({w:%d %b %Y %H:%M} UTC candle)" if when is None else ""), q.iloc[off:].reset_index(drop=True), J - off, st, ts, f"{out}/{name}.png", after=when is not None)
