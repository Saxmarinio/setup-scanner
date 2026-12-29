#!/usr/bin/env python3
"""The trade ticket: entry, 1R stop, up to two TP zones and the far side of the range, each with the chance of being hit before the stop.
  ticket.py test model_data.pkl bars.pkl trades.npz out.pkl from to     compare ways of choosing the TPs, on trades the odds never saw
  ticket.py report a.pkl b.pkl c.pkl"""
import os, pickle, sys, warnings, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import backtest_plan as bp, target_odds as to
warnings.filterwarnings("ignore"); SPLIT = (.5, .25, .25)


LEAN = to.BASE + to.CTX + to.STO                          # the levels themselves added nothing to the odds, so they choose the targets but do not move the chances
MATURE = 60

def learn(T): return to.irls(to.mat(T, LEAN), T.hit.values)


def zones(tr, lv, day, at, w):
    """Merge levels within 0.25 ATR; price = the side reached first. [{y, kinds, p, frac, ev, day}] ordered from the entry out. The far side of the range is last."""
    s, e, far = tr["side"], tr["e"], tr["far_dist"]; P = sorted((s * (y - e), k) for k, y in lv if .12 * far < s * (y - e) < .93 * far); G = []
    for t, k in P:
        if G and t - G[-1][0] <= .25 * at: G[-1][1].add(k)
        else: G.append([t, {k}])
    G.append([far, {"edge"}]); out = []
    for t, K in G:
        y = e + s * t; f = to.describe(tr, y, lv, day, at); p = 1 / (1 + np.exp(-(w[0] + sum(a * f[k] for a, k in zip(w[1:], LEAN))))); out.append(dict(y=y, kinds=K, p=p, frac=t / far, T=t / at, ev=(p * t - (1 - p) * tr["stop_dist"]) / tr["stop_dist"], day=float(to.Day.share(day, s, y))))
    p = 1.
    for z in out: p = z["p"] = min(p, z["p"])                                              # a further target can never be likelier
    return out


def pick(Z, how, age=0):
    """TP1 and TP2 from the zones, TP3 = far side."""
    I = Z[:-1]; end = Z[-1]
    if not I: return end, end, end
    if how == "plan":                                                                       # the user's: fibs while young, stacked wicks / blocks / equal highs once mature
        k = (lambda z: (2 * ("wicks" in z["kinds"]) + ("ob" in z["kinds"]) + ("equal" in z["kinds"]), len(z["kinds"]), z["p"])) if age >= MATURE else (lambda z: ("fib" in z["kinds"], z["p"]))
        a = max([z for z in I if .15 <= z["frac"] <= .6] or I[:1], key=k); R = [z for z in I if z["frac"] > a["frac"] + .1]; return a, (max(R, key=k) if R else end), end
    if how == "stacked": k = lambda z: (len(z["kinds"]), z["p"]); a = max([z for z in I if z["frac"] <= .6] or I[:1], key=k); R = [z for z in I if z["frac"] > a["frac"] + .1]; return a, (max(R, key=k) if R else end), end
    if how == "odds": a = min(I, key=lambda z: abs(z["p"] - .65)); R = [z for z in I if z["frac"] > a["frac"] + .1]; return a, (min(R, key=lambda z: abs(z["p"] - .5)) if R else end), end
    if how == "value": a = max(I, key=lambda z: z["ev"]); R = [z for z in I if z["frac"] > a["frac"] + .1]; return a, (max(R, key=lambda z: z["ev"]) if R else end), end


def one(job):
    sym, q, T, w = job; q = q.reset_index(drop=True); d = to.frame(q); Lv, dy = to.Levels(d, sym), to.Day(q); day = np.searchsorted(d.datetime.values, q.datetime.dt.floor("D").values) - 1; out = []
    for i, r in T.iterrows():
        D = day[r.J]; at = r.atrp * r.e; tr = to.trade(r); Z = zones(tr, Lv.at(D, r.lo, r.hi, int(r.start), r.side), dy.near(r.J, r.side), at, w); row = dict(i=i, zones=[(z["T"], sorted(z["kinds"]), z["p"]) for z in Z])
        for how in ("plan", "stacked", "odds", "value"): row[how] = [z["T"] for z in pick(Z, how, r.age)]
        f = to.describe(tr, r.e + r.side * r.T1 * at, [], dy.near(r.J, r.side), at); row["base"] = [z["ev"] for z in Z]; out.append(row)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "test":
        A = pd.read_pickle(sys.argv[2]); A = A[A.date < "2025-01-01"]; w = learn(A); o = pickle.load(open(sys.argv[3], "rb")); T = pd.read_pickle(sys.argv[4] + ".pkl").reset_index(drop=True); a, b = map(pd.Timestamp, sys.argv[6:8])
        S = T[(T.arm == "real") & (T.date >= a) & (T.date < b)]; cap = int(os.environ.get("CAP", 120)); S = pd.concat([g.sample(min(cap, len(g)), random_state=zlib.crc32(k.encode()) % 2 ** 31) for k, g in S.groupby("sym")])
        with ProcessPoolExecutor(int(os.environ.get("PROCS", 2))) as ex: R = pd.DataFrame([x for z in ex.map(one, [(k, o[k], g, w) for k, g in S.groupby("sym")]) for x in z])
        z = np.load(sys.argv[4]); P = [z[k][R.i.values] for k in z.files]; S = T.loc[R.i].reset_index(drop=True); P = P + [S.atrp.values]; St = S.S.values
        for k, X in (("default", S[["T1", "T2", "T3"]].values), *((h, np.array(R[h].tolist())) for h in ("plan", "stacked", "odds", "value"))):
            X = np.sort(X, axis=1); S["R_" + k] = bp.play(P, list(X.T), St); S["F_" + k] = bp.play(P, list(X.T), St, be=0)
        first = lambda M: np.where(M.any(1), M.argmax(1), 9999); s0 = first(P[1] >= St[:, None]); L = []
        for n, (zs, pl) in enumerate(zip(R.zones, zip(P[0], s0))):
            run = pl[0]
            for t, K, p in zs: h = first((run >= t)[None])[0]; L.append((n, S.sym[n], S.date[n], S.age[n], S.phase[n], S.place[n], t / S.T3[n], "+".join(K), len(K), p, h < pl[1], h, run[h + 1:h + 31].max() - t if h < pl[1] and h < 329 else np.nan))
        S["score"] = [max(x) for x in R.base]; S["mean_ev"] = [np.mean(x) for x in R.base]; pickle.dump((S, pd.DataFrame(L, columns="n sym date age phase place frac kinds nk p hit bars beyond".split())), open(sys.argv[5], "wb")); print(sys.argv[5][-8:], len(S), "tickets"); sys.exit()
    D = [(n, *pickle.load(open(p, "rb"))) for n, p in zip(("same coins 25-26", "other coins 25-26", "2018-21"), sys.argv[2:5])]; rng = np.random.default_rng(0)
    def ci(x, m): g = pd.DataFrame(dict(x=np.asarray(x), m=np.asarray(m))).groupby("m").x.agg(["sum", "size"]).values; k = rng.integers(0, len(g), (1000, len(g))); return np.percentile(g[k, 0].sum(1) / g[k, 1].sum(1), [2.5, 97.5])
    print("R per trade on the same trades; difference from your default fibs [95% range]")
    for n, S, L in D:
        m = S.date.dt.to_period("M"); print(f" {n}, {len(S)} trades: default stop-to-entry {S.R_default.mean():+.3f}, stop left alone {S.F_default.mean():+.3f} (diff [%+.3f,%+.3f])" % tuple(ci(S.F_default - S.R_default, m)))
        for h in ("plan", "stacked", "odds", "value"): x = S["R_" + h] - S.R_default; print(f"    {h:8s} {S['R_' + h].mean():+.3f}  diff {x.mean():+.3f} [%+.3f,%+.3f]" % tuple(ci(x, m)), f"  winners {100 * (S['R_' + h] > 0).mean():.0f}% vs {100 * (S.R_default > 0).mean():.0f}%")
    print("\nyour plan against default fibs in mature ranges only (60+ days)")
    for n, S, L in D: x = S[S.age >= MATURE]; v = x.R_plan - x.R_default; print(f"  {n:18s} {len(x)} trades  {x.R_default.mean():+.3f} -> {x.R_plan.mean():+.3f}  diff {v.mean():+.3f} [%+.3f,%+.3f]" % tuple(ci(v, x.date.dt.to_period("M"))))
    print("\nodds: said > happened"); [print(f"  {n:18s}", " ".join(f"{100 * x.p.mean():.0f}>{100 * x.hit.mean():.0f}" for _, x in L.groupby(pd.cut(L.p, [0, .2, .3, .4, .5, .6, .7, .8, .9, 1]), observed=True))) for n, S, L in D]
    print("\ndoes the ticket's own expected value rank the trades? R (default TPs) by fifth, worst to best")
    for n, S, L in D: g = S.groupby(pd.qcut(S.mean_ev, 5, labels=False)); print(f"  {n:18s}", " ".join("%+.3f" % x for x in g.R_default.mean()), "| best tenth %+.3f [%+.3f,%+.3f]" % ((lambda B: (B.R_default.mean(), *ci(B.R_default, B.date.dt.to_period("M"))))(S[S.mean_ev >= S.mean_ev.quantile(.9)])))
    print("\nlevels as targets by range age: hit rate minus what distance alone predicts, and how far price ran on past it (ATR, next 5 days; low = it reacts there)")
    for lo, hi in ((0, 30), (30, 60), (60, 999)):
        print(f"  range age {lo}-{hi if hi < 999 else ''} days")
        for kind in ("fib", "ob", "wicks", "equal", "ma", "noodle", "open"):
            r = []
            for n, S, L in D:
                x = L[(L.age >= lo) & (L.age < hi) & (L.frac < .93)]; has = x.kinds.str.split("+").apply(lambda k: kind in k)
                if has.sum() < 150: r.append("      few        "); continue
                r.append("%+.1f%% run %+.2f n%5d" % (100 * ((x.hit - x.p)[has].mean() - (x.hit - x.p)[~has].mean()), x.beyond[has].mean() - x.beyond[~has].mean(), has.sum()))
            print(f"    {kind:7s}", " | ".join(r))
