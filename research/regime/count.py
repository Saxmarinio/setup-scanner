"""How many events there are in the DVOL years. Counts only: outcomes and labels are never read."""
import pickle, sys, time; sys.path.insert(0, "src")
import numpy as np, liquid as lq, liquid_ticket as lt
o = pickle.load(open("data/regime.pkl", "rb")); t0 = np.datetime64("2021-03-25")
for k, x in o.items():
    d = x["d"]; s = time.time(); Z, done = lq.ranges(d, k, lt.MULT); t1 = time.time() - s; D = d.datetime.values; R = [r for r in done if D[r["start"]] >= t0]
    n = {}
    for phase in ("established", "early"):
        away = {1: True, -1: True}; cnt = {1: 0, -1: 0}; cur = None
        for i in range(1, len(d)):
            z = Z[i - 1]
            if z is None: continue
            if z["id"] != cur: cur, away = z["id"], {1: True, -1: True}
            W = np.log(z["hi"] / z["lo"])
            for side in (1, -1):
                g = side * np.log((d.low[i] if side > 0 else d.high[i]) / (z["lo"] if side > 0 else z["hi"]))
                if away[side] and g <= .04 * W:
                    away[side] = False
                    if z["phase"] == phase and D[i] >= t0: cnt[side] += 1
                elif not away[side] and g > .15 * W: away[side] = True
        n[phase] = cnt
    s = time.time(); T, P, *_ = lq.book(k, x["q"], lt.MULT, pct=.01); r = T[T.arm == "real"]; print(k, "ranges started since Mar 2021", len(R), "| edge visits low/high", n, "| tickets", len(r), "since", (r.date >= "2021-03-25").sum(), f"| engine {t1:.1f}s book {time.time() - s:.1f}s")
