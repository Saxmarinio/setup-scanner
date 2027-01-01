"""Touch counts by regime back to 2017, with the stand-in label (30-day realised volatility above the middle of its own last 365 days). Descriptive only."""
import sys; sys.path.insert(0, "research/regime"); import test as t, numpy as np, pickle
from concurrent.futures import ProcessPoolExecutor
def setup():
    global O, P, LB; O = pickle.load(open("data/regime.pkl", "rb")); P = {k: t.Pool(x["d"], x["d"], "2017-08-18") for k, x in O.items()}; LB = {}
    for k, x in O.items(): r = t.vr.rank(t.vr.realised(x["d"].close).dropna(), 365, 180).reindex(x["d"].index); LB[k] = {"standin": (r > 50).astype(float).where(r.notna()).values}
def X(k, d): Z, done = t.lq.ranges(d, k, 2.); return dict(X=t.crossings(d, Z, done))
def one(s):
    rng = np.random.default_rng(s); n = len(P["BTC"].ok); ix = t.boot(n, n, rng); return [t.cells([t.cross(X(k, P[k].make(ix, P[k].date[P[k].ok])), {"standin": LB[k]["standin"][P[k].ok]})])["standin"] for k in P]
if __name__ == "__main__":
    setup()
    with ProcessPoolExecutor(7, initializer=setup) as ex: S = list(ex.map(one, range(200), chunksize=4))
    for j, k in enumerate(P):
        c = t.cells([t.cross(X(k, O[k]["d"]), LB[k])])["standin"]; print(k, " | ".join(f"{n}: {100 * c[i][0]:.0f}% up ({c[i][1]}) luck {100 * np.nanmean([s[j][i][0] for s in S]):.0f}%" if c[i][1] else f"{n}: none" for i, n in enumerate(("low more, calm", "low more, stressed", "high more, calm", "high more, stressed"))))
