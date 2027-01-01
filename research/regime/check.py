"""The rebuild must give back the real history when the days are left in order, and the label must be the day before's."""
import sys; sys.path.insert(0, "research/regime"); import test as t, numpy as np
for w in ("crypto", "rep"):
    t.init(w)
    for k, P in list(t.PL.items())[:2]:
        d = t.O[k]["d"]; f = P.make(np.arange(len(P.ok)), P.date[P.ok]); real = d.set_index("datetime").loc[P.date[P.ok]]; g = t.lq.daily(f) if w == "crypto" else f
        assert np.allclose(g[["open", "high", "low", "close"]].values, real[["open", "high", "low", "close"]].values), k
        q = t.O[k]["q"]; q = q[q.datetime >= P.date[P.ok[0]]].reset_index(drop=True); a, b = t.find(k, f), t.find(k, q); diff = {x[:2] for x in a["B"]} ^ {x[:2] for x in b["B"]}; same = {x[:2]: x[2] for x in b["B"]}; assert a["A"] == b["A"] and a["X"] == b["X"] and all(abs(same.get(x[:2], x[2]) - x[2]) < 1e-6 for x in a["B"]) and len(diff) <= (0 if w == "crypto" else 2), (k, diff); print(w, k, "identical:", len(a["A"]), "visits", len(a["B"]), "tickets", "| ties:", [(str(q.datetime[i])[:10], s, round(float(q.low[i] if s > 0 else q.high[i]), 4), round(float(q.close[i]), 4)) for i, s in diff])
    rng = np.random.default_rng(0); ix = t.boot(2000, 200000, rng); print("  mean block", round(1 / np.mean(np.diff(ix) % 2000 != 1), 1))
# label timing: change one day's label, only the events of the next day may change
t.init("crypto"); E = t.find("BTC", t.O["BTC"]["q"]); i = E["A"][-1][0]; v = {"outrun": np.zeros(E["n"])}; v["outrun"][i - 1] = 1; r = t.rows(E, v)["outrun", "A"]; assert set(r[r[:, 3] == 1][:, 0]) == {i}; print("label lag ok")
