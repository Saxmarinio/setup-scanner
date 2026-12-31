"""Liquidation zones: right side of price, biggest first, no overlap, nothing invented."""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import build_liq as b
z = b.zones([(100, 5), (101, 5), (110, 8), (130, 1)], 90)
assert [round(x["usd"]) for x in z] == [10, 8, 1] and z[0]["lo"] == 100 and z[0]["hi"] == 101 and z[0]["n"] == 2
assert b.zones([], 90) == []
r = random.Random(1)
for _ in range(200):                                    # against a plain search over every window
    P = [(r.uniform(50, 100), r.uniform(1, 9)) for _ in range(40)]; best = max(sum(v for p, v in P if lo <= p <= lo / (1 - b.WIN)) for lo, _ in P)
    z = b.zones(P, 110); assert abs(z[0]["usd"] - best) < 1e-6
    assert z[0]["usd"] >= z[1]["usd"] >= z[2]["usd"]; s = sorted(z, key=lambda x: x["lo"]); assert all(q["hi"] < w["lo"] for q, w in zip(s, s[1:]))
c = b.coin([["BTC", 2, 80, 95, 5], ["BTC", -3, 120, 95, 5], ["BTC", 1, 0, 95, 5], ["BTC", 1, 130, 95, 5], ["ETH", 9, 90, 95, 5]], "BTC", dict(px=100., oi=10.))
assert c["sum_below"] == 160 and c["sum_above"] == 360 and c["read_long"] == .4 and c["read_short"] == .3 and len(c["bars"]) == 2
assert all(lo <= p <= hi for (lo, hi, _), p in zip(c["bars"], (80, 120)))
print("ok liquidation zones")
