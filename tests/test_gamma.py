"""Gamma against a brute-force price bump, the flip against the profile, and the mirror."""
import datetime as dt, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, build_gamma as g
N = lambda x: .5 * (1 + math.erf(x / math.sqrt(2)))
def price(S, K, T, v, c, f): F = S * f; d = (math.log(F / K) + v * v * T / 2) / (v * math.sqrt(T)); e = d - v * math.sqrt(T); return F * N(d) - K * N(e) if c else K * N(-e) - F * N(-d)
rng = np.random.default_rng(0)
for _ in range(200):
    S = 50000.; K, T, v, n, c, f = S * rng.uniform(.6, 1.6), rng.uniform(.01, 1), rng.uniform(.3, 1.2), rng.uniform(1, 500), bool(rng.integers(2)), rng.uniform(.98, 1.05); h = 20.
    bump = (price(S + h, K, T, v, c, f) - 2 * price(S, K, T, v, c, f) + price(S - h, K, T, v, c, f)) / h ** 2 * S * S * .01 * n; got = g.dollars([(K, T, v, n, c, f)], S)[0]; assert abs(got - bump) <= 1e-3 * max(bump, 1e-3 * S), (got, bump)
L = [(60000., .1, .6, 100., True, 1.), (40000., .1, .6, 100., False, 1.)]; p = g.profile(L, 50000.); assert p["flip"] and abs((g.dollars(L, p["flip"]) * [1, -1]).sum()) < 1e-3 * p["calls"]; assert p["net"] == p["calls"] - p["puts"]
q = g.profile([(k, T, v, n, not c, f) for k, T, v, n, c, f in L], 50000.); assert abs(q["flip"] - p["flip"]) < 1e-6 and abs(q["net"] + p["net"]) < 1e-6, "mirror shares the flip"
now = dt.datetime(2027, 1, 1, 8, tzinfo=dt.timezone.utc); x = g.leg(dict(instrument_name="BTC-8JAN27-50000-P", open_interest=5., mark_iv=60., underlying_price=50500.), 50000., now); assert x == (50000., 7 / 365, .6, 5., False, 1.01); assert g.leg(dict(instrument_name="BTC-1JAN27-50000-P", open_interest=5., mark_iv=60., underlying_price=50500.), 50000., now) is None
t = g.term([(50000., a / 365, v, 1., True, 1.) for a, v in ((7, .5), (30, .6), (90, .7))], 50000.); assert t == {"7": 50., "30": 60., "90": 70.}, t
print("gamma tests ok")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "regime")); import settle_gamma as sg
n = 200; flip = np.full(n, 100.); w = np.zeros(n); [w.__setitem__(i, .85 * w[i - 1] + rng.normal()) for i in range(1, n)]; spot = 100 + w; noise = rng.normal(0, .2, n); calm = np.where(spot > flip, -.4, .4); dummy = np.full(n, 103.)
assert sg.decide(spot, flip, dummy, calm + noise)[3] == "usual" and sg.decide(spot, flip, dummy, -calm + noise)[3] == "mirror" and sg.decide(spot, flip, dummy, noise)[3].startswith("not") and not sg.ready(np.ones(119, bool)) and not sg.ready(np.ones(130, bool)); print("settling rule ok")
