"""Small made-up candles for src/second_failure.py"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, second_failure as s


def setup(tail):
    """30 falling candles, a first failure (low 89), then `tail` rows of o h l c bought"""
    rows = [(100 - .3 * i, 100.1 - .3 * i, 99.6 - .3 * i, 99.7 - .3 * i, 4.) for i in range(30)] + [(90.5, 91.2, 89., 91., 4.)] + tail
    a = np.array(rows); B = {k: a[:, i] for i, k in enumerate(("o", "h", "l", "c", "b"))}; n = len(a); B.update(t=np.arange(n) * 15, v=np.full(n, 10.), poc=a[:, 2] + .05); return B, {d: (90., np.log(2.)) for d in range(3)}


def test_second_failure_is_found():
    B, Z = setup([(91., 91.1, 89.6, 89.9, 3.), (89.9, 91.3, 89.8, 91.2, 6.)]); E = s.find(B, Z); assert [(k, i, f) for k, i, f, *_ in E] == [(1, 30, 30), (2, 32, 30)] and E[1][3] == 89.


def test_floor_giving_way_cancels_it():
    B, Z = setup([(91., 91.1, 88.9, 89.9, 3.), (89.9, 91.3, 89.8, 91.2, 6.)]); assert all(k == 1 for k, *_ in s.find(B, Z))


def test_needs_sellers_a_range_and_the_low():
    B, Z = setup([(91., 91.1, 89.6, 89.9, 8.), (89.9, 91.3, 89.8, 91.2, 6.)]); assert all(k == 1 for k, *_ in s.find(B, Z))
    assert s.find(B, {}) == [] and s.find(B, {0: (60., np.log(2.))}) == []


def test_follow():
    f = lambda *r: s.follow(100., 99., *np.array(r, float).T)
    assert f((100, 101, 99.5, 101), (101, 102.5, 100, 102)) == (2., 2, 2.5, False)                 # target, then still followed for the best R
    assert f((100, 102.5, 98.9, 101))[0] == -1. and f((100, 101.5, 99.5, 101))[0] is None           # both in one candle = stop; still open
    assert abs(f((97, 97.5, 96, 97))[0] + 3) < 1e-9                                                 # opened through the stop
    r = s.follow(100., 99., *np.tile([[100.], [100.5], [99.5], [100.4]], (1, s.HOLD + 5))); assert abs(r[0] - .4) < 1e-9 and r[1] == s.HOLD and r[3]


def test_bars():
    M = np.array([[m, 10, 11 + (m == 20), 9, 10, 1 + 50 * (m == 20), .5] for m in range(7, 50) if m != 33], float); B = s.bars(M)
    assert list(B["t"]) == [15, 30] and B["v"][0] == 65 and B["h"][0] == 12 and B["v"][1] == 14 and B["poc"][0] > 10


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
