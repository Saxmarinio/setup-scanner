"""Range engine: agrees with the user's reading of BTC, never looks ahead."""
import os, sys
import numpy as np, pandas as pd, yaml
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from detectors import ranges as rg, pitchfork as pf, range_system as rs, zones as zn
from detectors import living_range as lr
from fetch import futures

CFG = yaml.safe_load(open(os.path.join(ROOT, "config", "ranges.yaml"), encoding="utf-8"))
BTC = pd.read_csv(os.path.join(ROOT, "tests", "btc_daily_2026.csv"), parse_dates=["datetime"])


def go(d, b=.08): return rg.run(d, rg.bounce_series(d, fixed=b), **CFG["engine"])


def test_users_btc_ranges():
    """Four ranges since June 2026; Sep-Nov is ONE range through a failed break."""
    for b in (.07, .075, .08, .085):
        R = [r for r in go(BTC, b)["ranges"] if r["id"] >= "2026-06"]
        assert len(R) == 4, (b, [r["id"] for r in R])
        assert [round(r["hi"], -2) for r in R] == [67300, 87400, 64600, 51100]
        assert R[1]["merges"] == 1 and R[-1]["brk_i"] is None and round(R[-1]["lo"]) == 40833


def test_no_lookahead():
    """Cutting the future off must not change what was known on any past day."""
    full = go(BTC)
    for n in range(120, len(BTC), 7):
        part = go(BTC.iloc[:n])
        for k in ("box_lo", "box_hi"):
            np.testing.assert_array_equal(part[k], full[k][:n])
        assert list(part["status"]) == list(full["status"][:n])


def test_living_range():
    """BTC's current range is the user's (40,833 to 51,100) and every past day is unchanged by what came later."""
    b = np.full(len(BTC), .16); go_ = lambda n: lr.run(*(BTC[k].values[:n] for k in ("open", "high", "low", "close")), b[:n])[0]
    full = go_(len(BTC)); assert round(full[-1]["lo"]) == 40833 and round(full[-1]["hi"], -2) == 51100
    for n in range(120, len(BTC), 11): assert [z and (z["lo"], z["hi"], z["phase"]) for z in go_(n)] == [z and (z["lo"], z["hi"], z["phase"]) for z in full[:n]]


def test_fibs_are_log_scale():
    p = {q["name"]: q["entry"] for q in rs.range_plans(dict(lo=40833., hi=51100.), None, 1000., None, CFG)}
    assert round(p["0.31"]) == 43773 and round(p["0.69"]) == 47668 and p["range high"] == 51100


def test_fork_geometry():
    g = pf.geometry((0, 10.), (10, 20.), (20, 10.), "andrews")
    assert abs(pf.at(g, "median", 15) - 15) < 1e-9
    assert abs(pf.at(g, "upper", 10) - 20) < 1e-9 and abs(pf.at(g, "lower", 20) - 10) < 1e-9


def test_macro_leg_is_the_users():
    """QQQ 6 Oct high to 20 Nov low; BTC 21 Sep high to 5 Dec low."""
    q = pd.read_csv(os.path.join(ROOT, "tests", "qqq_daily_2026.csv"), parse_dates=["datetime"])
    for d, fixed, want in ((q, None, ("2026-10-06", "2026-11-20")), (BTC, .08, ("2026-09-21", "2026-12-05"))):
        b = rg.bounce_series(d, mult=CFG["bounce_atr_mult"], fixed=fixed)
        leg = rs.macro_swing(d, float(np.median(b[-250:])), CFG)[1]
        assert tuple(str(d.datetime[leg[k]["i"]].date()) for k in "ab") == want


def test_fork_uses_last_three_pivots_never_the_live_candle():
    P = [dict(i=i, p=float(i)) for i in (3, 10, 20, 30, 49)]
    assert [x for x, _ in pf.last_three(P, 50)] == [10, 20, 30]
    assert [x for x, _ in pf.last_three(P, 60)] == [20, 30, 49]
    assert pf.last_three(P[:2], 50) is None


def test_futures_dead_bars_are_rebuilt():
    t = pd.date_range("2026-01-01", periods=100, freq="B")
    live = pd.DataFrame(dict(open=10., high=11., low=9., close=10., volume=1000.), index=t)
    front = live.assign(open=20., high=22., low=18., close=20., volume=5000.)
    front.iloc[40:50] = [20., 20., 20., 20., 0.]
    out = futures.stitch(front.rename_axis("datetime").reset_index(), {"X": live})
    assert (out.high > out.low).all() and out.high[45] == 22 and out.close[45] == 20


def test_freak_candle_does_not_end_a_range():
    """Copper, 31 Dec 2026: a day 7 times the normal size shut far above the box. The box must stand, and the candle be struck out if price comes back."""
    d = pd.read_csv(os.path.join(ROOT, "tests", "copper_daily_2026.csv"), parse_dates=["datetime"]); b = rg.bounce_series(d, mult=CFG["bounce_atr_mult"])
    run = lambda x: rg.run(x, rg.bounce_series(x, mult=CFG["bounce_atr_mult"]), **CFG["engine"])
    R = run(d); k = R["broken"]
    assert (k["id"], round(k["lo"], 4), round(k["hi"], 4)) == ("2026-11-25", 5.2455, 5.7605) and k["by_freak"] > 4 and R["forming"] is None and R["active"] is None
    def then(px):                                      # ten ordinary days at these closes
        t = d.datetime.iloc[-1] + pd.to_timedelta(range(1, len(px) + 1), "D"); px = np.array(px)
        return run(pd.concat([d, pd.DataFrame(dict(datetime=t, open=px, high=px + .05, low=px - .05, close=px, volume=3e4))], ignore_index=True))
    back = then([5.70, 5.62, 5.55, 5.50, 5.45])        # falls back in: same range, same edges, no swing point on the freak candle
    a = back["active"]; assert a and (a["id"], round(a["lo"], 4), round(a["hi"], 4)) == ("2026-11-25", 5.2455, 5.7605) and all(p["i"] != len(d) - 1 for p in back["pivots"])
    chop = then([5.90, 5.70, 5.90, 5.95]); assert chop["active"] is None and chop["forming"] is None and chop["broken"]["id"] == "2026-11-25"      # undecided: no new range read off the freak wick
    held = then([5.95, 5.9, 5.95, 6, 5.95]); assert list(held["status"][-5:]) == ["BROKEN"] * 4 + ["FORMING"] and held["broken"]["ordinary"] == 5       # five ordinary closes outside: broken for real
    far = then([6.05, 6.1, 6.15, 6.2, 6.25]); assert far["broken"] is None and far["ranges"][-2]["brk_dir"] == 1                                       # ran a full range height beyond: broken for real
    for n in range(300, len(d), 9): np.testing.assert_array_equal(run(d.iloc[:n])["box_lo"], R["box_lo"][:n])                                            # no lookahead


if __name__ == "__main__":
    for f in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        f(); print("ok", f.__name__)
