"""Range engine: agrees with the user's reading of BTC, never looks ahead."""
import os, sys
import numpy as np, pandas as pd, yaml
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from detectors import ranges as rg, pitchfork as pf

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


def test_fork_geometry():
    g = pf.geometry((0, 10.), (10, 20.), (20, 10.), "andrews")
    assert abs(pf.at(g, "median", 15) - 15) < 1e-9
    assert abs(pf.at(g, "upper", 10) - 20) < 1e-9 and abs(pf.at(g, "lower", 20) - 10) < 1e-9


if __name__ == "__main__":
    for f in (test_users_btc_ranges, test_no_lookahead, test_fork_geometry):
        f(); print("ok", f.__name__)
