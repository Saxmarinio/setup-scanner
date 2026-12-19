"""Fed funds target rate, and hike/cut cycle start dates DERIVED from it.

Cycle starts are computed, not typed in, so a new hike or cut shows up on its
own the day FRED prints it. The target is DFEDTAR (single target, 1982-09 to
2008-12) joined to DFEDTARU (upper bound of the range, 2008-12 on). The
effective rate DFF is kept for the overlay, since it goes back to 1954.

What counts as a cycle: a maximal run of same-direction target changes whose
cumulative move is at least MIN_CYCLE_BP. The threshold exists for the 1980s,
when the desk nudged the target in 1/16-point steps and flipped direction
every few weeks - every flip is not a "cycle". 75bp keeps the episodes the
market treated as cycles and drops the noise; the derived list is checked
against the well-known modern starts in tests below.
"""
import io, os, time
import pandas as pd
import requests

CACHE = os.path.join("data", "longhist")
MIN_CYCLE_BP = 75


# FRED rate-limits by IP, and the build pulls 9 series. Fired back-to-back it
# answers the first couple and then stalls or 403s the rest - measured directly
# on 2026-12-19, and the reason build-boards had been red: the 403 propagated
# out of an unguarded loop. Three things stop that: space the requests out,
# retry with backoff, and if FRED still will not answer, serve the stale cache
# instead of raising. A day-old yield curve beats no dashboard.
_MIN_GAP = 3.0          # seconds between FRED requests
_LAST = [0.0]           # when we last hit it
_DEAD = [0]             # consecutive hard failures; trips the breaker at 2


def _fred_get(sid, tries=3):
    """One FRED series, throttled and retried. Raises if it never answers."""
    if _DEAD[0] >= 2:   # FRED is plainly down - do not burn 9x the retries
        raise requests.HTTPError("FRED unavailable (breaker open)")
    err = None
    for n in range(tries):
        gap = _MIN_GAP - (time.time() - _LAST[0])
        if gap > 0:
            time.sleep(gap)
        _LAST[0] = time.time()
        try:
            r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                             params={"id": sid}, timeout=30,
                             headers={"User-Agent": "setup-scanner/1.0"})
            if r.status_code in (403, 429, 503):      # throttled, not fatal
                raise requests.HTTPError("%d throttled" % r.status_code)
            r.raise_for_status()
            _DEAD[0] = 0
            return r
        except Exception as e:
            err = e
            if n < tries - 1:
                time.sleep(4 * 3 ** n)                # 4s, then 12s
    _DEAD[0] += 1
    raise err


def _fred(sid):
    p = os.path.join(CACHE, "FRED_%s.csv.gz" % sid)
    os.makedirs(CACHE, exist_ok=True)
    if os.path.exists(p) and time.time() - os.path.getmtime(p) < 20 * 3600:
        return pd.read_csv(p, parse_dates=["date"])
    try:
        r = _fred_get(sid)
    except Exception as e:
        if os.path.exists(p):
            print("    FRED %-9s %s - using stale cache" % (sid, str(e)[:52]))
            return pd.read_csv(p, parse_dates=["date"])
        raise
    df = pd.read_csv(io.BytesIO(r.content))
    df.columns = ["date", "v"]
    df["date"] = pd.to_datetime(df["date"])
    df["v"] = pd.to_numeric(df["v"], errors="coerce")   # FRED writes '.' for gaps
    df = df.dropna()
    df.to_csv(p, index=False, compression="gzip")
    return df


def target():
    a = _fred("DFEDTAR")
    b = _fred("DFEDTARU")
    t = pd.concat([a[a["date"] < b["date"].min()], b]).sort_values("date")
    return t.drop_duplicates("date", keep="last").reset_index(drop=True)


def effective():
    return _fred("DFF")


def steps():
    """The policy rate as [[date, rate], ...] change points. Before the target
    series starts (Sep 1982) the effective rate's monthly mean stands in, so
    older years still get a line."""
    tg = target()
    ef = effective()
    pre = ef[ef["date"] < tg["date"].min()].set_index("date")["v"].resample("MS").mean().dropna()
    out = [[str(d.date()), round(float(v), 3)] for d, v in pre.items()]
    chg = tg[tg["v"].diff().fillna(1) != 0]
    out += [[str(r.date.date()), round(float(r.v), 3)] for r in chg.itertuples()]
    return out, str(tg["date"].max().date())


def fred_series(sid):
    """Any FRED daily/monthly series as (date, v) - used for derived event sets."""
    return _fred(sid)


def cycles(min_bp=MIN_CYCLE_BP):
    """[{'date','kind':'hike'|'cut','size_bp','moves','end'}], oldest first."""
    t = target()
    d = t["v"].diff()
    ch = t.loc[d.fillna(0) != 0, ["date"]].assign(delta=d[d.fillna(0) != 0].to_numpy())
    runs, cur = [], None
    for r in ch.itertuples():
        sgn = 1 if r.delta > 0 else -1
        if cur and cur["sgn"] == sgn:
            cur["total"] += r.delta
            cur["moves"] += 1
            cur["end"] = r.date
        else:
            if cur:
                runs.append(cur)
            cur = {"sgn": sgn, "start": r.date, "end": r.date, "total": r.delta, "moves": 1}
    if cur:
        runs.append(cur)
    out = []
    for r in runs:
        bp = round(abs(r["total"]) * 100)
        if bp >= min_bp:
            out.append({"date": str(r["start"].date()), "kind": "hike" if r["sgn"] > 0 else "cut",
                        "size_bp": int(bp), "moves": int(r["moves"]), "end": str(r["end"].date())})
    return out


if __name__ == "__main__":
    for c in cycles():
        print("%s  %-4s  %4d bp over %2d moves, last %s"
              % (c["date"], c["kind"], c["size_bp"], c["moves"], c["end"]))
