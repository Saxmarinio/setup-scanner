"""Options gamma profile and volatility state for the BTC and ETH range pages, from Deribit's public data (no key).
  py src/build_gamma.py      writes docs/ranges/gamma.json, and the first reading of each UTC day to docs/ranges/gamma_log.jsonl

Gamma is worked out here from strike, expiry and implied volatility. Dollar gamma = gamma x price^2 x 1% x open contracts: what has to be hedged for a 1% move.
WHO HOLDS WHAT IS NOT PUBLISHED. Two readings are kept, and they are exact mirrors:
  usual    dealers long calls, short puts (the common equity assumption): calls count +, puts count -
  mirror   dealers short calls, long puts: every sign swapped
So both give the SAME flip level and disagree only on which side of it is calm. Calls and puts are logged apart so any other reading can be rebuilt later.
The rule for settling it was written before the first reading resolved: research/regime/GAMMA_FORWARD_2027-01-01.md"""
import datetime as dt, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, vol_regime as vr
from fetch import crypto
EVERY = 4                              # hours between readings; the page's countdown uses this too
OUT, GRID, YEAR = "docs/ranges", np.exp(np.linspace(math.log(.5), math.log(1.6), 441)), 365 * 86400

def legs(c, now):
    """(strike, years left, iv, open contracts, call?, forward / spot) for every open option, coin-settled and USDC-settled"""
    B = vr.get(f"get_book_summary_by_currency?currency={c}&kind=option") + [b for b in vr.get("get_book_summary_by_currency?currency=USDC&kind=option") if b["instrument_name"].startswith(c + "_USDC-")]
    spot = vr.get(f"get_index_price?index_name={c.lower()}_usd")["index_price"]; return [x for x in (leg(b, spot, now) for b in B) if x], spot
def leg(b, spot, now):
    _, day, k, t = b["instrument_name"].split("-"); T = (dt.datetime.strptime(day, "%d%b%y").replace(hour=8, tzinfo=dt.timezone.utc) - now).total_seconds() / YEAR
    return (float(k.replace("d", ".")), T, b["mark_iv"] / 100, float(b["open_interest"]), t == "C", b["underlying_price"] / spot) if b["open_interest"] and b.get("mark_iv") and T > 0 else None

def dollars(L, S):
    """$ gamma per 1% move of each leg with spot at S (implied volatility held at each strike)"""
    K, T, v, n, _, f = (np.array(x, float) for x in zip(*L)); F = S * f; d = (np.log(F / K) + v * v * T / 2) / (v * np.sqrt(T)); return np.exp(-d * d / 2) / math.sqrt(2 * math.pi) / (F * v * np.sqrt(T)) * f * f * S * S * .01 * n

def profile(L, spot):
    call = np.array([x[4] for x in L]); K = np.array([x[0] for x in L]); sg = np.where(call, 1, -1); net = np.array([(dollars(L, spot * g) * sg).sum() for g in GRID]); S = spot * GRID
    fl = [float(S[i] - net[i] * (S[i + 1] - S[i]) / (net[i + 1] - net[i])) for i in range(len(S) - 1) if net[i] * net[i + 1] < 0]; d = dollars(L, spot); by = {}
    for k, c, v in zip(K, call, d): by.setdefault(float(k), [0., 0.])[0 if c else 1] += v
    return dict(spot=spot, flip=min(fl, key=lambda x: abs(math.log(x / spot))) if fl else None, flips=fl, calls=float(d[call].sum()), puts=float(d[~call].sum()), net=float((d * sg).sum()), strikes=sorted([k, a, b] for k, (a, b) in by.items()), curve=[[float(a), float(b)] for a, b in zip(S[::8], net[::8])])

def atm(L):
    """at-the-money implied volatility at 7, 30 and 90 days, in points: the term slope the index does not give"""
    p = {}
    for k, T, v, n, c, f in L: p.setdefault(T, []).append((abs(math.log(k / f)), v))
    return p
def term(L, spot):
    p = atm([(k / spot, T, v, n, c, f) for k, T, v, n, c, f in L]); T = sorted(p); w = [np.mean([v for _, v in sorted(p[t])[:2]]) ** 2 * t for t in T]; return {str(d): round(100 * math.sqrt(float(np.interp(d / 365, T, w)) / (d / 365)), 1) for d in (7, 30, 90)}

def state(c):
    """volatility state from finished days only"""
    d = crypto.klines(c + "USDT", "1d", limit=1000); d = d[d.datetime < pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())]; m = vr.measures(vr.dvol(c), d.set_index("datetime").close).dropna(subset=["rv", "rank"]); z = m.iloc[-1]; held = lambda b: int(len(b) - (np.where(b.values != b.values[-1])[0][-1] + 1 if (b.values != b.values[-1]).any() else 0))
    return dict(day=f"{m.index[-1]:%Y-%m-%d}", iv=float(z.iv), rv=float(z.rv), vrp=float(z.vrp), rank=float(z["rank"]), outrun=bool(z.vrp < 0), outrun_days=held(m.vrp < 0), nervous=bool(z["rank"] > 50), nervous_days=held(m["rank"] > 50))

def moved(c):
    """volatility actually delivered over the last 24 hours, annualised, from hourly closes"""
    r = np.log(crypto.klines(c + "USDT", "1h", limit=26).close.values[:-1]); return float(np.sqrt((np.diff(r)[-24:] ** 2).sum() * 365) * 100)

r_ = lambda v, n=5: None if v is None else float(f"{v:.{n}g}")
def fresh(now):
    """GitHub starts timed jobs late or skips them, so this one is tried every hour and reads only when the last reading is about EVERY hours old."""
    try: return (now - dt.datetime.strptime(json.load(open(f"{OUT}/gamma.json"))["read"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=dt.timezone.utc)).total_seconds() / 3600 < EVERY - .5
    except Exception: return False

def main():
    now = dt.datetime.now(dt.timezone.utc)
    if os.environ.get("GITHUB_EVENT_NAME") == "schedule" and fresh(now): return print("last reading is still fresh, nothing to do")
    when, C, day = now.strftime("%Y-%m-%dT%H:%MZ"), {}, now.strftime("%Y-%m-%d"); rows = {}
    for c in ("BTC", "ETH"):
        L, spot = legs(c, now)
        if len(L) < 100: raise SystemExit(f"{c}: only {len(L)} open options read, keeping the last file")
        p = profile(L, spot); s = state(c); t = term(L, spot); big = sorted(p["strikes"], key=lambda x: -(x[1] + x[2]))
        C[c + "USDT"] = dict(spot=r_(spot, 7), flip=r_(p["flip"], 6), flips=[r_(x, 6) for x in p["flips"]], net=r_(p["net"]), calls=r_(p["calls"]), puts=r_(p["puts"]), strikes=[[k, r_(a, 4), r_(b, 4)] for k, a, b in sorted(big[:60])], iv=t, state={k: (round(v, 1) if isinstance(v, float) else v) for k, v in s.items()}, options=len(L))
        rows[c] = dict(spot=r_(spot, 7), flip=r_(p["flip"], 6), flips=[r_(x, 6) for x in p["flips"]], calls=r_(p["calls"]), puts=r_(p["puts"]), net_usual=r_(p["net"]), net_mirror=r_(-p["net"]), rv24=round(moved(c), 1), iv=t, vrp=round(s["vrp"], 1), rank=round(s["rank"]), k=[[k, r_(a, 3), r_(b, 3)] for k, a, b in p["strikes"] if a + b > 1e4], curve=[[r_(a, 5), r_(b, 3)] for a, b in p["curve"]])
        print(c, when, "spot", round(spot), "flip", p["flip"] and round(p["flip"]), "all", [round(x) for x in p["flips"]], f"calls ${p['calls'] / 1e6:.0f}m puts ${p['puts'] / 1e6:.0f}m per 1%", t, s)
    json.dump(dict(read=when, every=EVERY, coins=C), open(f"{OUT}/gamma.json", "w"), separators=(",", ":")); f = f"{OUT}/gamma_log.jsonl"; seen = open(f).read() if os.path.exists(f) else ""
    if f'"read":"{day}' not in seen: open(f, "a").write(json.dumps(dict(read=when, c=rows), separators=(",", ":")) + "\n")

if __name__ == "__main__": main()
