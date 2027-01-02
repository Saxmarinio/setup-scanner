#!/usr/bin/env python3
"""Range system page: docs/ranges.html + docs/ranges/*.json

  python src/build_ranges.py                     # full universe
  python src/build_ranges.py --only BTCUSDT,SPY
  python src/build_ranges.py --standalone x.html # one self-contained file too

docs/ranges/ledger.json is the memory: once a range has been logged as
established / confirmed / broken, that date is never rewritten. Entries carry
live=true when they were logged as they happened, false when backfilled from
history, so the live ones can be judged as a genuine forward record.
"""
import argparse, datetime as dt, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, yaml

sys.path.insert(0, os.path.dirname(__file__))
from detectors import noodle, oscillators as osc, range_system as rs, ranges as rg
from fetch import crypto, equity, futures, hyperliquid
import candle_odds, live_ticket as lt

OUT, BARS = "docs/ranges", 260
LISTED = {}                                          # futures contracts, loaded once per build


def sig(x, n=6):
    return None if x is None or not np.isfinite(x) else float(f"{float(x):.{n}g}")


def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)): return bool(o)
    if isinstance(o, (int, np.integer)): return int(o)
    if isinstance(o, (float, np.floating)): return sig(o)
    return o


def universe(only):
    cfg = yaml.safe_load(open("config/tiers.yaml", encoding="utf-8"))
    if only:
        return [dict(s=s, kind="crypto" if s.endswith("USDT") else "equity", name="",
                     tv=("BINANCE:" + s) if s.endswith("USDT") else s) for s in only]
    u = [dict(s=s, kind="crypto", tv="BINANCE:" + s, name="") for s in yaml.safe_load(open("config/ranges.yaml", encoding="utf-8"))["crypto"]]
    for t in open(cfg["universe"]["equity"]["tickers_file"], encoding="utf-8"):
        if t.strip(): u.append(dict(s=t.strip(), kind="equity", tv=t.strip(), name=""))
    for t in open("config/commodities.txt", encoding="utf-8"):
        p = t.split(None, 2)
        if p and not p[0].startswith("#"):
            u.append(dict(s=p[0], kind="equity", tv=p[1] if len(p) > 1 else p[0],
                          name=p[2].strip() if len(p) > 2 else ""))
    names = yaml.safe_load(open("config/ranges.yaml", encoding="utf-8"))["names"]
    for x in u: x["name"] = x["name"] or names.get(x["s"], "")
    return u


def fetch(a):
    if a["s"] == "HYPEUSDT": return hyperliquid.bars("HYPE", "HYPE32196-USD")
    if a["kind"] == "crypto":
        return tuple(crypto.klines(a["s"], tf, limit=k) for tf, k in (("1d", 1000), ("1w", 1000), ("4h", 300)))
    d, w = equity.klines(a["s"], "1d"), equity.klines(a["s"], "1w")
    if a["s"] in LISTED:                             # futures: rebuild from the contracts people trade
        d = futures.stitch(d if len(d) > 60 else d.iloc[:0], LISTED[a["s"]])
        name = d.attrs.get("contract"); w = futures.weekly(d, w); d.attrs["contract"] = name
    now = dt.datetime.now(dt.timezone.utc)
    if len(d) and now.hour < 21:                     # today's bar is still forming
        d = d[d.datetime.dt.date < now.date()]
    # Yahoo's newest weekly bar is this week's, still open
    return d, w[w.datetime.dt.date < now.date() - dt.timedelta(days=now.weekday())], None


def large(g, d, t0):
    """The bigger range around the current one. Edges: the extremes between its start and the day it was set; a daily close beyond one is then reported, never absorbed.
    d: daily candles reaching back to the start. t0: first day on the page's daily chart; a range that starts before it also gets weekly candles."""
    T = d.datetime; cut = lambda a, b: d[(T >= str(a)) & (T <= str(b))]; x = cut(g["start"], g["set"])
    if not len(x) or T.iloc[0] > pd.Timestamp(str(g["start"])): raise ValueError("candles do not reach back to " + str(g["start"]))
    lo, hi, after = x.low.min(), x.high.max(), d[T > str(g["set"])].close.values; out = 0
    for c in after[::-1]:                            # closes in a row beyond an edge, up to now
        s = 1 if c > hi else -1 if c < lo else 0
        if not s or out * s < 0: break
        out += s
    r = dict(start=str(g["start"]), lo=lo, hi=hi, age=(T.iloc[-1] - pd.Timestamp(str(g["start"]))).days, a=(pd.Timestamp(str(g["start"])) - t0).days, out=out, past=[])
    if r["a"] < 0:
        k = T.dt.to_period("W-SUN"); w = d.groupby(k).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")); w.insert(0, "datetime", w.index.start_time); w = w.reset_index(drop=True); nd = noodle.money_noodle(w); L = lambda v, n: [sig(q, n) for q in v]
        r["wk"] = dict(t=[q.strftime("%Y-%m-%d") for q in w.datetime], **{c: L(w[n], 5) for c, n in zip("ohlc", ("open", "high", "low", "close"))}, nu=L(nd["upper"], 5), nl=L(nd["lower"], 5), rsi=L(osc.rsi(w), 3), dss=L(osc.dss(w), 3), eh=L(osc.ehlers_stoch(w), 3))
        r["past"] = [dict(id=str(a), brk=str(b), lo=cut(a, b).low.min(), hi=cut(a, b).high.max(), dir=1 if d[T > str(b)].close.iloc[:60].mean() > cut(a, b).close.median() else -1) for a, b in g.get("past", ())]
    return clean(r)


def payload(a, A):
    d, n, R = A["d1"], len(A["d1"]), A["engine"]
    k0 = max(0, n - BARS)
    day = lambda i: None if i is None else d.datetime.iloc[int(i)].strftime("%Y-%m-%d")
    nd = noodle.money_noodle(d)
    x = d.iloc[k0:]
    hist = [dict(id=r["id"], lo=r["lo"], hi=r["hi"], a=r["start_i"] - k0,
                 b=(r["end_i"] if r["end_i"] is not None else n - 1) - k0, est=day(r["est_i"]),
                 conf=day(r["conf_i"]), brk=day(r["brk_i"]), dir=r["brk_dir"], status=r["status"],
                 sweeps=r["sweeps"], merges=r["merges"], failed=sum(b["result"] == "failed" for b in r["breaks"]), vol=r["vol_x"], first=r["first"], wild=[j - k0 for j in r.get("wild", ()) if j >= k0])
            for r in R["ranges"] if (r["end_i"] if r["end_i"] is not None else n) > k0]
    f = R["forming"] if A["status"] == "FORMING" else None
    out = dict(
        s=a["s"], name=a["name"], tv=a["tv"], kind=a["kind"], price=A["price"], atr=A["atr"],
        status=A["status"], age=A["age"], risk=A["risk"], bias=A["bias"], plans=A["plans"],
        bounce=A["bounce"], reached=A["reached"], signals=A["signals"], cycle=A["macro"] and A["macro"][:2],
        verdict=A["verdict"], spans=A["spans"], contract=d.attrs.get("contract"),
        swing=A["swing"] and {k: [A["swing"][k]["i"] - k0, A["swing"][k]["p"], day(A["swing"][k]["i"])] for k in "ab"},
        rolls=[i - k0 for i in range(k0, n) if d["roll"].iloc[i]] if "roll" in d else [],
        range=next((h for h in hist[::-1] if h["brk"] is None), None) if R["active"] else hist[-1] if A["kept"] and hist else None, ranges=hist,
        brk=(lambda b: b and dict(dir=b["brk_dir"], conf=b["conf"], since=day(b["brk_i"]), retests=b["retests"], freak=b.get("by_freak") or None,
                                 lo=b["lo"], hi=b["hi"]))(None if R["active"] else R["broken"]),
        forming=f and dict(q=[f["Q"]["i"] - k0, f["Q"]["p"]], p=[f["P"]["i"] - k0, f["P"]["p"]],
                           t=f["P"]["t"], known=day(f["P"]["known"]), vol=f["P"]["vol_x"]),
        forks={k: dict(kind=g["kind"], counts=g["counts"], x0=g["x0"] - k0, y0=g["y0"], m=g["m"],
                       half=g["half"], broke=g["state"]["broke"], pts=[[p[0] - k0, p[1]] for p in g["pts"]]) for k, g in A["forks"].items()},
        levels=[dict(l, i=l["i"] - k0) if "i" in l else l for l in A["levels"]
                if l["hi"] > d.low.iloc[k0:].min() * .7 and l["lo"] < d.high.iloc[k0:].max() * 1.3],
        t=[q.strftime("%Y-%m-%d") for q in x.datetime],
        **{c: [sig(v, 5) for v in x[k]] for c, k in zip("ohlc", ("open", "high", "low", "close"))},
        nu=[sig(v, 5) for v in nd["upper"].iloc[k0:]], nl=[sig(v, 5) for v in nd["lower"].iloc[k0:]],
        rsi=[sig(v, 3) for v in A["series"]["RSI"][k0:]], dss=[sig(v, 3) for v in A["series"]["DSS"][k0:]],
        eh=[sig(v, 3) for v in A["series"]["Ehlers stoch"][k0:]])
    return clean(out)


def summary(p):
    v = p["verdict"]
    live = [q for q in p["plans"] if q["state"] in ("at", "near", "wait")]
    q, r = (live[0] if live else None), p["range"]
    return dict(s=p["s"], name=p["name"], kind=p["kind"], price=p["price"], status=p["status"], age=p["age"],
                risk=bool(p["risk"]), bias=p["bias"], side=v["side"], lean=v["lean"], score=v["score"], long=v["long"], short=v["short"], avg=p["spans"] and p["spans"]["mean"], conf=p["brk"] and p["brk"]["conf"], asof=p["t"][-1],
                pos=r and round(float(np.log(p["price"] / r["lo"]) / np.log(r["hi"] / r["lo"])), 3), ticket=[t["side"] for t in p.get("ticket", {}).get("open", [])][:1],
                next=q and {k: q[k] for k in ("name", "side", "dist", "state", "score", "turned", "with_bias", "entry", "system")})


def remember(ledger, sym, ranges, today):
    book = ledger.setdefault(sym, {})
    for r in ranges:
        e = book.setdefault(r["id"], {})
        for k in ("est", "conf", "brk"):
            if r[k] and k not in e:
                late = (today - dt.date.fromisoformat(r[k])).days
                e[k] = dict(date=r[k], lo=r["lo"], hi=r["hi"], live=late <= 4)
                if k == "brk": e[k]["dir"] = r["dir"]
        if "brk" in e and not r["brk"]:                # the break failed: keep that fact too
            e.setdefault("failed_breaks", []).append(e.pop("brk"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=""); ap.add_argument("--standalone", default="")
    a = ap.parse_args()
    cfg = yaml.safe_load(open("config/ranges.yaml", encoding="utf-8"))
    uni, today = universe([s for s in a.only.split(",") if s]), dt.datetime.now(dt.timezone.utc).date()
    os.makedirs(OUT, exist_ok=True)
    lp = f"{OUT}/ledger.json"
    ledger = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else {}
    rows, full, failed = [], {}, []

    def job(x):
        try:
            d, w, h = fetch(x)
            if d is None or len(d) < 120: return x, None, "under 120 daily bars"
            c = dict(cfg, macro_reversal=cfg["macro_reversal" if x["kind"] == "crypto" else "macro_reversal_tradfi"])
            b = rg.bounce_series(d, mult=cfg["bounce_atr_mult"],
                                 fixed=cfg["bounce_btc"] if x["s"] == "BTCUSDT" else None)
            q = own = None
            if x["s"] in lt.COINS:                       # a problem here must not cost the coin its page
                try: q = lt.history(x["s"]); L_ = lt.ranges(lt.COINS[x["s"]], q); own = lt.engine_ranges(d.reset_index(drop=True), lt.COINS[x["s"]], *L_)
                except Exception as e: q = own = None; print("  no ticket for", x["s"], type(e).__name__, e)
            p = payload(x, rs.assess(x["s"], d, w, h, b, c, today, own))
            if x["s"] in cfg["large"]:
                try: p["large"] = large(cfg["large"][x["s"]], L_[0] if own else d.reset_index(drop=True), pd.Timestamp(p["t"][0]))
                except Exception as e: print("  no large range for", x["s"], type(e).__name__, e)
            if own:
                p["ticket"] = clean(lt.build(x["s"], q, today, *L_))
                try: p["candle_vol"] = candle_odds.refresh(x["s"], q, f"{OUT}/candles_{x['s']}.json", today)          # the page's live candle odds
                except Exception as e: print("  no candle odds for", x["s"], type(e).__name__, e)
            return x, p, None
        except Exception as e:
            return x, None, f"{type(e).__name__}: {e}"

    LISTED.update(futures.load([x["s"] for x in uni if x["s"].endswith("=F")], today))
    # yfinance keeps global state and is not thread-safe, so tradfi goes one at a time
    with ThreadPoolExecutor(8) as ex:
        done = list(ex.map(job, [x for x in uni if x["kind"] == "crypto"]))
    done += [job(x) for x in uni if x["kind"] != "crypto"]
    for x, p, err in done:
        if err: failed.append(f"{x['s']} ({err})"); continue
        if "ticket" in p: p["ticket"] = lt.remember(p["s"], p["ticket"], today)
        rows.append(summary(p)); full[p["s"]] = p
        remember(ledger, p["s"], p["ranges"], today)
        json.dump(p, open(f"{OUT}/{p['s']}.json", "w", encoding="utf-8"), separators=(",", ":"))
    if not rows: raise SystemExit("nothing built: " + "; ".join(failed[:5]))
    rows.sort(key=lambda r: (not r["side"], -r["score"]))
    idx = dict(built=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), rows=rows, failed=failed)
    json.dump(ledger, open(lp, "w", encoding="utf-8"), indent=0, sort_keys=True)
    json.dump(idx, open(f"{OUT}/index.json", "w", encoding="utf-8"), separators=(",", ":"))
    html = open("src/ranges_page.html", encoding="utf-8").read()
    open("docs/ranges.html", "w", encoding="utf-8").write(html)
    if a.standalone:
        blob = json.dumps(dict(index=idx, full=full), separators=(",", ":")).replace("</", "<\\/")
        open(a.standalone, "w", encoding="utf-8").write(
            html.replace("/*INLINE*/", "window.INLINE=" + blob + ";"))
    n = lambda k: sum(1 for r in rows if r["side"] == k)
    print(f"ranges: {len(rows)} assets, {n(1)} long, {n(-1)} short, {n(0)} no trade, {len(failed)} skipped")
    for f in failed[:12]: print("  skipped", f)


if __name__ == "__main__":
    main()
