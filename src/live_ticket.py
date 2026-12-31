"""BTC and ETH range tickets for the live page. Same code path as the backtest (liquid.book, edge_ticket), frozen odds.

config/ticket_model.json   the odds model, fitted once on BTC, ETH, metals, energy and indices up to Sep 2026 trades
docs/ranges/tickets.json   the memory: a ticket's entry, stop, targets, odds and sell % are written once and never changed;
                           only its progress is. live=true means it was logged within two days of the signal.
Everything uses closed daily candles; progress is followed on closed 4H candles."""
import datetime as dt, json, os, time, warnings
import numpy as np, pandas as pd
import edge_ticket as et, liquid as lq, liquid_ticket as lt
from detectors import living_range as lr
from fetch import crypto

COINS, LOG, MODEL = {"BTCUSDT": "BTC", "ETHUSDT": "ETH"}, "docs/ranges/tickets.json", "config/ticket_model.json"
DAY, H4 = pd.Timedelta(days=1), pd.Timedelta(hours=4)


def history(sym, start="2017-08-17"):
    """Every closed 4H candle since listing, up to the last closed day."""
    t, L = int(pd.Timestamp(start).timestamp() * 1e3), []
    while True:
        d = crypto.klines(sym, "4h", start_ms=t)
        if not len(d): break
        L.append(d); t = int(d.datetime.iloc[-1].timestamp() * 1e3) + 14400000
        if len(d) < 999 or t > time.time() * 1e3: break
    d = pd.concat(L, ignore_index=True).drop_duplicates("datetime"); today = pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())
    return d[d.datetime < today].reset_index(drop=True)


def ranges(k, q):
    d = lq.daily(q); Z, done = lq.ranges(d, k, lt.MULT); return d, Z, done


def engine_ranges(d1, k, d, Z, done):
    """The living range in the shape the page's older engine uses, indexed on d1's rows."""
    at = {t: i for i, t in enumerate(d1.datetime)}; h, l, D = d.high.values, d.low.values, d.datetime; idx = lambda i: at.get(D[i], -1); out = []
    def one(x, end):
        s = x["start"]; v = slice(s, (len(d) if end is None else end) ); est = x.get("est"); far = x.get("far_i", s)
        return dict(id=D[s].strftime("%Y-%m-%d"), lo=float(x["lo"]), hi=float(x["hi"]), start_i=max(idx(s), 0), second_i=max(idx(far), 0), end_i=None if end is None else idx(end),
                    est_i=None if est is None or idx(est) < 0 else idx(est), conf_i=None, brk_i=None if end is None else idx(end), brk_dir=x.get("dir", 0), status="ESTABLISHED" if x["phase"] == "established" else "EARLY",
                    sweeps=int(((h[v] > x["hi"]) | (l[v] < x["lo"])).sum()), merges=0, breaks=[dict(result="failed")] * len(x.get("moves", ())), vol_x=None, first="H" if x["first"] > 0 else "L", retests=0)
    for x in done:
        if "conf" in x and x["end"] - x["start"] >= 10 and idx(x["end"]) >= 0: out.append(one(x, x["end"]))
    z = Z[-1]; act = None
    if z:
        full = next((x for x in done if "conf" not in x and x["start"] == z["start"]), {}); act = one(dict(full, **{a: z[a] for a in ("start", "lo", "hi", "phase", "first")}), None); out.append(act)
    span = [(D[x["end"]] - D[x["start"]]).days for x in done if "conf" in x and x["end"] - x["start"] >= 10]
    return dict(active=act, ranges=out, spans=span)


def model(): m = json.load(open(MODEL)); return np.array(m["w"]), m["cuts"], m["record"]


def _body(x, w, cuts):
    r = x["r"]; s = r["side"]; p = et.chance(x, w); g = et.grade(p[0], cuts); ok = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)
    name = lambda u: {.31: f"TP1 at {.31 if s > 0 else .69}", .5: "TP2 at 0.5", 1.: "TP3 range " + ("high" if s > 0 else "low"), 1.5: "Runner"}[u]
    return dict(side=s, entry=float(r["e"]), stop=float(r["e"] - s * r["S"]), grade=g, lo=float(r["lo"]), hi=float(r["hi"]),
                bd_stop=[ok(x["L"]["ws"]), ok(x["L"]["ms"])], tps=[dict(name=name(u), p=float(lt.target(r, u)[0]), rr=round(float(t), 1), chance=round(float(c), 2), week=ok(x["L"]["w"][u]), month=ok(x["L"]["m"][u]), sell=v) for u, t, c, v in zip(et.LV, x["ts"], p, et.SPLIT[g])])


def touches(k, d, Z, i):
    """BTC only, information only: how often each range edge had been touched when price last crossed the middle, by day i.
    Never feeds the odds, the grade or the sell %. Counted at the crossing because that is what was tested: at the edge itself one side has always just been touched.
    lean is -1 when the high was touched more (5 of 5 past BTC ranges broke down), else 0: a low touched more did no better than shuffled prices."""
    if k != "BTC" or Z[i] is None: return None
    a = Z[i]["start"]; j = i; c, h, l = d.close.values, d.high.values, d.low.values
    while j > 0 and Z[j - 1] is not None and Z[j - 1]["start"] == a: j -= 1
    up = lambda n: c[n] > lr.fib(Z[n]["lo"], Z[n]["hi"], .5)
    for n in range(i, j, -1):
        z = Z[n]
        if up(n) == up(n - 1) or z["age"] < 15 or z["out"]: continue
        W = np.log(z["hi"] / z["lo"]); v = slice(a, n + 1); lo, hi = lq.visits(h[v], l[v], z["lo"], 1, W), lq.visits(h[v], l[v], z["hi"], -1, W)
        return dict(low=int(lo), high=int(hi), lean=-1 if hi > lo else 0, asof=f"{d.datetime[n]:%Y-%m-%d}")
    return dict(low=None, high=None, lean=0, asof=None)


def waiting(k, d, z, s, w, cuts):
    """The ticket IF price pokes half a percent past this edge and the day closes half a percent back inside."""
    E = z["lo"] if s > 0 else z["hi"]; e = E * (1 + s * .005); S = abs(e - E * (1 - s * .005) * (1 - s * et.STOP)); a = float((d.high - d.low).rolling(14).mean().iloc[-1]); H = np.log(z["hi"] / z["lo"]); i = len(d) - 1
    r = dict(name=k, cls="crypto", date=d.datetime[i], i=i, side=s, e=e, S=S, lo=z["lo"], hi=z["hi"], start=z["start"], age=z["age"], phase=z["phase"], slope=z["shape"] * s, stop_atr=S / a, height=H / float(np.log(1 + lq.swing(d, k, lt.MULT))[i]), dss=50, ehl=50)
    nan = dict.fromkeys(lt.LV, np.nan); L = dict(w=nan, m=nan, ws=np.nan, ms=np.nan); x = dict(r=r, L=L, ts=[lt.target(r, u)[1] for u in et.LV]); x["rows"] = [et.feats(r, u, t, L) for u, t in zip(et.LV, x["ts"])]
    return _body(x, w, cuts)


def signals(k, q, w, cuts, d, Z, days=60):
    """Every ticket whose signal came in the last `days`, oldest first, with its progress so far."""
    x = q.iloc[-1]; tail = pd.DataFrame([dict(datetime=x.datetime.floor("D") + DAY, open=x.close, high=x.close, low=x.close, close=x.close, volume=0.)])      # a flat stub for the day now forming, so a signal on the last closed day is seen today, not tomorrow
    X = et.harvest((k, pd.concat([q, tail], ignore_index=True))); last = q.datetime.iloc[-1]; out, seen = [], {}
    for x in X:
        r = x["r"]; day = r["date"]; edge = seen.setdefault((r["side"], r["start"]), []); gone = sum(1 for t in edge if t <= day + DAY and (day - t).days <= 45)          # stop-outs already known when this signal came
        t0 = day + DAY; when = lambda n: None if n is None or n == 9999 else (t0 + H4 * int(n)).strftime("%Y-%m-%d")
        if x["stopped"] < 9999 and not x["hit"][0]: edge.append(t0 + H4 * (x["stopped"] + 1))
        if (last - day).days > days: continue
        b = _body(x, w, cuts); sold = [(v, h) for v, h in zip(et.SPLIT[b["grade"]], x["hit"]) if v]; over = last >= day + DAY * (1 + lq.HOLD); state = "stopped" if x["stopped"] < 9999 else "done" if all(h for _, h in sold) else "timed out" if over else "open"
        if x["stopped"] < 9999 and all(h for _, h in sold): state = "done"
        res = float(np.array(x["one"]) @ np.array(et.SPLIT[b["grade"]]))
        out.append(dict(b, key=f"{k}-{day:%Y-%m-%d}-{'long' if b['side'] > 0 else 'short'}", date=f"{day:%Y-%m-%d}", earlier_stops=gone, touches=touches(k, d, Z, r["i"]), progress=dict(state=state, hits=[when(n) for n in x["days"]], stopped=when(x["stopped"]) if state == "stopped" else None, R=round(res, 2), asof=f"{last:%Y-%m-%d}")))
    return out


def build(sym, q, today, d=None, Z=None, done=None):
    """-> the block the page shows, plus the log rows for this coin."""
    warnings.filterwarnings("ignore"); k = COINS[sym]; w, cuts, rec = model()
    if d is None: d, Z, done = ranges(k, q)
    S = signals(k, q, w, cuts, d, Z); z = Z[-1]
    return dict(signals=S, waiting=[] if not z else [dict(waiting(k, d, z, s, w, cuts), touches=touches(k, d, Z, len(d) - 1)) for s in (-1, 1) if not any(v["side"] == s and v["progress"]["state"] == "open" for v in S)], record=rec, asof=f"{d.datetime.iloc[-1]:%Y-%m-%d}")


def remember(sym, block, today):
    """Write new tickets once; afterwards only their progress moves. The page is given the logged version."""
    log = json.load(open(LOG, encoding="utf-8")) if os.path.exists(LOG) else {}
    for x in block["signals"]:
        o = log.get(x["key"])
        if o is None: log[x["key"]] = dict(x, live=(today - dt.date.fromisoformat(x["date"])).days <= 2, logged=today.isoformat())
        else: o["progress"] = x["progress"]
    json.dump(log, open(LOG, "w", encoding="utf-8"), indent=0, sort_keys=True)
    mine = sorted((v for a, v in log.items() if a.startswith(COINS[sym] + "-")), key=lambda v: v["date"])
    return dict(open=[v for v in mine if v["progress"]["state"] == "open"][::-1], past=[v for v in mine if v["progress"]["state"] != "open"][-8:][::-1], waiting=block["waiting"], record=block["record"], asof=block["asof"])
