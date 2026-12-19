#!/usr/bin/env python3
"""Build the Event Studies page: docs/events.html + docs/events/*.json.

Asset prices lined up on event dates - mega IPOs, the start of Fed hiking and
cutting cycles, yield-curve inversions, recessions, elections, halvings,
crypto crises and more (config/events.yaml).

Two views:
  ALIGNED   the asset's CURRENT path, rebased to 0% at its last close, is
            always drawn; every event you switch on lays the same asset's path
            from the time of that event over it, rebased to 0% on its own day 0,
            with the mean or median across events and the interquartile band.
            The Now curve has no right-hand half - that is what the event
            curves are for.
            On the PRICE y-axis the first event picked sets day 0: the axis
            reads in the asset's close on that date, and every other curve is
            scaled to meet that same price at day 0 and laid over it.
  TIMELINE  the asset's whole history with a vertical line at each event, and
            optionally the Fed funds rate with hike/cut cycle starts marked.

Every horizon in the table is set against the same asset's ordinary days:
the mean forward return from ALL days, and a p-value from drawing the same
number of random anchor days 2,000 times. An event set that cannot beat
random dates is a story, not a pattern - the page says which.

  python src/build_events.py
"""
import json, os, sys, datetime as dt
import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fetch import longhist, fed, fomc

OUT = "docs"

# Match build_cycles: refresh every scheduled run, not once a day. Within one
# build-boards run the cycles step has already refilled the cache, so this
# costs no extra fetches - it only stops a 24h-old file being served.
REFRESH_DAYS = 0.17
EPOCH = pd.Timestamp("1970-01-01")


# ------------------------------------------------------------------ derived sets
def _first_after_run(s, cond_now, cond_before, min_run):
    """Dates where cond_now holds today and cond_before held for min_run obs."""
    v = s["v"].to_numpy(float)
    d = s["date"].to_numpy()
    out, run = [], 0
    for i in range(len(v)):
        if cond_now(v[i]) and run >= min_run:
            out.append(pd.Timestamp(d[i]))
            run = 0
        run = run + 1 if cond_before(v[i]) else 0
    return out


# Presidential-cycle year, the same convention as the composites page: the
# election is in a year divisible by four.
PCY = {1: ("y1", "Post-election (Y1)"), 2: ("y2", "Midterm (Y2)"),
       3: ("y3", "Pre-election (Y3)"), 0: ("y4", "Election year (Y4)")}
FOMC_GROUPS = [("q1", "Q1 meetings"), ("q2", "Q2 meetings"), ("q3", "Q3 meetings"),
               ("q4", "Q4 meetings"),
               ("y1", "Post-election (Y1)"), ("y2", "Midterm (Y2)"),
               ("y3", "Pre-election (Y3)"), ("y4", "Election year (Y4)"),
               ("hike", "Hiked at this meeting"), ("cut", "Cut at this meeting"),
               ("hold", "Held rates"), ("emergency", "Emergency / unscheduled")]


def fomc_events():
    """Scheduled FOMC meetings since 1994, plus unscheduled gatherings that
    actually moved the rate, each tagged with the groups it belongs to.

    1994 is the start because that is when the FOMC began announcing decisions
    on the day; earlier meetings were not announcements and cannot be studied
    as ones. Press conferences are deliberately NOT a group: the marker only
    exists on the Fed's current-calendar pages, so the history is incomplete
    and a group built on it would be silently wrong.
    """
    df = fomc.meetings()
    out = []
    today = dt.date.today()
    for r in df.itertuples():
        d = r.date.date()
        # The Fed publishes next year's calendar. A meeting that has not
        # happened is not an observation, and it would sit in the set
        # inflating its count with nothing to study.
        if d >= today:
            continue
        emergency = r.kind in ("unscheduled", "call")
        if r.kind in ("cancelled", "notation"):
            continue
        if emergency and r.decision in (None, "hold"):
            continue            # a routine call that changed nothing is not an event
        g = ["q%d" % ((d.month - 1) // 3 + 1), PCY[d.year % 4][0]]
        if isinstance(r.decision, str):
            g.append(r.decision)
        if emergency:
            g.append("emergency")
        lab = ("Emergency %s" if emergency else "FOMC %s") % d.strftime("%d %b %Y")
        if isinstance(r.decision, str):
            lab += " (%s)" % r.decision
        out.append({"date": str(d), "label": lab, "g": g})
    return out


_MEET = None


def _announced(day):
    """A cycle start dated by the FOMC ANNOUNCEMENT, not by the target's
    effective date.

    fed.cycles() reads the dates off DFEDTAR/DFEDTARU, whose step is normally
    the day AFTER the decision - the 2022 hiking cycle comes out as 17 March
    when the market repriced on the 16th, and 2019 and 2024 are a day late the
    same way. FRED is not even consistent about it: the 2015 liftoff steps on
    the announcement day itself. So snap back to the meeting that caused it,
    when there is one in the four days before.

    Before 1994 there is nothing to snap to - the FOMC did not announce - and
    the effective date stands, which is the best the period allows.
    """
    global _MEET
    if _MEET is None:
        try:
            _MEET = sorted(d.date() for d in fomc.meetings()["date"])
        except Exception:
            _MEET = []
    d = pd.Timestamp(day).date()
    near = [m for m in _MEET if 0 <= (d - m).days <= 4]
    return str(near[-1]) if near else day


def derived(kind):
    if kind == "fomc":
        return fomc_events()
    if kind in ("fed_hike", "fed_cut"):
        k = "hike" if kind == "fed_hike" else "cut"
        return [{"date": _announced(c["date"]), "label": "%s %s (%dbp over %d moves)"
                 % (k.capitalize(), c["date"][:7], c["size_bp"], c["moves"])}
                for c in fed.cycles() if c["kind"] == k]
    if kind in ("curve_inversion", "curve_uninversion"):
        s = fed.fred_series("T10Y2Y")
        if kind == "curve_inversion":   # below zero after ~6 months above
            ds = _first_after_run(s, lambda x: x < 0, lambda x: x >= 0, 126)
            lab = "10y-2y inverts"
        else:                            # back above zero after ~3 months below
            ds = _first_after_run(s, lambda x: x > 0, lambda x: x <= 0, 63)
            lab = "10y-2y un-inverts"
        return [{"date": str(d.date()), "label": "%s %s" % (lab, d.strftime("%b %Y"))} for d in ds]
    if kind == "recession":
        s = fed.fred_series("USREC")
        v = s["v"].to_numpy(float)
        out = []
        for i in range(1, len(v)):
            if v[i] == 1 and v[i - 1] == 0:
                d = pd.Timestamp(s["date"].iloc[i])
                out.append({"date": str(d.date()), "label": "Recession begins %s" % d.strftime("%b %Y")})
        return [e for e in out if e["date"] >= "1925-01-01"]
    if kind == "elections":
        out = []
        for y in range(1928, dt.date.today().year + 1, 4):
            nov1 = dt.date(y, 11, 1)
            # Tuesday after the first Monday: first Monday is Nov 1-7, so the
            # Tuesday falls on Nov 2-8.
            mon = nov1 + dt.timedelta(days=(0 - nov1.weekday()) % 7)
            out.append({"date": str(mon + dt.timedelta(days=1)), "label": "Election %d" % y})
        return out
    raise ValueError("unknown derived set %r" % kind)


# Reference dates worth laying an event against that are NOT in the set itself:
# the last FOMC move for a rate-cycle study, the last inauguration for an
# election study, and so on. Computed once from data already loaded here.
SUGGEST = {
    "fed_hikes":     ["fomc_hike", "fomc_last", "recession", "inversion"],
    "fed_cuts":      ["fomc_cut", "fomc_last", "recession", "inauguration"],
    "fomc":          ["fomc_last", "fomc_hike", "fomc_cut", "recession"],
    "qe_qt":         ["fomc_last", "fomc_cut", "recession"],
    "elections":     ["inauguration", "election", "fomc_last"],
    "recessions":    ["recession", "inversion", "fomc_cut"],
    "curve":         ["inversion", "uninversion", "fomc_last", "recession"],
    "uncurve":       ["uninversion", "inversion", "fomc_last", "recession"],
    "halvings":      ["halving", "fomc_last", "election"],
    "crypto_access": ["halving", "fomc_last", "inauguration"],
    "crypto_crises": ["halving", "fomc_last", "recession"],
    "ipos":          ["fomc_last", "inauguration", "recession"],
    "shocks":        ["fomc_last", "recession", "inversion"],
}
SUGGEST_DEFAULT = ["fomc_last", "recession", "inauguration"]


def _inauguration(elections):
    """20 January after the most recent election. The date moved from 4 March
    with the 20th Amendment in 1937, which no 'most recent' case can reach."""
    if not elections:
        return None
    y = int(elections[-1]["date"][:4]) + 1
    d = dt.date(y, 1, 20)
    if d > dt.date.today():                 # elected but not yet sworn in
        y -= 4
        d = dt.date(y, 1, 20)
    return {"date": str(d), "label": "Inauguration %d" % y}


def suggest_pool(sets):
    by = {x["id"]: x for x in sets}
    last = lambda sid: (by[sid]["events"][-1] if by.get(sid) and by[sid]["events"] else None)
    pool = {}

    # The FOMC calendar runs ahead of today - the Fed publishes next year's
    # meetings - and a "last" anything must have happened.
    today = str(dt.date.today())

    def put(key, ev, label):
        if ev and ev["date"] <= today:
            pool[key] = {"k": key, "date": ev["date"], "label": label}

    try:
        fo = fomc_events()
    except Exception:
        fo = []
    fo = [e for e in fo if e["date"] <= today]
    put("fomc_last", fo[-1] if fo else None, "Last FOMC meeting")
    put("fomc_hike", next((e for e in reversed(fo) if "hike" in e["g"]), None), "Last FOMC hike")
    put("fomc_cut", next((e for e in reversed(fo) if "cut" in e["g"]), None), "Last FOMC cut")
    put("recession", last("recessions"), "Last recession began")
    put("inversion", last("curve"), "Last 10y-2y inversion")
    put("uninversion", last("uncurve"), "Last 10y-2y un-inversion")
    put("halving", last("halvings"), "Last halving")
    put("election", last("elections"), "Last election day")
    ina = _inauguration((by.get("elections") or {}).get("events"))
    if ina:
        pool["inauguration"] = {"k": "inauguration", **ina}
    for k, v in pool.items():
        if k != "inauguration":
            v["label"] = "%s · %s" % (v["label"], v["date"])
    return pool


def attach_suggestions(sets):
    pool = suggest_pool(sets)
    for st in sets:
        keys = SUGGEST.get(st["id"], SUGGEST_DEFAULT)
        seen, out = set(), []
        for k in keys:
            v = pool.get(k)
            # A suggestion that is already an event of this set is noise: it is
            # one line up in the same dropdown.
            if not v or v["date"] in seen or any(e["date"] == v["date"] for e in st["events"]):
                continue
            seen.add(v["date"])
            out.append({"date": v["date"], "label": v["label"]})
        st["suggest"] = out
    return sets


def resolve_sets():
    cfg = yaml.safe_load(open(os.path.join("config", "events.yaml"), encoding="utf-8"))
    out = []
    for sid, spec in cfg["sets"].items():
        try:
            evs = derived(spec["derived"]) if spec.get("derived") else [
                {"date": str(pd.Timestamp(str(e["date"])).date()), "label": str(e["label"]),
                 "verified": e.get("verified"),
                 # A hand-written tag doubles as a group, so "crypto" on a few
                 # IPOs gives a crypto-IPO curve without a second mechanism.
                 "g": [e["tag"]] if e.get("tag") else []} for e in spec["events"]]
        except Exception as e:
            print("  set %-14s FAILED: %s" % (sid, str(e)[:80]))
            continue
        if not evs:
            print("  set %-14s skipped - no events" % sid)
            continue
        if spec.get("derived") == "fomc":
            groups = [{"id": g, "label": l} for g, l in FOMC_GROUPS]
        else:
            seen = []
            for e in evs:
                for g in e.get("g") or []:
                    if g not in seen:
                        seen.append(g)
            nice = {"qe": "QE announcements", "qt": "QT starts", "crypto": "Crypto-related"}
            groups = [{"id": g, "label": nice.get(g, g.capitalize())} for g in seen]
        groups = [g for g in groups if any(g["id"] in (e.get("g") or []) for e in evs)]
        out.append({"id": sid, "title": spec["title"], "blurb": spec.get("blurb", "").strip(),
                    "derived": spec.get("derived"), "groups": groups,
                    "events": sorted(evs, key=lambda e: e["date"])})
        print("  set %-14s %3d events, %d groups%s"
              % (sid, len(evs), len(groups), " (derived)" if spec.get("derived") else ""))
    return attach_suggestions(out)


# ------------------------------------------------------------------ asset files
def write_asset(key):
    df = longhist.load(key, refresh_days=REFRESH_DAYS)
    if df is None or df.empty:
        print("  %-7s NO DATA" % key)
        return None
    df = df.dropna(subset=["close"]).sort_values("datetime")
    df = df[df["close"] > 0].drop_duplicates("datetime", keep="last")
    days = ((pd.to_datetime(df["datetime"]).dt.normalize() - EPOCH).dt.days).to_numpy(int)
    c = df["close"].to_numpy(float)
    doc = {"key": key, "name": longhist.SYMBOLS[key][0],
           "d0": int(days[0]), "dd": np.diff(days).astype(int).tolist(),   # delta-encoded days
           "c": [float("%.6g" % v) for v in c]}
    p = os.path.join(OUT, "events", key + ".json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"))
    print("  %-7s %6d bars  %s -> %s  %4dkB" % (key, len(c), df["datetime"].iloc[0].date(),
                                                 df["datetime"].iloc[-1].date(), os.path.getsize(p) // 1024))
    return {"key": key, "name": doc["name"], "first": str(df["datetime"].iloc[0].date()),
            "last": str(df["datetime"].iloc[-1].date())}


PAGE = r"""<!doctype html>
<html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Event Studies</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<style>
:root{--bg:#131722;--panel:#1a1e29;--line:#2a2e39;--txt:#d1d4dc;--dim:#787b86;--actual:#2196f3;--up:#26a69a;--dn:#ef5350}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--txt);font:14px/1.5 -apple-system,Segoe UI,sans-serif;margin:0;padding:20px}
a{color:#2196f3}
h1{font-size:18px;margin:0 0 4px;font-weight:600}
.sub{color:var(--dim);font-size:12px;margin-bottom:16px}
.wrap{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap}
.side{width:236px;flex:none}
.main{flex:1;min-width:420px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:12px 14px;margin-bottom:12px}
.card h3{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);margin:0 0 10px;font-weight:600;display:flex;justify-content:space-between;align-items:baseline}
.card h3 a{font-size:10.5px;text-transform:none;letter-spacing:0;font-weight:400;cursor:pointer;color:var(--dim)}
.card h3 a:hover{color:var(--txt)}
select{width:100%;background:var(--bg);color:var(--txt);border:1px solid var(--line);border-radius:3px;padding:6px 8px;font:inherit}
.seg{display:flex;border:1px solid var(--line);border-radius:3px;overflow:hidden}
.seg button{flex:1;background:var(--bg);color:var(--dim);border:0;padding:7px 4px;font:inherit;font-size:12px;cursor:pointer}
.seg button.on{background:#2a3142;color:#fff;font-weight:600}
.seg + .seg{margin-top:6px}
label.ck{display:flex;align-items:center;gap:7px;padding:3px 0;cursor:pointer;font-size:13px}
label.ck input{accent-color:#2196f3;margin:0}
label.ck.off{opacity:.4;cursor:default}
.sw{width:11px;height:11px;border-radius:2px;flex:none}
.blurb{color:var(--dim);font-size:11.5px;margin-top:8px;line-height:1.45}
.picks{display:flex;gap:14px;flex-wrap:wrap;align-items:flex-start;background:var(--panel);
  border:1px solid var(--line);border-radius:4px;padding:11px 13px;margin-bottom:10px}
.pk{display:flex;flex-direction:column;gap:5px;min-width:250px;flex:1}
.pk h4{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);margin:0;font-weight:600;
  display:flex;align-items:center;gap:6px}
.pk h4 i{text-transform:none;letter-spacing:0;font-weight:400;font-style:normal;opacity:.7}
.pk input[type=date]{background:var(--bg);color:var(--txt);border:1px solid var(--line);border-radius:3px;
  padding:6px 8px;font:inherit;width:100%}
.pk .mini{color:var(--dim);font-size:11px;min-height:1.2em}
.pkfoot{flex-basis:100%;color:var(--dim);font-size:11.5px;border-top:1px solid var(--line);padding-top:8px;margin-top:2px}
.grp label{display:flex;align-items:center;gap:7px;padding:2px 0;cursor:pointer;font-size:12.5px}
.grp label.none{opacity:.35;cursor:default}
.grp label .n{margin-left:auto;color:var(--dim);font-size:11px;font-variant-numeric:tabular-nums}
.grp hr{border:0;border-top:1px solid var(--line);margin:7px 0}
.warn{background:#3a2a1b;color:#ffb74d;border-radius:3px;padding:7px 10px;font-size:12px;margin-bottom:10px}
#chart{width:100%;height:500px;background:var(--panel);border:1px solid var(--line);border-radius:4px}
.verdict{border-left:3px solid var(--dim);padding:7px 12px;margin-bottom:10px;font-size:12.5px;background:var(--panel);border-radius:0 4px 4px 0}
.verdict.sig{border-left-color:#ffa726}
.note{color:var(--dim);font-size:12px;margin-top:8px}
@media (max-width:720px){body{padding:14px 12px 40px}.side{width:100%}.main{min-width:0}}
</style></head><body>
<div style="display:flex;align-items:baseline;gap:14px"><h1>Event Studies</h1><a href="index.html">&larr; dashboard</a></div>
<div class=sub>What an asset did around IPOs, Fed turns, curve inversions, recessions and shocks &mdash; every result tested against random days.</div>
<div class=wrap>
  <div class=side>
    <div class=card><h3>Event set</h3><select id=set></select><div class=blurb id=blurb></div></div>
    <div class=card><h3>Asset</h3><select id=asset></select></div>
    <div class=card><h3>Window</h3>
      <div class=seg id=win><button data-v=30>&plusmn;1m</button><button data-v=91 class=on>&plusmn;3m</button><button data-v=182>&plusmn;6m</button><button data-v=365>&plusmn;12m</button></div></div>
    <div class=card><h3>Average</h3><div class=seg id=stat><button data-v=median class=on>Median</button><button data-v=mean>Mean</button></div></div>
    <div class=card id=yCard><h3>Y axis</h3>
      <div class=seg id=yaxis><button data-v=pct>% from day 0</button><button data-v=price class=on>Price</button></div>
      <div class=blurb id=anchorNote></div></div>
    <div class=card><h3>View</h3><div class=seg id=view><button data-v=aligned class=on>Aligned</button><button data-v=timeline>Timeline</button></div>
      <label class=ck id=fedWrap style="margin-top:8px"><input type=checkbox id=fed><span>Fed funds rate</span></label></div>
    <div class=card><h3>Background</h3>
      <label class=ck><input type=checkbox id=cAll><span class=sw style="background:#26a69a"></span><span id=allLab>All events</span></label>
      <label class=ck><input type=checkbox id=cIqr><span class=sw style="background:rgba(38,166,154,.35)"></span><span>Middle 50% band</span></label>
      <div class=blurb>Optional context behind the two picks: the whole set averaged, and the range the
        middle half of it covered. Both are scaled to Option 1's day 0 like everything else.</div></div>
    <div class=card id=grpCard><h3>Groups <a id=grpClear>clear</a></h3>
      <div class=grp id=grp></div>
      <div class=blurb>Each group is one averaged curve over the events in it. Groups overlap &mdash; a meeting is in a quarter and a presidential year at once.</div></div>
  </div>
  <div class=main>
    <div class=picks>
      <div class=pk>
        <h4><span class=sw style="background:#2196f3"></span>Option 1 <i>&mdash; sets day 0</i></h4>
        <select id=o1></select><div class=mini id=o1mini></div></div>
      <div class=pk>
        <h4><span class=sw style="background:#ba68c8"></span>Option 2 <i>&mdash; laid over it</i></h4>
        <select id=o2></select>
        <input type=date id=o2d style="display:none">
        <div class=mini id=o2mini></div></div>
      <div class=pkfoot id=pkfoot></div>
    </div>
    <div class=verdict id=verdict></div>
    <div id=chart></div>
    <div class=note id=note></div>
  </div>
</div>
<script>
const SETS=__SETS__, ASSETS=__ASSETS__;
const $=s=>document.querySelector(s);
// Two slots, two colours. Option 1 is the anchor and gets the primary blue;
// Option 2 the purple. The teal belongs to the all-events background curve.
const C1="#2196f3", C2="#ba68c8";
const S={set:SETS[0].id, asset:"SPX", win:91, stat:"median", view:"aligned", fed:false,
         yaxis:"price", all:false, iqr:false, o1:{}, o2:{}, o2d:{}, grp:{}};
// Group curves get their own palette, clear of the blue actual line and the
// teal all-events line.
const GPAL=["#ffa726","#ab47bc","#9ccc65","#ff7043","#7e57c2","#26c6da",
            "#ec407a","#8d6e63","#d4e157","#5c6bc0","#66bb6a","#ef5350"];
const CACHE={}; let FED=null;
const DAY=864e5;
const toDay=s=>Math.round(Date.parse(s+"T00:00:00Z")/DAY);
const fromDay=n=>new Date(n*DAY).toISOString().slice(0,10);
const median=a=>{const b=[...a].sort((x,y)=>x-y),n=b.length;return n?(n%2?b[(n-1)/2]:(b[n/2-1]+b[n/2])/2):null;};
const mean=a=>a.length?a.reduce((x,y)=>x+y,0)/a.length:null;
const avg=a=>S.stat==="mean"?mean(a):median(a);
const pctf=v=>v===null||v===undefined||!isFinite(v)?"–":(v>=0?"+":"")+v.toFixed(1)+"%";
const keyOf=e=>e.date+"|"+e.label;
const gsel=()=>S.grp[S.set]||(S.grp[S.set]=new Set());
const suggestOf=()=>SETS.find(s=>s.id===S.set).suggest||[];
// Per set, so flipping between sets keeps each one's pair.
const o1=()=>S.o1[S.set]||"", o2=()=>S.o2[S.set]||"", o2d=()=>S.o2d[S.set]||"";
const groupsOf=()=>SETS.find(s=>s.id===S.set).groups||[];
const inG=(e,g)=>(e.g||[]).includes(g);

async function asset(k){
  if(CACHE[k]) return CACHE[k];
  const j=await (await fetch("events/"+k+".json")).json();
  const D=new Int32Array(j.dd.length+1); D[0]=j.d0; for(let i=0;i<j.dd.length;i++) D[i+1]=D[i]+j.dd[i];
  return CACHE[k]={name:j.name, D, C:j.c};
}
function idx(A,t){ let lo=0,hi=A.D.length-1,r=-1; while(lo<=hi){const m=(lo+hi)>>1; if(A.D[m]<=t){r=m;lo=m+1;} else hi=m-1;} return r; }
function retAt(A,t0,k){
  const a=idx(A,t0); if(a<0) return null;
  if(t0+k>A.D[A.D.length-1]) return null;            // that day has not happened yet
  if(t0-A.D[a]>7) return null;                        // event fell in a long data gap
  const b=idx(A,t0+k); if(b<0) return null;
  return (A.C[b]/A.C[a]-1)*100;
}
const events=()=>SETS.find(s=>s.id===S.set).events;
function usable(A,e){ const t=toDay(e.date), a=idx(A,t); return a>=0 && t-A.D[a]<=7 && t>=A.D[0] && t<=A.D[A.D.length-1]; }
// Day 0 for the Now curve is the asset's LAST CLOSE, not literally today: a
// weekend, a holiday or a feed a day behind must not put the anchor on a day
// with no price. The FTSE and the Treasury series routinely sit a day back.
// A bare day is usable on the same terms an event's day is: inside the
// history, and not stranded in a gap longer than a week.
function usableDay(A,t){ const a=idx(A,t); return a>=0 && t-A.D[a]<=7 && t>=A.D[0] && t<=A.D[A.D.length-1]; }
const evByKey=k=>events().find(e=>keyOf(e)===k)||null;

// A slot is an event ("e|<key>") or a bare date ("d|YYYY-MM-DD"). Option 2
// takes either; Option 1 is always an event, because it is what the set is
// being studied through.
function slot(A,v){
  if(!v) return null;
  if(v.slice(0,2)==="e|"){ const e=evByKey(v.slice(2));
    return e&&usable(A,e) ? {t:toDay(e.date), label:e.label, date:e.date, ev:e} : null; }
  if(v.slice(0,2)==="d|"){ const d=v.slice(2), t=toDay(d);
    if(!/^\d{4}-\d{2}-\d{2}$/.test(d)||!isFinite(t)||!usableDay(A,t)) return null;
    const sg=suggestOf().find(x=>x.date===d);
    return {t, label: sg?sg.label:d, date:d, ev:null}; }
  return null;
}
const slot1=A=>slot(A,o1()), slot2=A=>slot(A,o2()==="custom"?(o2d()?"d|"+o2d():""):o2());
const pxf=v=>v===null||v===undefined||!isFinite(v)?"\u2013":
  v.toLocaleString("en-GB",{maximumFractionDigits:Math.abs(v)<10?4:Math.abs(v)<1000?2:0});

// THE ANCHOR is Option 1, full stop. Its day 0 is the asset's close on that
// date, and everything else on the chart is scaled to meet it there.
function anchorPrice(A){
  const a=slot1(A); if(!a) return null;
  const i=idx(A,a.t); return i>=0 ? A.C[i] : null;
}

function pathOf(A,e){ return pathFrom(A, toDay(e.date)); }
// One builder for both: an event's path is rebased to 0% on the event, the Now
// path on the last close. retAt already returns null past the end of the data,
// so every k>0 of the Now path is empty without a special case.
function pathFrom(A,t0){
  const W=S.win, ys=[], cd=[];
  for(let k=-W;k<=W;k++){ const r=retAt(A,t0,k); ys.push(r===null?null:+r.toFixed(2)); cd.push([fromDay(t0+k), pctf(r)]); }
  return {ys,cd};
}
function combine(paths){
  const W=S.win, need=Math.max(2,Math.ceil(paths.length*0.6)), mid=[], q1=[], q3=[];
  for(let j=0;j<=2*W;j++){
    const v=paths.map(p=>p.ys[j]).filter(x=>x!==null).sort((a,b)=>a-b);
    if(v.length>=need&&v.length){ mid.push(+avg(v).toFixed(2)); q1.push(v[Math.floor((v.length-1)*.25)]); q3.push(v[Math.ceil((v.length-1)*.75)]); }
    else { mid.push(null); q1.push(null); q3.push(null); }
  }
  return {mid,q1,q3};
}

async function draw(){
  const A=await asset(S.asset), set=SETS.find(s=>s.id===S.set);
  $("#blurb").innerHTML=set.blurb+(set.derived?' <i>Dates derived from data, updated every build.</i>':"");
  $("#fedWrap").style.display=S.view==="timeline"?"":"none";
  // The timeline view is already drawn in prices, so the toggle has no meaning there.
  $("#yCard").style.display=S.view==="timeline"?"none":"";
  $("#allLab").textContent=`All events (${S.stat} ×${events().filter(e=>usable(A,e)).length})`;
  groupList(A);
  fillSlots(A);
  overlapNote(A);
  if(S.view==="aligned") aligned(A); else await timeline(A);
  verdict(A);
  save();
}

// ---------------------------------------------------------------- the slots
function optionsFor(A){
  return events().map(e=>({v:"e|"+keyOf(e), ok:usable(A,e),
    t:`${e.label} \u00b7 ${e.date}`})).filter(o=>o.ok);
}
function fillSlots(A){
  const opts=optionsFor(A);
  const mk=o=>`<option value="${o.v.replace(/"/g,"&quot;")}">${o.t}</option>`;
  // Option 1 has no "none": it is what day 0 means.
  $("#o1").innerHTML = opts.length ? opts.map(mk).join("")
    : `<option value="">no events with data for this asset</option>`;
  if(!opts.some(o=>o.v===o1())) S.o1[S.set] = opts.length ? opts[opts.length-1].v : "";
  $("#o1").value=o1();

  const sg=suggestOf().filter(x=>usableDay(A,toDay(x.date)));
  $("#o2").innerHTML =
      `<option value="">&mdash; none &mdash;</option>`
    + (opts.length?`<optgroup label="Events in this set">${opts.map(mk).join("")}</optgroup>`:"")
    + (sg.length?`<optgroup label="Suggested dates">${sg.map(x=>
        `<option value="d|${x.date}">${x.label}</option>`).join("")}</optgroup>`:"")
    + `<optgroup label="Your own"><option value="custom">Custom date\u2026</option></optgroup>`;
  if(o2()!=="custom" && o2() && !$("#o2").querySelector(`option[value="${CSS.escape(o2())}"]`)) S.o2[S.set]="";
  $("#o2").value=o2();
  const custom = o2()==="custom";
  $("#o2d").style.display = custom ? "" : "none";
  $("#o2d").value = o2d();
  $("#o2d").min = fromDay(A.D[0]); $("#o2d").max = fromDay(A.D[A.D.length-1]);

  const a=slot1(A), b=slot2(A), P0=anchorPrice(A);
  $("#o1mini").innerHTML = a ? `day 0 &middot; ${a.date} &middot; <b>${pxf(P0)}</b>` : "nothing to anchor on";
  const same = a && b && a.t===b.t;
  $("#o2mini").innerHTML = !o2() ? "nothing laid over it"
    : same ? `the same date as Option 1 &mdash; the two curves coincide`
    : b ? `${b.date} &middot; ${pxf(A.C[idx(A,b.t)])} at its own day 0, scaled to ${pxf(P0)}`
    : custom && !o2d() ? "pick a date"
    : `<span style="color:#ffb74d">no ${A.name} price on or near that date</span>`;
  $("#pkfoot").innerHTML = `Option 1 fixes day 0. Option 2 is laid over it from the same starting price, so the two
    run-ins and what followed sit on one scale. Suggested dates are reference points outside this set &mdash;
    the last FOMC move, the last inauguration &mdash; and <b>Custom date</b> takes any date in ${A.name}'s history
    (${fromDay(A.D[0])} onwards).`;
}

function aligned(A){
  const W=S.win, ks=[]; for(let k=-W;k<=W;k++) ks.push(k);
  // Every curve on this page is already a % path from its own day 0, so price
  // mode is one multiplication at render time: a curve's value becomes the
  // anchor's day-0 price moved by that same percentage. Averages, the IQR band
  // and Now all go through it unchanged.
  const A1=slot1(A), A2=slot2(A), P0=anchorPrice(A), PX=(S.yaxis==="price"&&P0!==null&&isFinite(P0));
  const toY = a => PX ? a.map(v=>v===null?null:+(P0*(1+v/100)).toFixed(6)) : a;
  const lab = v => v===null||v===undefined?"\u2013" : PX ? pxf(P0*(1+v/100)) : pctf(v);
  anchorNote(A,A1,P0,PX);
  const usableEv=events().filter(e=>usable(A,e));
  const allPaths=usableEv.map(e=>({e,...pathOf(A,e)}));
  const tr=[];
  const C=combine(allPaths);
  if(S.iqr && allPaths.length>=3){
    tr.push({x:ks,y:toY(C.q3),type:"scatter",mode:"lines",line:{width:0},hoverinfo:"skip",showlegend:false});
    tr.push({x:ks,y:toY(C.q1),type:"scatter",mode:"lines",line:{width:0},fill:"tonexty",fillcolor:"rgba(38,166,154,.16)",hoverinfo:"skip",showlegend:false});
  }
  if(S.all && allPaths.length>=2)
    tr.push({x:ks,y:toY(C.mid),type:"scatter",mode:"lines",name:`All events (${S.stat} ×${allPaths.length})`,
      line:{width:2.2,color:"#26a69a"},text:C.mid.map(lab),hovertemplate:`All events (${S.stat} ×${allPaths.length}): %{text}<extra></extra>`});
  // Group averages, drawn before the individual curves so a single event
  // stays readable on top of them.
  groupsOf().forEach((g,gi)=>{
    if(!gsel().has(g.id)) return;
    const gp=allPaths.filter(p=>inG(p.e,g.id));
    if(gp.length<2) return;
    const c=combine(gp);
    tr.push({x:ks,y:toY(c.mid),type:"scatter",mode:"lines",name:`${g.label} (×${gp.length})`,
      line:{width:2,color:GPAL[gi%GPAL.length]},text:c.mid.map(lab),
      hovertemplate:`${g.label} (${S.stat} ×${gp.length}): %{text}<extra></extra>`});
  });
  // The two picks, Option 2 first so Option 1 - the anchor - sits on top.
  const slotTrace=(sl,col,tag)=>{
    if(!sl) return;
    const p=pathFrom(A,sl.t);
    tr.push({x:ks,y:toY(p.ys),customdata:p.cd.map((c,j)=>[c[0],lab(p.ys[j])]),type:"scatter",mode:"lines",
      name:`${tag} \u00b7 ${sl.label}`,connectgaps:false,line:{width:2.6,color:col},
      hovertemplate:`<b>${tag}</b> ${sl.label} · %{customdata[0]}: %{customdata[1]}<extra></extra>`});
  };
  slotTrace(A2,C2,"Option 2");
  slotTrace(A1,C1,"Option 1");
  Plotly.react("chart",tr,{paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#9aa0ac",size:11},
    margin:{l:56,r:16,t:12,b:126},hovermode:"x unified",
    hoverlabel:{bgcolor:"#1f2430",bordercolor:"#2a2e39",font:{color:"#d1d4dc",size:11.5}},
    // The legend sits BELOW the axis title; with group curves on there can be
    // two rows of it, which used to print straight over the title.
    legend:{orientation:"h",y:-0.24,yanchor:"top",font:{size:11.5}},
    // tickformat on the axis also formats the hover header: "day +34".
    xaxis:{gridcolor:"#20242f",zeroline:false,range:[-W,W],tickformat:"+d",
      title:{text:"days from day 0 \u2014 Option 1's date",font:{size:11},standoff:12},hoverformat:"+d"},
    yaxis:PX ? {gridcolor:"#20242f",zeroline:false,tickformat:",.6~g",
        title:{text:A.name+" \u00b7 price at day 0",font:{size:11}}}
      : {gridcolor:"#20242f",zerolinecolor:"#3d4452",ticksuffix:"%",title:{text:"% from day 0",font:{size:11}}},
    shapes:[{type:"line",x0:0,x1:0,yref:"paper",y0:0,y1:1,line:{color:"#ffa726",width:1.5,dash:"dot"}}],
    annotations:[{x:0,y:1,yref:"paper",showarrow:false,font:{color:"#ffa726",size:11},yanchor:"bottom",
      text: PX ? "day 0 \u00b7 "+pxf(P0)+(A1?" \u00b7 "+A1.date:"") : "day 0"}]},
    {displaylogo:false,responsive:true});
  $("#note").innerHTML = PX
    ? `Every curve is scaled to <b>${pxf(P0)}</b> at day 0 &mdash; ${A.name}'s close on <b>${A1?A1.date:"\u2013"}</b>, Option 1.
       The axis reads in ${A.name} prices from that date, so a curve at ${pxf(P0*1.1)} is 10% above day 0 whichever date it came from.
       Scaling does not change any curve's shape; it relabels it into Option 1's units.`
    : `Each curve is rebased to 0% on its own day 0, so the shapes are directly comparable. Switch the Y axis to
       <b>Price</b> to read them in ${A.name} prices anchored on Option 1 instead.`;
}

function anchorNote(A,A1,P0,PX){
  const el=$("#anchorNote");
  if(S.yaxis!=="price"){ el.innerHTML="Percentages make the shapes comparable. Switch to <b>Price</b> to read them in "
      +A.name+"'s own units, anchored on Option 1."; return; }
  el.innerHTML = A1
    ? `Day 0 is <b>${A1.label}</b> &middot; ${A1.date} &middot; <b>${pxf(P0)}</b>, set by Option 1 above the chart.`
    : `Option 1 has nothing to anchor on for ${A.name}.`;
}

async function timeline(A){
  const xs=[], ys=[]; for(let i=0;i<A.D.length;i++){ xs.push(fromDay(A.D[i])); ys.push(A.C[i]); }
  const tr=[{x:xs,y:ys,type:"scatter",mode:"lines",name:A.name,line:{color:"#d1d4dc",width:1.2},
             hovertemplate:"%{x|%d %b %Y}: %{y:,.4~g}<extra></extra>"}];
  const shapes=[], ann=[];
  // With a set the size of the FOMC calendar, labelling every line buries the
  // price under a wall of text. Past this many events only the picked ones are
  // named, and the rest thin down to faint tick marks.
  const DENSE=events().length>40;
  const A1=slot1(A), A2=slot2(A);
  const k1=A1&&A1.ev?keyOf(A1.ev):null, k2=A2&&A2.ev?keyOf(A2.ev):null;
  let lab=0;
  events().forEach((e,j)=>{
    const k=keyOf(e), on=k===k1||k===k2;
    const col=k===k1?C1:k===k2?C2:"rgba(255,167,38,.45)";
    shapes.push({type:"line",x0:e.date,x1:e.date,yref:"paper",y0:0,y1:DENSE&&!on?0.055:1,
      line:{color:DENSE&&!on?"rgba(255,167,38,.5)":col,width:on?1.6:1,dash:on?"solid":"dot"}});
    if(DENSE && !on) return;
    ann.push({x:e.date,y:1-(lab++%4)*0.045,yref:"paper",text:e.label.length>22?e.label.slice(0,21)+"…":e.label,
              showarrow:false,font:{size:9.5,color:on?col:"#b08a4a"},xanchor:"left",bgcolor:"rgba(19,23,34,.7)"});
  });
  const lay={paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#9aa0ac",size:11},
    margin:{l:62,r:S.fed?50:16,t:12,b:40},showlegend:false,hovermode:"x unified",
    hoverlabel:{bgcolor:"#1f2430",bordercolor:"#2a2e39",font:{color:"#d1d4dc"}},
    xaxis:{type:"date",gridcolor:"#20242f",rangeslider:{visible:true,bgcolor:"#151922",thickness:.06}},
    yaxis:{type:"log",gridcolor:"#20242f",title:{text:A.name,font:{size:11}}},shapes,annotations:ann};
  if(S.fed){
    if(!FED) FED=await (await fetch("events/fed.json")).json();
    const fx=[], fy=[]; for(const [d,r] of FED.steps){ if(fx.length){ fx.push(d); fy.push(fy[fy.length-1]); } fx.push(d); fy.push(r); }
    fx.push(FED.last); fy.push(fy[fy.length-1]);
    tr.push({x:fx,y:fy,yaxis:"y2",type:"scatter",mode:"lines",name:"Fed funds",line:{color:"#ffd54f",width:1.4},
             hovertemplate:"Fed funds %{y:.2f}%<extra></extra>"});
    lay.yaxis2={overlaying:"y",side:"right",showgrid:false,ticksuffix:"%",title:{text:"Fed funds",font:{size:11}}};
    for(const c of FED.cycles) shapes.push({type:"line",x0:c.date,x1:c.date,yref:"paper",y0:0,y1:1,
      line:{color:c.kind==="hike"?"rgba(239,83,80,.8)":"rgba(38,198,218,.8)",width:1.6}});
  }
  // A suggested or custom date is not in the set, so nothing above drew it.
  if(A2 && !A2.ev){
    shapes.push({type:"line",x0:A2.date,x1:A2.date,yref:"paper",y0:0,y1:1,line:{color:C2,width:1.6}});
    ann.push({x:A2.date,y:1-(lab++%4)*0.045,yref:"paper",text:A2.label.length>22?A2.label.slice(0,21)+"…":A2.label,
              showarrow:false,font:{size:9.5,color:C2},xanchor:"left",bgcolor:"rgba(19,23,34,.7)"});
  }
  const evd=events().map(e=>e.date);
  const lo=evd.length?fromDay(Math.max(A.D[0],toDay(evd[0])-730)):xs[0];
  lay.xaxis.range=[lo, xs[xs.length-1]];
  await Plotly.react("chart",tr,lay,{displaylogo:false,responsive:true});
  fitTimeline(A,[lo,xs[xs.length-1]]);
  const g=document.getElementById("chart");
  g.removeAllListeners && g.removeAllListeners("plotly_relayout");
  g.on("plotly_relayout",ev=>{
    if(ev._fit) return;
    const r = ev["xaxis.range[0]"] ? [ev["xaxis.range[0]"],ev["xaxis.range[1]"]]
            : ev["xaxis.range"] ? ev["xaxis.range"] : ev["xaxis.autorange"] ? [xs[0],xs[xs.length-1]] : null;
    if(r) fitTimeline(A,r);
  });
  $("#note").innerHTML=(DENSE?`${events().length} events: only the ones you pick are named, the rest are ticks along the bottom. `:"")
    +"Option 1 is marked in blue, Option 2 in purple. Drag to zoom; the axes refit.";
}
function fitTimeline(A,r){
  const a=toDay(String(r[0]).slice(0,10)), b=toDay(String(r[1]).slice(0,10));
  let lo=Infinity,hi=-Infinity;
  for(let i=0;i<A.D.length;i++){ if(A.D[i]<a||A.D[i]>b) continue; const v=A.C[i]; if(v<lo)lo=v; if(v>hi)hi=v; }
  if(!isFinite(lo)) return;
  const L0=Math.log10(lo*0.92), L1=Math.log10(hi*1.08);
  const wide=(L1-L0)>1.3, raw=(hi-lo)/5, p10=Math.pow(10,Math.floor(Math.log10(raw))), n=raw/p10;
  const step=(n<=1?1:n<=2?2:n<=5?5:10)*p10;
  const up={"yaxis.range":[L0,L1],"yaxis.dtick":wide?1:"L"+step,"yaxis.tickformat":wide?"~s":",.4~g",_fit:true};
  if(S.fed && FED){ let m=0; for(const [d,v] of FED.steps){ const t=toDay(d); if(t>=a-400&&t<=b&&v>m) m=v; } up["yaxis2.range"]=[0,Math.ceil(m+0.5)]; }
  Plotly.relayout("chart",up);
}

function groupList(A){
  const gs=groupsOf();
  $("#grpCard").style.display = gs.length ? "" : "none";
  if(!gs.length) return;
  const ev=events().filter(e=>usable(A,e));
  $("#grp").innerHTML=gs.map((g,gi)=>{
    const n=ev.filter(e=>inG(e,g.id)).length, on=gsel().has(g.id);
    return `<label class="${n<2?"none":""}"><input type=checkbox ${on?"checked":""} ${n<2?"disabled":""} data-g="${g.id}">
      <span class=sw style="background:${GPAL[gi%GPAL.length]}"></span><span>${g.label}</span><span class=n>${n}</span></label>`;
  }).join("");
  $("#grp").querySelectorAll("input").forEach(i=>i.onchange=e=>{
    const g=e.target.dataset.g; e.target.checked?gsel().add(g):gsel().delete(g); draw(); });
}

// Event studies assume the windows are separate pieces of evidence. FOMC
// meetings are about six weeks apart, so at +-3 months each window swallows
// its neighbours and the events are nothing like independent. Say so rather
// than let the p-value imply more evidence than there is.
function overlapNote(A){
  const ev=events().filter(e=>usable(A,e)).map(e=>toDay(e.date)).sort((a,b)=>a-b);
  const el=$("#warn")||(()=>{const d=document.createElement("div");d.id="warn";d.className="warn";
    $("#verdict").parentNode.insertBefore(d,$("#verdict"));return d;})();
  if(ev.length<4){ el.style.display="none"; return; }
  const gaps=[]; for(let i=1;i<ev.length;i++) gaps.push(ev[i]-ev[i-1]);
  const g=median(gaps);
  if(g>=2*S.win){ el.style.display="none"; return; }
  el.style.display="";
  el.innerHTML=`<b>Windows overlap.</b> These events are about ${Math.round(g)} days apart but each
    window spans ${2*S.win} days, so roughly ${(2*S.win/g).toFixed(1)} of them cover any given day.
    The curves are not independent observations: treat the p-value as optimistic, and read the
    shape rather than the significance.`;
}

// The table is gone, but the question it answered is not: does this set of
// events differ from ordinary days at all? One banner, same arithmetic.
function verdict(A){
  const H=[["Before",-S.win],["+1m",30],["+3m",91],["+6m",182],["+12m",365]];
  const evs=events().filter(e=>usable(A,e)), vd=$("#verdict");
  if(evs.length<3){ vd.className="verdict";
    vd.innerHTML=`Only ${evs.length} usable event${evs.length===1?"":"s"} for ${A.name} &mdash; too few to say anything as a set.`;
    return; }
  const first=toDay(evs[0].date)-S.win, last=A.D[A.D.length-1], hits=[];
  for(const [n,k] of H){
    const v=[];
    for(const e of evs){ const t0=toDay(e.date), r=k<0?retAt(A,t0+k,-k):retAt(A,t0,k); if(r!==null) v.push(r); }
    if(v.length<3) continue;
    const pool=baseline(A,Math.abs(k),[first,last]), p=pval(mean(v),pool,v.length);
    if(p!==null&&p<0.05)
      hits.push(`${n}: ${pctf(mean(v))} on average vs ${pctf(mean(pool))} for any day (p=${p<0.001?"<0.001":p.toFixed(3)}, n=${v.length})`);
  }
  if(hits.length){ vd.className="verdict sig";
    vd.innerHTML="<b>Differs from random days</b> at p&lt;0.05 &mdash; "+hits.join("; ")
      +". Several horizons are tested, so one in twenty clears 0.05 by luck."; }
  else { vd.className="verdict";
    vd.innerHTML=`<b>Not distinguishable from random days</b> at any horizon for ${A.name} (all ${evs.length} events).
      Individual curves can still be striking; as a set this is a story rather than a pattern.`; }
}

function baseline(A,k,span){
  const vals=[], i0=Math.max(0,idx(A,span[0])), i1=idx(A,span[1]);
  for(let i=i0;i<=i1;i++){ const r=retAt(A,A.D[i],k); if(r!==null) vals.push(r); }
  return vals;
}
function pval(obsMean,pool,n){
  if(pool.length<n*3||n<3) return null;
  let c=0; const mu=mean(pool), dObs=Math.abs(obsMean-mu);
  for(let d=0;d<2000;d++){ let s=0; for(let j=0;j<n;j++) s+=pool[(Math.random()*pool.length)|0]; if(Math.abs(s/n-mu)>=dObs) c++; }
  return c/2000;
}

function seg(id,key,num){ document.querySelectorAll("#"+id+" button").forEach(b=>b.onclick=()=>{
  document.querySelectorAll("#"+id+" button").forEach(x=>x.classList.remove("on")); b.classList.add("on");
  S[key]=num?+b.dataset.v:b.dataset.v; draw(); }); }
// Everything you pick is remembered, per event set, across visits and across
// assets - the same as the composites page keeps your years.
function save(){ try{ localStorage.setItem("ev2.state",JSON.stringify({set:S.set,asset:S.asset,win:S.win,stat:S.stat,view:S.view,
  fed:S.fed,yaxis:S.yaxis,all:S.all,iqr:S.iqr,o1:S.o1,o2:S.o2,o2d:S.o2d,
  grp:Object.fromEntries(Object.entries(S.grp).map(([k,v])=>[k,[...v]]))})); }catch(_){} }
function restore(){ try{ const r=JSON.parse(localStorage.getItem("ev2.state")||"null"); if(!r) return;
  if(SETS.some(s=>s.id===r.set)) S.set=r.set; if(ASSETS.some(a=>a.key===r.asset)) S.asset=r.asset;
  for(const k of ["win","stat","view","fed","yaxis","all","iqr"]) if(r[k]!==undefined) S[k]=r[k];
  for(const k of ["o1","o2","o2d"]) if(r[k]&&typeof r[k]==="object") S[k]={...r[k]};
  if(r.grp) for(const [k,v] of Object.entries(r.grp)) S.grp[k]=new Set(v);
  for(const id of ["win","stat","view","yaxis"]) document.querySelectorAll("#"+id+" button").forEach(b=>b.classList.toggle("on",String(S[id])===b.dataset.v));
}catch(_){} }

$("#set").innerHTML=SETS.map(s=>`<option value="${s.id}">${s.title} (${s.events.length})</option>`).join("");
$("#asset").innerHTML=ASSETS.map(a=>`<option value="${a.key}">${a.name} · from ${a.first.slice(0,4)}</option>`).join("");
restore();
$("#set").value=S.set; $("#asset").value=S.asset;
for(const [id,key] of [["fed","fed"],["cAll","all"],["cIqr","iqr"]]){
  $("#"+id).checked=S[key]; $("#"+id).onchange=e=>{ S[key]=e.target.checked; draw(); }; }
$("#set").onchange=e=>{ S.set=e.target.value; draw(); };
$("#asset").onchange=e=>{ S.asset=e.target.value; draw(); };
// The two slots are independent: changing one never clears the other. Both
// landing on the same event just draws it twice, which is harmless and is the
// user's business - silently throwing away the other pick is not.
$("#o1").onchange=e=>{ S.o1[S.set]=e.target.value; draw(); };
$("#o2").onchange=e=>{ S.o2[S.set]=e.target.value; draw(); };
$("#o2d").onchange=e=>{ S.o2d[S.set]=e.target.value; draw(); };
$("#grpClear").onclick=()=>{ gsel().clear(); draw(); };
seg("win","win",true); seg("stat","stat"); seg("view","view"); seg("yaxis","yaxis");
draw();
</script></body></html>
"""


def main():
    os.makedirs(os.path.join(OUT, "events"), exist_ok=True)
    sets = resolve_sets()
    # One dead feed must not cost the whole page - the same treatment
    # build_cycles.main() got on 2026-12-14. write_asset() already handles an
    # EMPTY frame, but an HTTP error (CoinMetrics' raise_for_status, or
    # Yahoo/FRED refusing a CI runner's IP) raised straight out of this
    # comprehension and killed the build, taking build_home and the commit
    # step with it - which is why build-boards stayed red after the cycles fix.
    assets, bad = [], []
    for k in longhist.SYMBOLS:
        try:
            a = write_asset(k)
        except Exception as e:
            bad.append(k)
            print("  %-7s FEED ERROR - skipped: %s" % (k, str(e)[:90]))
            continue
        if a:
            assets.append(a)
    # The page renders without the Fed overlay, so this is never fatal either.
    # On failure the previous docs/events/fed.json is left in place.
    try:
        steps, last = fed.steps()
        with open(os.path.join(OUT, "events", "fed.json"), "w", encoding="utf-8") as f:
            json.dump({"steps": steps, "cycles": fed.cycles(), "last": last},
                      f, separators=(",", ":"))
    except Exception as e:
        print("  FED     skipped: %s" % str(e)[:80])
    # Degrade on partial failure, but still go red if EVERY feed is down -
    # publishing an assetless page would hide a real outage. Leave the existing
    # events.html alone in that case rather than blanking it.
    if not assets:
        print("no assets built - leaving the existing page in place")
        sys.exit(1)
    html = PAGE.replace("__SETS__", json.dumps(sets)).replace("__ASSETS__", json.dumps(assets))
    with open(os.path.join(OUT, "events.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote docs/events.html  (%d sets, %d assets)" % (len(sets), len(assets)))
    if bad:
        print("skipped %d of %d: %s" % (len(bad), len(longhist.SYMBOLS), ", ".join(bad)))


if __name__ == "__main__":
    main()
