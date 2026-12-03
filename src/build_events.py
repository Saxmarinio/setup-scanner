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
    for r in df.itertuples():
        d = r.date.date()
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


def derived(kind):
    if kind == "fomc":
        return fomc_events()
    if kind in ("fed_hike", "fed_cut"):
        k = "hike" if kind == "fed_hike" else "cut"
        return [{"date": c["date"], "label": "%s %s (%dbp over %d moves)"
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
    return out


# ------------------------------------------------------------------ asset files
def write_asset(key):
    df = longhist.load(key)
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
.nowrow{display:flex;align-items:center;gap:7px;padding:3px 0;font-size:13px;color:var(--txt)}
.nowrow b{font-weight:600}
tr.now td{background:#171e2e}
tr.now td:first-child{font-weight:600}
.sw{width:11px;height:11px;border-radius:2px;flex:none}
.blurb{color:var(--dim);font-size:11.5px;margin-top:8px;line-height:1.45}
.evs{display:flex;flex-direction:column;gap:3px;max-height:360px;overflow-y:auto;margin-top:2px}
.evs button{display:flex;align-items:center;gap:6px;text-align:left;background:var(--bg);border:1px solid var(--line);color:var(--dim);border-radius:3px;padding:3px 7px;font:inherit;font-size:11.5px;cursor:pointer}
.evs button .d{margin-left:auto;font-size:10.5px;opacity:.75;font-variant-numeric:tabular-nums}
.evs button .dot{width:9px;height:9px;border-radius:2px;flex:none;border:1px solid #3d4452}
.evs button.on{color:var(--txt);background:#20263a}
.evs button.nodata{opacity:.35;cursor:default;border-style:dashed}
.evs button.anchor{box-shadow:inset 2.5px 0 0 var(--actual)}
.evs button .a0{margin-left:6px;font-size:9.5px;color:var(--actual);font-weight:600;letter-spacing:.03em}
.grp label{display:flex;align-items:center;gap:7px;padding:2px 0;cursor:pointer;font-size:12.5px}
.grp label.none{opacity:.35;cursor:default}
.grp label .n{margin-left:auto;color:var(--dim);font-size:11px;font-variant-numeric:tabular-nums}
.grp hr{border:0;border-top:1px solid var(--line);margin:7px 0}
.warn{background:#3a2a1b;color:#ffb74d;border-radius:3px;padding:7px 10px;font-size:12px;margin-bottom:10px}
#chart{width:100%;height:500px;background:var(--panel);border:1px solid var(--line);border-radius:4px}
.verdict{border-left:3px solid var(--dim);padding:7px 12px;margin-bottom:10px;font-size:12.5px;background:var(--panel);border-radius:0 4px 4px 0}
.verdict.sig{border-left-color:#ffa726}
.note{color:var(--dim);font-size:12px;margin-top:8px}
.tblwrap{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:8px 10px;margin-top:12px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--dim);font-weight:500;font-size:11.5px}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
td.up{color:var(--up)} td.dn{color:var(--dn)}
tr.sum td{border-top:1px solid #3d4452;font-weight:600}
tr.base td{color:var(--dim)}
tr.pick td:first-child{font-weight:600}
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
      <div class=seg id=yaxis><button data-v=pct class=on>% from day 0</button><button data-v=price>Price</button></div>
      <div class=blurb id=anchorNote></div></div>
    <div class=card><h3>View</h3><div class=seg id=view><button data-v=aligned class=on>Aligned</button><button data-v=timeline>Timeline</button></div>
      <label class=ck id=fedWrap style="margin-top:8px"><input type=checkbox id=fed><span>Fed funds rate</span></label></div>
    <div class=card><h3>Curves</h3>
      <div class=nowrow><span class=sw style="background:var(--actual)"></span><span id=nowLab><b>Now</b></span></div>
      <label class=ck><input type=checkbox id=cAll><span class=sw style="background:#26a69a"></span><span id=allLab>All events</span></label>
      <label class=ck id=selWrap><input type=checkbox id=cSel><span class=sw style="background:#f06292"></span><span id=selLab>Average of selected</span></label>
      <label class=ck><input type=checkbox id=cIqr><span class=sw style="background:rgba(38,166,154,.35)"></span><span>Middle 50% band</span></label>
      <div class=blurb><b style="color:var(--txt)">Now</b> is always drawn and cannot be switched off &mdash; it is
        what the event curves are being compared against. Its day 0 is this asset's last close, so it has
        no right-hand half: that part has not happened. Read the run-in against the events' run-ins, then
        read across to what followed them.</div></div>
    <div class=card id=grpCard><h3>Groups <a id=grpClear>clear</a></h3>
      <div class=grp id=grp></div>
      <div class=blurb>Each group is one averaged curve over the events in it. Groups overlap &mdash; a meeting is in a quarter and a presidential year at once.</div></div>
    <div class=card><h3>Events <a id=clear>clear</a></h3>
      <div class=evs id=evs></div>
      <div class=blurb>Click an event to bring this asset's path from the time of that event onto the
        same axis as <b style="color:var(--txt)">Now</b>. Dashed = no price data for this asset then.</div></div>
  </div>
  <div class=main>
    <div class=verdict id=verdict></div>
    <div id=chart></div>
    <div class=note id=note></div>
    <div class=tblwrap><table id=tbl></table>
      <div class=note>Close-to-close from day 0 &mdash; the last close on or before the event, or the latest
        close for the <b>Now</b> row, whose forward columns are blank because they have not happened. <b>All days</b> = the same horizon from every day of this asset's history over the span the events cover; <b>p</b> = how often the same number of random days does as well, 2,000 draws. "Before" is the move INTO the event.</div></div>
  </div>
</div>
<script>
const SETS=__SETS__, ASSETS=__ASSETS__;
const $=s=>document.querySelector(s);
// Distinct colours for individually drawn events, fixed per event position so
// a curve keeps its colour as others are switched on and off.
// No teals or blues: those belong to the all-events and actual lines.
const PAL=["#ffb74d","#ba68c8","#aed581","#ff8a65","#fff176","#e57373","#9575cd","#dce775","#f48fb1",
           "#a1887f","#ffcc80","#ce93d8","#c5e1a5","#ef9a9a","#ffe082","#b39ddb","#bcaaa4","#e6ee9c","#ff80ab","#d7ccc8"];
const S={set:SETS[0].id, asset:"SPX", win:91, stat:"median", view:"aligned", fed:false,
         yaxis:"pct", all:true, selAvg:false, iqr:false, sel:{}, grp:{}};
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
const sel=()=>S.sel[S.set]||(S.sel[S.set]=new Set());
const gsel=()=>S.grp[S.set]||(S.grp[S.set]=new Set());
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
const nowDay = A => A.D[A.D.length-1];
const colourOf=e=>PAL[events().indexOf(e)%PAL.length];
const pxf=v=>v===null||v===undefined||!isFinite(v)?"\u2013":
  v.toLocaleString("en-GB",{maximumFractionDigits:Math.abs(v)<10?4:Math.abs(v)<1000?2:0});

// THE ANCHOR. The first event you pick sets the price at day 0; every other
// curve is scaled to meet it there. A Set keeps insertion order and restore()
// rebuilds it from an array in the same order, so "first picked" survives a
// reload. With nothing picked there is still an axis to draw, so it falls back
// to the last close - and the note under the toggle says which it is using.
function anchorEvent(A){
  for(const k of sel()){ const e=events().find(x=>keyOf(x)===k); if(e&&usable(A,e)) return e; }
  return null;
}
function anchorPrice(A){
  const e=anchorEvent(A), i=idx(A, e?toDay(e.date):nowDay(A));
  return i>=0 ? A.C[i] : null;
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
  $("#nowLab").innerHTML=`<b>Now</b> &middot; ${A.name} to ${fromDay(nowDay(A))}`;
  const nUse=events().filter(e=>usable(A,e)).length, nSel=[...sel()].filter(k=>events().some(e=>keyOf(e)===k&&usable(A,e))).length;
  $("#allLab").textContent=`All events (${S.stat} ×${nUse})`;
  $("#selLab").textContent=`Average of selected (×${nSel})`;
  $("#selWrap").classList.toggle("off", nSel<2); $("#cSel").disabled=nSel<2;
  groupList(A);
  eventList(A);
  overlapNote(A);
  if(S.view==="aligned") aligned(A); else await timeline(A);
  table(A);
  save();
}

function aligned(A){
  const W=S.win, ks=[]; for(let k=-W;k<=W;k++) ks.push(k);
  // Every curve on this page is already a % path from its own day 0, so price
  // mode is one multiplication at render time: a curve's value becomes the
  // anchor's day-0 price moved by that same percentage. Averages, the IQR band
  // and Now all go through it unchanged.
  const AE=anchorEvent(A), P0=anchorPrice(A), PX=(S.yaxis==="price"&&P0!==null&&isFinite(P0));
  const toY = a => PX ? a.map(v=>v===null?null:+(P0*(1+v/100)).toFixed(6)) : a;
  const lab = v => v===null||v===undefined?"\u2013" : PX ? pxf(P0*(1+v/100)) : pctf(v);
  anchorNote(A,AE,P0,PX);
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
  const picked=allPaths.filter(p=>sel().has(keyOf(p.e)));
  if(S.selAvg){
    const sp=allPaths.filter(p=>sel().has(keyOf(p.e)));
    if(sp.length>=2){ const c=combine(sp);
      tr.push({x:ks,y:toY(c.mid),type:"scatter",mode:"lines",name:`Selected (${S.stat} ×${sp.length})`,
        line:{width:2.2,color:"#f06292",dash:"dash"},text:c.mid.map(lab),hovertemplate:`Selected (${S.stat} ×${sp.length}): %{text}<extra></extra>`}); }
  }
  for(const p of picked){
    const isA = AE && keyOf(p.e)===keyOf(AE);
    tr.push({x:ks,y:toY(p.ys),customdata:p.cd.map((c,j)=>[c[0],lab(p.ys[j])]),type:"scatter",mode:"lines",
      name:p.e.label+(PX&&isA?" \u00b7 day 0":""),connectgaps:false,
      line:{width:PX&&isA?2.4:1.5,color:colourOf(p.e)},
      hovertemplate:`${p.e.label} · %{customdata[0]}: %{customdata[1]}<extra></extra>`});
  }
  // Always last, so it is drawn on top of everything it is being compared with.
  const t0=nowDay(A), NP=pathFrom(A,t0);
  tr.push({x:ks,y:toY(NP.ys),customdata:NP.cd.map((c,j)=>[c[0],lab(NP.ys[j])]),type:"scatter",mode:"lines",
    name:"Now (to "+fromDay(t0)+")",connectgaps:false,
    line:{width:2.8,color:"#2196f3"},hovertemplate:`<b>Now</b> · %{customdata[0]}: %{customdata[1]}<extra></extra>`});
  Plotly.react("chart",tr,{paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#9aa0ac",size:11},
    margin:{l:56,r:16,t:12,b:126},hovermode:"x unified",
    hoverlabel:{bgcolor:"#1f2430",bordercolor:"#2a2e39",font:{color:"#d1d4dc",size:11.5}},
    // The legend sits BELOW the axis title; with group curves on there can be
    // two rows of it, which used to print straight over the title.
    legend:{orientation:"h",y:-0.24,yanchor:"top",font:{size:11.5}},
    // tickformat on the axis also formats the hover header: "day +34".
    xaxis:{gridcolor:"#20242f",zeroline:false,range:[-W,W],tickformat:"+d",
      title:{text:"days from day 0 \u2014 the event, or the last close for Now",font:{size:11},standoff:12},hoverformat:"+d"},
    yaxis:PX ? {gridcolor:"#20242f",zeroline:false,tickformat:",.6~g",
        title:{text:A.name+" \u00b7 price at day 0",font:{size:11}}}
      : {gridcolor:"#20242f",zerolinecolor:"#3d4452",ticksuffix:"%",title:{text:"% from day 0",font:{size:11}}},
    shapes:[{type:"line",x0:0,x1:0,yref:"paper",y0:0,y1:1,line:{color:"#ffa726",width:1.5,dash:"dot"}}],
    annotations:[{x:0,y:1,yref:"paper",showarrow:false,font:{color:"#ffa726",size:11},yanchor:"bottom",
      text: PX ? "day 0 \u00b7 "+pxf(P0)+(AE?" \u00b7 "+AE.date:"") : "day 0 \u2014 event / now"}]},
    {displaylogo:false,responsive:true});
  $("#note").innerHTML = PX
    ? `Every curve is scaled to <b>${pxf(P0)}</b> at day 0${AE?` &mdash; ${A.name}'s close on <b>${AE.date}</b>, the first event picked`:` &mdash; ${A.name}'s last close, because no event is picked yet`}.
       The axis reads in ${A.name} prices from that date, so a curve at ${pxf(P0*1.1)} is 10% above day 0 whichever event it came from.
       Pick another event and it is laid over the first from the same starting price.`
    : `<b style="color:var(--actual)">Now</b> is ${A.name} up to ${fromDay(t0)}, rebased to 0% at its last close, so it only
       occupies the left half. Click events on the left to lay the same asset's path from the time of each one over it, and read
       across day 0 to what followed. Switch the Y axis to <b>Price</b> to anchor on an event instead and read the curves in ${A.name} prices.`;
}

function anchorNote(A,AE,P0,PX){
  const el=$("#anchorNote");
  if(S.yaxis!=="price"){ el.innerHTML="Percentages make the shapes comparable. Switch to <b>Price</b> to read them in "
      +A.name+"'s own units, anchored on the first event you pick."; return; }
  el.innerHTML = AE
    ? `Day 0 is <b>${AE.label}</b> &middot; ${AE.date} &middot; <b>${pxf(P0)}</b>. Every other curve is scaled to meet
       that price at day 0. Pick a different event first (clear, then click it) to move the anchor.`
    : `Nothing picked, so day 0 falls back to the last close, <b>${pxf(P0)}</b>. Click an event to anchor on it.`;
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
  let lab=0;
  events().forEach((e,j)=>{
    const on=sel().has(keyOf(e));
    const col=on?colourOf(e):"rgba(255,167,38,.45)";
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
    +"Selected events are drawn solid in their own colours. The right-hand edge is now. Drag to zoom; the axes refit.";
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

function eventList(A){
  // In price mode the first event picked is the anchor, so it is worth saying
  // which one that is: picking order is invisible otherwise.
  const AE = S.yaxis==="price" && S.view==="aligned" ? anchorEvent(A) : null;
  $("#evs").innerHTML=events().map(e=>{
    const k=keyOf(e), ok=usable(A,e), on=sel().has(k), isA=AE&&k===keyOf(AE);
    return `<button class="${on?"on":""} ${isA?"anchor":""} ${ok?"":"nodata"}" data-k="${k.replace(/"/g,"&quot;")}"
      title="${e.date}${e.verified?" · date "+e.verified:""}${ok?"":" · no price data for this asset then"}${isA?" · picked first, so it sets the price at day 0":""}">
      <span class=dot style="background:${on?colourOf(e):"transparent"}"></span>${e.label}${isA?'<span class=a0>DAY 0</span>':""}<span class=d>${e.date.slice(0,7)}</span></button>`;
  }).join("");
  $("#evs").querySelectorAll("button:not(.nodata)").forEach(b=>b.onclick=()=>{
    const s=sel(), k=b.dataset.k; s.has(k)?s.delete(k):s.add(k); draw();
  });
}

function table(A){
  const H=[["Before",-S.win],["+1m",30],["+3m",91],["+6m",182],["+12m",365]];
  const evs=events().filter(e=>usable(A,e));
  const at=(t0,k)=> k<0 ? retAt(A,t0+k,-k) : retAt(A,t0,k);
  const r0=(e,k)=>at(toDay(e.date),k);
  let h=`<tr><th>Event</th><th>Date</th>${H.map(([n])=>`<th>${n==="Before"?"Before (−"+(S.win>=365?"12":Math.round(S.win/30.4))+"m)":n}</th>`).join("")}</tr>`;
  // Where we actually are, in the same columns. Only "Before" can be filled:
  // the forward horizons from today have not happened, and printing a trailing
  // number in a forward column would be a lie dressed as a comparison.
  const t0=nowDay(A);
  h+=`<tr class=now><td><span class=sw style="display:inline-block;background:#2196f3;margin-right:6px"></span>Now</td>
      <td>${fromDay(t0)}</td>`+H.map(([n,kk])=>{ const r=kk<0?at(t0,kk):null;
        return `<td class="${r===null?"":r>=0?"up":"dn"}"${kk>0?' title="not happened yet"':""}>${pctf(r)}</td>`; }).join("")+`</tr>`;
  const col={}, scol={}, gcol={}; H.forEach(([n])=>{col[n]=[]; scol[n]=[];});
  for(const g of groupsOf()) if(gsel().has(g.id)){ gcol[g.id]={}; H.forEach(([n])=>gcol[g.id][n]=[]); }
  // Every event feeds the summary rows, but a 280-row table is unreadable, so
  // only the picked ones and the most recent few are printed.
  const CAP=30, shown=new Set(evs.slice(-CAP).map(keyOf));
  for(const k of sel()) shown.add(k);
  let hidden=0;
  for(const e of evs){
    const k=keyOf(e), picked=sel().has(k);
    const sw=picked?colourOf(e):null;
    const vis=shown.has(k);
    if(!vis) hidden++;
    let row=`<tr class="${sw?"pick":""}"><td>${sw?`<span class=sw style="display:inline-block;background:${sw};margin-right:6px"></span>`:""}${e.label}</td><td>${e.date}</td>`;
    for(const [n,kk] of H){ const r=r0(e,kk);
      if(r!==null){ col[n].push(r); if(picked) scol[n].push(r);
        for(const gid in gcol) if(inG(e,gid)) gcol[gid][n].push(r); }
      row+=`<td class="${r===null?"":r>=0?"up":"dn"}">${pctf(r)}</td>`; }
    if(vis) h+=row+"</tr>";
  }
  if(hidden) h+=`<tr class=base><td colspan=${2+H.length} style="text-align:left">${hidden} earlier event${hidden===1?"":"s"} not listed &mdash; all ${evs.length} still count towards the rows below. Click any event on the left to pin it here.</td></tr>`;
  const first=evs.length?toDay(evs[0].date)-S.win:0, last=A.D[A.D.length-1];
  const row=(cls,lab,f)=>`<tr class=${cls}><td>${lab}</td><td></td>${H.map(f).join("")}</tr>`;
  const verdicts=[];
  let out=h+row("sum",`${S.stat==="mean"?"Mean":"Median"} of all events`,([n])=>{ const v=col[n],c=avg(v);
      return `<td class="${c===null?"":c>=0?"up":"dn"}">${pctf(c)}${v.length?` <span style="color:#787b86;font-weight:400">n${v.length}</span>`:""}</td>`; });
  if([...sel()].length>=2 && scol["+1m"].length+scol["Before"].length>0)
    out+=row("sum",`${S.stat==="mean"?"Mean":"Median"} of selected`,([n])=>{ const c=avg(scol[n]);
      return `<td class="${c===null?"":c>=0?"up":"dn"}">${pctf(c)}${scol[n].length?` <span style="color:#787b86;font-weight:400">n${scol[n].length}</span>`:""}</td>`; });
  for(const g of groupsOf()) if(gcol[g.id])
    out+=row("sum",`${S.stat==="mean"?"Mean":"Median"} of ${g.label.toLowerCase()}`,([n])=>{
      const c=avg(gcol[g.id][n]);
      return `<td class="${c===null?"":c>=0?"up":"dn"}">${pctf(c)}${gcol[g.id][n].length?` <span style="color:#787b86;font-weight:400">n${gcol[g.id][n].length}</span>`:""}</td>`; });
  out+=row("sum","Share up",([n])=>`<td>${col[n].length?Math.round(100*col[n].filter(x=>x>0).length/col[n].length)+"%":"–"}</td>`);
  const pools={}; for(const [n,k] of H) pools[n]=baseline(A,Math.abs(k),[first,last]);
  out+=row("base","All days (same span)",([n])=>{ const p=pools[n], bm=avg(p), bu=p.length?Math.round(100*p.filter(x=>x>0).length/p.length):null;
      return `<td>${pctf(bm)} · ${bu===null?"–":bu+"% up"}</td>`; });
  out+=row("base","p vs random days",([n])=>{ const v=col[n], p=v.length?pval(mean(v),pools[n],v.length):null;
      if(p!==null&&p<0.05) verdicts.push(`${n}: ${pctf(mean(v))} on average vs ${pctf(mean(pools[n]))} for any day (p=${p<0.001?"<0.001":p.toFixed(3)}, n=${v.length})`);
      return `<td style="${p!==null&&p<0.05?"color:#ffa726;font-weight:600":""}">${p===null?"–":p<0.001?"<0.001":p.toFixed(3)}</td>`; });
  $("#tbl").innerHTML=out;
  const vd=$("#verdict");
  if(evs.length<3){ vd.className="verdict"; vd.innerHTML=`Only ${evs.length} usable event${evs.length===1?"":"s"} for ${A.name} &mdash; too few to say anything as a set.`; }
  else if(verdicts.length){ vd.className="verdict sig"; vd.innerHTML="<b>Differs from random days</b> at p&lt;0.05 &mdash; "+verdicts.join("; ")+". Several horizons are tested, so one in twenty clears 0.05 by luck."; }
  else { vd.className="verdict"; vd.innerHTML=`<b>Not distinguishable from random days</b> at any horizon for ${A.name} (all ${evs.length} events). Individual curves can still be striking; as a set this is a story rather than a pattern.`; }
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
  fed:S.fed,yaxis:S.yaxis,all:S.all,selAvg:S.selAvg,iqr:S.iqr,
  sel:Object.fromEntries(Object.entries(S.sel).map(([k,v])=>[k,[...v]])),
  grp:Object.fromEntries(Object.entries(S.grp).map(([k,v])=>[k,[...v]]))})); }catch(_){} }
function restore(){ try{ const r=JSON.parse(localStorage.getItem("ev2.state")||"null"); if(!r) return;
  if(SETS.some(s=>s.id===r.set)) S.set=r.set; if(ASSETS.some(a=>a.key===r.asset)) S.asset=r.asset;
  for(const k of ["win","stat","view","fed","yaxis","all","selAvg","iqr"]) if(r[k]!==undefined) S[k]=r[k];
  if(r.sel) for(const [k,v] of Object.entries(r.sel)) S.sel[k]=new Set(v);
  if(r.grp) for(const [k,v] of Object.entries(r.grp)) S.grp[k]=new Set(v);
  for(const id of ["win","stat","view","yaxis"]) document.querySelectorAll("#"+id+" button").forEach(b=>b.classList.toggle("on",String(S[id])===b.dataset.v));
}catch(_){} }

$("#set").innerHTML=SETS.map(s=>`<option value="${s.id}">${s.title} (${s.events.length})</option>`).join("");
$("#asset").innerHTML=ASSETS.map(a=>`<option value="${a.key}">${a.name} · from ${a.first.slice(0,4)}</option>`).join("");
restore();
$("#set").value=S.set; $("#asset").value=S.asset;
for(const [id,key] of [["fed","fed"],["cAll","all"],["cSel","selAvg"],["cIqr","iqr"]]){
  $("#"+id).checked=S[key]; $("#"+id).onchange=e=>{ S[key]=e.target.checked; draw(); }; }
$("#set").onchange=e=>{ S.set=e.target.value; draw(); };
$("#asset").onchange=e=>{ S.asset=e.target.value; draw(); };
$("#clear").onclick=()=>{ sel().clear(); draw(); };
$("#grpClear").onclick=()=>{ gsel().clear(); draw(); };
seg("win","win",true); seg("stat","stat"); seg("view","view"); seg("yaxis","yaxis");
draw();
</script></body></html>
"""


def main():
    os.makedirs(os.path.join(OUT, "events"), exist_ok=True)
    sets = resolve_sets()
    assets = [a for a in (write_asset(k) for k in longhist.SYMBOLS) if a]
    steps, last = fed.steps()
    with open(os.path.join(OUT, "events", "fed.json"), "w", encoding="utf-8") as f:
        json.dump({"steps": steps, "cycles": fed.cycles(), "last": last}, f, separators=(",", ":"))
    html = PAGE.replace("__SETS__", json.dumps(sets)).replace("__ASSETS__", json.dumps(assets))
    with open(os.path.join(OUT, "events.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote docs/events.html  (%d sets, %d assets)" % (len(sets), len(assets)))


if __name__ == "__main__":
    main()
