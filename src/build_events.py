#!/usr/bin/env python3
"""Build the Event Studies page: docs/events.html + docs/events/*.json.

Asset prices lined up on event dates - mega IPOs, the start of Fed hiking and
cutting cycles, yield-curve inversions, recessions, elections, halvings,
crypto crises and more (config/events.yaml).

Two views:
  ALIGNED   every event's path rebased to 0% on its day 0, on an axis of
            calendar days before/after, with the mean or median across events
            and the interquartile band.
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
from fetch import longhist, fed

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


def derived(kind):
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
                 "verified": e.get("verified"), "tag": e.get("tag")} for e in spec["events"]]
        except Exception as e:
            print("  set %-14s FAILED: %s" % (sid, str(e)[:80]))
            continue
        out.append({"id": sid, "title": spec["title"], "blurb": spec.get("blurb", "").strip(),
                    "derived": spec.get("derived"), "events": sorted(evs, key=lambda e: e["date"])})
        print("  set %-14s %3d events%s" % (sid, len(evs), " (derived)" if spec.get("derived") else ""))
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
:root{--bg:#131722;--panel:#1a1e29;--line:#2a2e39;--txt:#d1d4dc;--dim:#787b86;--up:#26a69a;--dn:#ef5350}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--txt);font:14px/1.5 -apple-system,Segoe UI,sans-serif;margin:0;padding:20px 24px 60px}
.page{max-width:1280px;margin:0 auto}
a{color:#4c9eeb}
h1{font-size:22px;font-weight:600;margin:0}
.top{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap}
.sub{color:var(--dim);font-size:12px;margin:2px 0 14px}
.ctrl{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-bottom:10px;font-size:12px;color:var(--dim)}
select{background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:3px;padding:6px 8px;font:inherit;font-size:13px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:3px;overflow:hidden}
.seg button{background:var(--bg);color:var(--dim);border:0;padding:6px 11px;font:inherit;cursor:pointer}
.seg button.on{background:#2a2e39;color:var(--txt)}
label.ck{display:inline-flex;gap:6px;align-items:center;cursor:pointer;color:var(--txt)}
section{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:12px 14px;margin-bottom:14px}
.blurb{color:var(--dim);font-size:12.5px;margin:0 0 8px;max-width:1000px}
.verdict{border-left:3px solid var(--dim);padding:6px 12px;margin:4px 0 10px;font-size:13px;background:#171b25}
.verdict.sig{border-left-color:#ffa726}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.chip{font-size:11.5px;border:1px solid var(--line);border-radius:12px;padding:2px 9px;cursor:pointer;background:var(--bg);color:var(--txt);user-select:none}
.chip.off{opacity:.35;text-decoration:line-through}
.chip.nodata{opacity:.4;cursor:default;border-style:dashed}
.chip i{font-style:normal;color:var(--dim);margin-left:5px}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--dim);font-weight:500;font-size:11.5px}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
td.up{color:var(--up)} td.dn{color:var(--dn)}
tr.sum td{border-top:1px solid #3d4452;font-weight:600}
tr.base td{color:var(--dim)}
.scroll{overflow-x:auto}
.note{color:var(--dim);font-size:11.5px;margin-top:6px}
@media (max-width:640px){body{padding:14px 12px 40px}}
</style></head><body><div class=page>
<div class=top><h1>Event Studies</h1><a href="index.html">&larr; dashboard</a></div>
<div class=sub>What prices did around IPOs, Fed turns, curve inversions, recessions and shocks &mdash; every result tested against random days.</div>

<div class=ctrl>
  <select id=set></select>
  <select id=asset></select>
  <span>Window</span><div class=seg id=win><button data-v=30>&plusmn;1m</button><button data-v=91 class=on>&plusmn;3m</button><button data-v=182>&plusmn;6m</button><button data-v=365>&plusmn;12m</button></div>
  <span>Average</span><div class=seg id=stat><button data-v=median class=on>Median</button><button data-v=mean>Mean</button></div>
  <span>View</span><div class=seg id=view><button data-v=aligned class=on>Aligned</button><button data-v=timeline>Timeline</button></div>
  <label class=ck id=fedWrap><input type=checkbox id=fed> Fed funds rate</label>
</div>

<section>
  <div class=blurb id=blurb></div>
  <div class=verdict id=verdict></div>
  <div id=chart style="width:100%;height:520px"></div>
  <div class=chips id=chips></div>
  <div class=note id=chipnote>Click an event to leave it out. Dashed = no price data for this asset on that date.</div>
</section>

<section><div class=scroll><table id=tbl></table></div>
<div class=note>Returns are close-to-close from day 0, the last close on or before the event. <b>All days</b> is the same horizon measured from every day of this asset's history over the span the events cover; <b>p</b> comes from drawing the same number of random anchor days 2,000 times. "Before" is the move INTO the event.</div></section>
</div>
<script>
const SETS=__SETS__, ASSETS=__ASSETS__;
const $=s=>document.querySelector(s);
const S={set:SETS[0].id, asset:"SPX", win:91, stat:"median", view:"aligned", fed:false, off:new Set()};
const CACHE={}; let FED=null;
const DAY=864e5;
const toDay=s=>Math.round(Date.parse(s+"T00:00:00Z")/DAY);
const fromDay=n=>new Date(n*DAY).toISOString().slice(0,10);
const median=a=>{const b=[...a].sort((x,y)=>x-y),n=b.length;return n?(n%2?b[(n-1)/2]:(b[n/2-1]+b[n/2])/2):null;};
const mean=a=>a.length?a.reduce((x,y)=>x+y,0)/a.length:null;
const pctf=v=>v===null||v===undefined||!isFinite(v)?"–":(v>=0?"+":"")+v.toFixed(1)+"%";

async function asset(k){
  if(CACHE[k]) return CACHE[k];
  const j=await (await fetch("events/"+k+".json")).json();
  const D=new Int32Array(j.dd.length+1); D[0]=j.d0; for(let i=0;i<j.dd.length;i++) D[i+1]=D[i]+j.dd[i];
  return CACHE[k]={name:j.name, D, C:j.c};
}
// last index with D[i] <= t, or -1
function idx(A,t){ let lo=0,hi=A.D.length-1,r=-1; while(lo<=hi){const m=(lo+hi)>>1; if(A.D[m]<=t){r=m;lo=m+1;} else hi=m-1;} return r; }
function retAt(A,t0,k){            // % move from the close on/before t0 to the close on/before t0+k
  const a=idx(A,t0); if(a<0) return null;
  if(t0+k>A.D[A.D.length-1]) return null;           // the future has not happened
  if(t0-A.D[a]>7) return null;                       // event fell in a long data gap
  const b=idx(A,t0+k); if(b<0) return null;
  return (A.C[b]/A.C[a]-1)*100;
}
function events(){ return SETS.find(s=>s.id===S.set).events; }
function usable(A,e){ const t=toDay(e.date); const a=idx(A,t); return a>=0 && t-A.D[a]<=7 && t>=A.D[0]; }

function eventPaths(A){
  const W=S.win, out=[];
  for(const e of events()){
    if(S.off.has(e.date+e.label) || !usable(A,e)) continue;
    const t0=toDay(e.date), xs=[], ys=[], cd=[];
    for(let k=-W;k<=W;k++){ const r=retAt(A,t0,k); xs.push(k); ys.push(r===null?null:+r.toFixed(2)); cd.push(fromDay(t0+k)); }
    out.push({e,xs,ys,cd});
  }
  return out;
}

function horizons(){ return [["Before",-S.win],["+1m",30],["+3m",91],["+6m",182],["+12m",365]].filter(h=>h[1]<0||h[1]<=Math.max(S.win,91)||h[1]===365); }

// Baseline: the same horizon from EVERY day of the asset's history across the
// events' span, and a random-anchor-day null for the p-value.
function baseline(A,k,n,span){
  const vals=[];
  const i0=Math.max(0,idx(A,span[0])), i1=idx(A,span[1]);
  for(let i=Math.max(i0,0);i<=i1;i++){ const t=A.D[i]; const r=retAt(A,t,k); if(r!==null) vals.push(r); }
  return vals;
}
function pval(obsMean, pool, n){
  if(pool.length<n*3||n<3) return null;
  let c=0; const mu=mean(pool), dObs=Math.abs(obsMean-mu);
  for(let d=0;d<2000;d++){ let s=0; for(let j=0;j<n;j++) s+=pool[(Math.random()*pool.length)|0]; if(Math.abs(s/n-mu)>=dObs) c++; }
  return c/2000;
}

async function draw(){
  const A=await asset(S.asset), set=SETS.find(s=>s.id===S.set);
  $("#blurb").innerHTML=`<b>${set.title}</b> &mdash; ${set.blurb}${set.derived?' <i style="color:#787b86">(dates derived from data, updated each build)</i>':''}`;
  $("#fedWrap").style.display = S.view==="timeline" ? "" : "none";
  chips(A);
  if(S.view==="aligned") aligned(A); else await timeline(A);
  table(A);
}

function aligned(A){
  const P=eventPaths(A), tr=[];
  const W=S.win, ks=[]; for(let k=-W;k<=W;k++) ks.push(k);
  for(const p of P){
    const end=p.ys.filter(v=>v!==null).slice(-1)[0];
    tr.push({x:p.xs,y:p.ys,customdata:p.cd,type:"scatter",mode:"lines",name:p.e.label,
      line:{width:1,color:end===undefined?"#888":end>=0?"rgba(38,166,154,.55)":"rgba(239,83,80,.55)"},
      hovertemplate:"<b>"+p.e.label+"</b><br>%{customdata}: %{y:+.1f}%<extra></extra>",connectgaps:false});
  }
  // central line and interquartile band, requiring most events to have data
  const need=Math.max(2,Math.ceil(P.length*0.6)), mid=[], q1=[], q3=[];
  ks.forEach((k,j)=>{ const v=P.map(p=>p.ys[j]).filter(x=>x!==null).sort((a,b)=>a-b);
    if(v.length>=need){ mid.push(S.stat==="mean"?mean(v):median(v)); q1.push(v[Math.floor((v.length-1)*.25)]); q3.push(v[Math.ceil((v.length-1)*.75)]); }
    else { mid.push(null); q1.push(null); q3.push(null); } });
  tr.push({x:ks,y:q3,type:"scatter",mode:"lines",line:{width:0},hoverinfo:"skip",showlegend:false});
  tr.push({x:ks,y:q1,type:"scatter",mode:"lines",line:{width:0},fill:"tonexty",fillcolor:"rgba(33,150,243,.12)",hoverinfo:"skip",showlegend:false});
  tr.push({x:ks,y:mid,type:"scatter",mode:"lines",name:(S.stat==="mean"?"Mean":"Median")+" of "+P.length,
    line:{width:3,color:"#2196f3"},hovertemplate:"<b>"+(S.stat==="mean"?"Mean":"Median")+"</b> day %{x:+d}: %{y:+.1f}%<extra></extra>"});
  Plotly.react("chart",tr,{paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#9aa0ac",size:11},
    margin:{l:56,r:16,t:10,b:44},showlegend:false,hovermode:"closest",
    xaxis:{title:{text:"calendar days from the event",font:{size:11}},gridcolor:"#20242f",zeroline:false,range:[-W,W]},
    yaxis:{title:{text:"% from day 0",font:{size:11}},gridcolor:"#20242f",zerolinecolor:"#3d4452",ticksuffix:"%"},
    shapes:[{type:"line",x0:0,x1:0,yref:"paper",y0:0,y1:1,line:{color:"#ffa726",width:1.5,dash:"dot"}}],
    annotations:[{x:0,y:1,yref:"paper",text:"event",showarrow:false,font:{color:"#ffa726",size:11},yanchor:"bottom"}]},
    {displaylogo:false,responsive:true});
}

async function timeline(A){
  const xs=[], ys=[]; for(let i=0;i<A.D.length;i++){ xs.push(fromDay(A.D[i])); ys.push(A.C[i]); }
  const tr=[{x:xs,y:ys,type:"scatter",mode:"lines",name:A.name,line:{color:"#d1d4dc",width:1.2},
             hovertemplate:"%{x|%d %b %Y}: %{y:,.4~g}<extra></extra>"}];
  const shapes=[], ann=[];
  events().forEach((e,j)=>{
    if(S.off.has(e.date+e.label)) return;
    shapes.push({type:"line",x0:e.date,x1:e.date,yref:"paper",y0:0,y1:1,line:{color:"rgba(255,167,38,.65)",width:1,dash:"dot"}});
    ann.push({x:e.date,y:1-(j%4)*0.045,yref:"paper",text:e.label.length>22?e.label.slice(0,21)+"…":e.label,showarrow:false,
              font:{size:9.5,color:"#ffb74d"},xanchor:"left",bgcolor:"rgba(19,23,34,.7)"});
  });
  const lay={paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#9aa0ac",size:11},
    margin:{l:62,r:S.fed?50:16,t:10,b:40},showlegend:false,hovermode:"x unified",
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
  // Open on the span the events cover (with two years either side), not on
  // all of history - and refit the log axis to whatever is visible, since
  // Plotly autoranges y over the whole series and squashes a 1990s zoom.
  const evd=events().filter(e=>!S.off.has(e.date+e.label)).map(e=>e.date);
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
}
function fitTimeline(A,r){
  const a=toDay(String(r[0]).slice(0,10)), b=toDay(String(r[1]).slice(0,10));
  let lo=Infinity,hi=-Infinity;
  for(let i=0;i<A.D.length;i++){ if(A.D[i]<a||A.D[i]>b) continue; const v=A.C[i]; if(v<lo)lo=v; if(v>hi)hi=v; }
  if(!isFinite(lo)) return;
  const L0=Math.log10(lo*0.92), L1=Math.log10(hi*1.08);
  // Across several decades, one tick per power of ten. Within one decade a
  // log axis only labels its 2s and 5s, which can leave a single "5" on the
  // axis - so narrow spans get evenly spaced price ticks ("L" = linear step).
  const wide=(L1-L0)>1.3, raw=(hi-lo)/5, p10=Math.pow(10,Math.floor(Math.log10(raw))), n=raw/p10;
  const step=(n<=1?1:n<=2?2:n<=5?5:10)*p10;
  const up={"yaxis.range":[L0,L1],"yaxis.dtick":wide?1:"L"+step,"yaxis.tickformat":wide?"~s":",.4~g",_fit:true};
  if(S.fed && FED){
    let m=0; for(const [d,v] of FED.steps){ const t=toDay(d); if(t>=a-400&&t<=b&&v>m) m=v; }
    up["yaxis2.range"]=[0,Math.ceil(m+0.5)];
  }
  Plotly.relayout("chart",up);
}

function chips(A){
  $("#chips").innerHTML=events().map(e=>{
    const k=e.date+e.label, ok=usable(A,e);
    return `<span class="chip ${ok?"":"nodata"} ${S.off.has(k)?"off":""}" data-k="${k.replace(/"/g,"&quot;")}" title="${e.date}${e.verified?" · date "+e.verified:""}">${e.label}<i>${e.date}</i></span>`;
  }).join("");
  $("#chips").querySelectorAll(".chip:not(.nodata)").forEach(c=>c.onclick=()=>{
    const k=c.dataset.k; S.off.has(k)?S.off.delete(k):S.off.add(k); draw(); });
}

function table(A){
  const H=[["Before",-S.win],["+1m",30],["+3m",91],["+6m",182],["+12m",365]];
  const evs=events().filter(e=>!S.off.has(e.date+e.label)&&usable(A,e));
  let h=`<tr><th>Event</th><th>Date</th>${H.map(([n,k])=>`<th>${n==="Before"?"Before (−"+(S.win>=365?"12":Math.round(S.win/30.4))+"m)":n}</th>`).join("")}</tr>`;
  const col={}; H.forEach(([n])=>col[n]=[]);
  for(const e of evs){
    const t0=toDay(e.date);
    h+=`<tr><td>${e.label}</td><td>${e.date}</td>`;
    for(const [n,k] of H){
      // "Before" is the move INTO the event: from day -W to day 0.
      const r = k<0 ? (()=>{ const a=retAt(A,t0+k,-k); return a; })() : retAt(A,t0,k);
      if(r!==null) col[n].push(r);
      h+=`<td class="${r===null?"":r>=0?"up":"dn"}">${pctf(r)}</td>`;
    }
    h+="</tr>";
  }
  const first=evs.length?toDay(evs[0].date)-S.win:0, last=A.D[A.D.length-1];
  let sumR=`<tr class=sum><td>${S.stat==="mean"?"Mean":"Median"} of events</td><td></td>`;
  let upR=`<tr class=sum><td>Share up</td><td></td>`;
  let baseR=`<tr class=base><td>All days (same span)</td><td></td>`;
  let pR=`<tr class=base><td>p vs random days</td><td></td>`;
  const verdicts=[];
  for(const [n,k] of H){
    const v=col[n], c=S.stat==="mean"?mean(v):median(v);
    sumR+=`<td class="${c===null?"":c>=0?"up":"dn"}">${pctf(c)}${v.length?` <span style="color:#787b86;font-weight:400">n${v.length}</span>`:""}</td>`;
    upR+=`<td>${v.length?Math.round(100*v.filter(x=>x>0).length/v.length)+"%":"–"}</td>`;
    const kk=Math.abs(k), pool=baseline(A,kk,v.length,[first,last]);
    const bm=S.stat==="mean"?mean(pool):median(pool), bu=pool.length?Math.round(100*pool.filter(x=>x>0).length/pool.length):null;
    baseR+=`<td>${pctf(bm)} · ${bu===null?"–":bu+"% up"}</td>`;
    const p=v.length?pval(mean(v),pool,v.length):null;
    pR+=`<td style="${p!==null&&p<0.05?"color:#ffa726;font-weight:600":""}">${p===null?"–":p<0.001?"<0.001":p.toFixed(3)}</td>`;
    if(p!==null&&p<0.05) verdicts.push(`${n}: events ${pctf(mean(v))} on average vs ${pctf(mean(pool))} for any day (p=${p<0.001?"<0.001":p.toFixed(3)}, n=${v.length})`);
  }
  $("#tbl").innerHTML=h+sumR+"</tr>"+upR+"</tr>"+baseR+"</tr>"+pR+"</tr>";
  const vd=$("#verdict");
  if(evs.length<3){ vd.className="verdict"; vd.innerHTML=`Only ${evs.length} usable event${evs.length===1?"":"s"} for ${A.name} &mdash; too few to say anything.`; }
  else if(verdicts.length){ vd.className="verdict sig"; vd.innerHTML="<b>Differs from random days</b> at p&lt;0.05 &mdash; "+verdicts.join("; ")+". With several horizons tested, expect one in twenty to clear 0.05 by luck."; }
  else { vd.className="verdict"; vd.innerHTML=`<b>Not distinguishable from random days</b> at any horizon for ${A.name} (n=${evs.length}). Individual paths can still be striking; as a set, this is a story rather than a pattern.`; }
}

function seg(id,key,num){ document.querySelectorAll("#"+id+" button").forEach(b=>b.onclick=()=>{
  document.querySelectorAll("#"+id+" button").forEach(x=>x.classList.remove("on")); b.classList.add("on");
  S[key]=num?+b.dataset.v:b.dataset.v; save(); draw(); }); }
function save(){ try{ localStorage.setItem("ev.state",JSON.stringify({set:S.set,asset:S.asset,win:S.win,stat:S.stat,view:S.view,fed:S.fed})); }catch(_){} }
function restore(){ try{ const r=JSON.parse(localStorage.getItem("ev.state")||"null"); if(!r) return;
  if(SETS.some(s=>s.id===r.set)) S.set=r.set; if(ASSETS.some(a=>a.key===r.asset)) S.asset=r.asset;
  for(const k of ["win","stat","view","fed"]) if(r[k]!==undefined) S[k]=r[k];
  for(const [id,key] of [["win","win"],["stat","stat"],["view","view"]])
    document.querySelectorAll("#"+id+" button").forEach(b=>b.classList.toggle("on",String(S[key])===b.dataset.v));
}catch(_){} }

$("#set").innerHTML=SETS.map(s=>`<option value="${s.id}">${s.title} (${s.events.length})</option>`).join("");
$("#asset").innerHTML=ASSETS.map(a=>`<option value="${a.key}">${a.name} · from ${a.first.slice(0,4)}</option>`).join("");
restore();
$("#set").value=S.set; $("#asset").value=S.asset; $("#fed").checked=S.fed;
$("#set").onchange=e=>{ S.set=e.target.value; S.off.clear(); save(); draw(); };
$("#asset").onchange=e=>{ S.asset=e.target.value; save(); draw(); };
$("#fed").onchange=e=>{ S.fed=e.target.checked; save(); draw(); };
seg("win","win",true); seg("stat","stat"); seg("view","view");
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
