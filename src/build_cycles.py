#!/usr/bin/env python3
"""Build the cycle-composite page: docs/cycles.html + docs/cycles/<KEY>.json.

One JSON per instrument, holding every year's percentage path under both
alignments. Every composite the page can draw - mean or median, any cohort,
any hand-picked set of years - is derived from those paths in the browser, so
the toggles are instant and the server never has to anticipate a combination.

  python src/build_cycles.py            # all symbols
  python src/build_cycles.py BTC NDX    # just these
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from fetch import longhist, fed
import cycles

OUT = "docs"

PAGE = r"""<!doctype html><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Cycle Composites</title>
<style>
:root{--bg:#131722;--panel:#1a1e29;--line:#2a2e39;--txt:#d1d4dc;--dim:#787b86;--actual:#2196f3}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--txt);font:14px/1.5 -apple-system,Segoe UI,sans-serif;margin:0;padding:20px}
a{color:#2196f3}
h1{font-size:18px;margin:0 0 4px;font-weight:600}
.sub{color:var(--dim);font-size:12px;margin-bottom:16px}
.wrap{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap}
.side{width:216px;flex:none}
.main{flex:1;min-width:420px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:12px 14px;margin-bottom:12px}
.card h3{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);margin:0 0 10px;font-weight:600}
select{width:100%;background:var(--bg);color:var(--txt);border:1px solid var(--line);border-radius:3px;padding:6px 8px;font:inherit}
.seg{display:flex;border:1px solid var(--line);border-radius:3px;overflow:hidden}
.seg button{flex:1;background:var(--bg);color:var(--dim);border:0;padding:7px 4px;font:inherit;font-size:12px;cursor:pointer}
.seg button.on{background:#2a3142;color:#fff;font-weight:600}
.seg button:focus-visible{outline:2px solid #2196f3;outline-offset:-2px}
.help{display:inline-block;width:14px;height:14px;line-height:14px;text-align:center;border:1px solid var(--dim);border-radius:50%;color:var(--dim);font-size:10px;cursor:help;margin-left:5px;position:relative;font-weight:400}
.help:hover>span,.help:focus>span{display:block}
.help>span{display:none;position:absolute;left:20px;top:-6px;width:268px;background:#0d1017;border:1px solid #3a3f4b;border-radius:4px;padding:9px 11px;color:var(--txt);font-size:12px;line-height:1.45;z-index:20;text-align:left;box-shadow:0 6px 20px rgba(0,0,0,.6);font-weight:400;text-transform:none;letter-spacing:0}
.help>span b{color:#fff;display:block;margin-bottom:2px}
.help>span em{display:block;margin-top:7px;color:var(--dim);font-style:normal}
.help>span code{color:#8bc34a;font-size:11px}
label.ck{display:flex;align-items:center;gap:7px;padding:3px 0;cursor:pointer;font-size:13px}
label.ck input{accent-color:#2196f3;margin:0}
.sw{width:11px;height:11px;border-radius:2px;flex:none}
.years{display:flex;flex-wrap:wrap;gap:4px;max-height:120px;overflow-y:auto;margin-top:4px}
.years button{background:var(--bg);border:1px solid var(--line);color:var(--dim);border-radius:3px;padding:2px 6px;font:inherit;font-size:11px;cursor:pointer}
.years button.up{color:#26c6a6;border-color:#27493f}
.years button.down{color:#ff7043;border-color:#4d2b1f}
.years button.on{background:#2a3142;outline:2px solid #f06292;outline-offset:-2px;font-weight:700}
.chiplegend{display:flex;gap:12px;margin-top:8px;font-size:11px;color:var(--dim)}
.chiplegend i{font-style:normal}
#chart,#brush{width:100%;height:auto;display:block;background:var(--panel);border:1px solid var(--line);border-radius:4px}
#brush{margin-top:8px;cursor:ew-resize;touch-action:none}
.note{color:var(--dim);font-size:12px;margin-top:10px}
.warn{background:#3a2a1b;color:#ffb74d;border-radius:3px;padding:8px 10px;font-size:12px;margin-top:8px;display:none}
.zoomrow{display:flex;justify-content:space-between;align-items:center;margin-top:6px;font-size:11px;color:var(--dim)}
.zoomrow button{background:var(--bg);border:1px solid var(--line);color:var(--dim);border-radius:3px;padding:3px 9px;font:inherit;font-size:11px;cursor:pointer}
table.tt{border-collapse:collapse;font-size:12px}
</style>

<div style="display:flex;align-items:baseline;gap:14px"><h1>Cycle Composites</h1><a href="index.html">&larr; dashboard</a></div>
<div class=sub id=sub>Loading&hellip;</div>

<div class=wrap>
  <div class=side>
    <div class=card><h3>Instrument</h3><select id=sym></select></div>

    <div class=card>
      <h3>Alignment <span class=help tabindex=0>?<span>
        <b>How years are stacked</b>
        <b style="color:#26a69a;margin-top:6px">Trading day</b>
        Session 1 over session 1. Ignores weekends and holidays entirely.
        Use when you care how far into the <em style="display:inline">trading</em> year we are.
        <b style="color:#26a69a;margin-top:6px">Calendar day</b>
        14 March over 14 March; non-trading days carry the last close forward.
        Use when you care about a <em style="display:inline">date</em> &ndash; an expiry,
        a tax deadline, "the September effect".
        <em>Equity years run 250&ndash;253 sessions, so the two drift about a month
        apart by December.</em>
      </span></span></h3>
      <div class=seg id=align>
        <button data-v=trading class=on>Trading day</button>
        <button data-v=calendar>Calendar day</button>
      </div>
      <div class=warn id=alignWarn></div>
    </div>

    <div class=card>
      <h3>Average <span class=help tabindex=0>?<span>
        <b>How years are combined</b>
        <b style="color:#26a69a;margin-top:6px">Mean</b>
        The arithmetic average. What these tools normally show &ndash; but one
        2008, 2020 or 2017 drags the whole curve.
        <b style="color:#26a69a;margin-top:6px">Median</b>
        The middle year at every point. Describes the
        <em style="display:inline">typical</em> year and ignores the outlier.
        <em>Bitcoin's mean composite peaks near +600% because 2013 ran +5,500%.
        Its median is nearer +115%.</em>
      </span></span></h3>
      <div class=seg id=stat>
        <button data-v=mean class=on>Mean</button>
        <button data-v=median>Median</button>
      </div>
    </div>

    <div class=card>
      <h3>Y axis <span class=help tabindex=0>?<span>
        <b>What the vertical axis shows</b>
        <b style="color:#26a69a;margin-top:6px">Percent</b>
        Each year rebased to 0% at its own first bar &ndash; the only way to
        compare years directly.
        <b style="color:#26a69a;margin-top:6px">Price</b>
        The same curves projected onto <em style="display:inline">this year's</em>
        opening price, so a composite becomes a price path in real units.
        <em>Raw historical price cannot be overlaid at all: the Nasdaq 100 opened
        1986 near 130 and 2026 near 25,000.</em>
      </span></span></h3>
      <div class=seg id=yaxis>
        <button data-v=pct class=on>Percent</button>
        <button data-v=price>Price</button>
      </div>
      <div class=seg id=scale style="margin-top:6px">
        <button data-v=linear class=on>Linear</button>
        <button data-v=log>Log</button>
      </div>
      <div class=warn id=scaleWarn></div>
    </div>

    <div class=card>
      <h3>Period composites <span class=help tabindex=0>?<span>
        <b>Two independent choices</b>
        <b style="color:#26a69a;margin-top:6px">Sampling &mdash; Consecutive</b>
        A block of N years in a row. A 5-year composite is
        <code>2021,2022,2023,2024,2025</code>. Answers "what have recent years
        been doing".
        <b style="color:#26a69a;margin-top:6px">Sampling &mdash; Every Nth</b>
        One year every N, sharing a phase. A 5-year composite is
        <code>2021,2016,2011,2006&hellip;</code>. Answers "is there a
        <em style="display:inline">cycle</em> of this length".
        <b style="color:#26a69a;margin-top:6px">Anchor &mdash; Rolling</b>
        Counts back from the current year, so the set moves every January.
        <b style="color:#26a69a;margin-top:6px">Anchor &mdash; Fixed</b>
        Pinned to a year you choose. Consecutive takes the N years ending there;
        Every&nbsp;Nth takes every year in phase with it, in both directions.
        <em>The two dimensions are independent, so there are four composites for
        each period length. Rolling + Every&nbsp;Nth is the same as a fixed
        anchor whose year shares the current year's phase.</em>
      </span></span></h3>
      <div class=seg id=sampling>
        <button data-v=consec class=on>Consecutive</button>
        <button data-v=stride>Every Nth</button>
      </div>
      <div class=seg id=anchorMode style="margin-top:6px">
        <button data-v=rolling class=on>Rolling</button>
        <button data-v=fixed>Fixed</button>
      </div>
      <select id=anchorYear style="margin-top:6px;display:none"></select>
      <div style="margin-top:8px" id=periods></div>
    </div>

    <div class=card><h3>Other curves</h3><div id=cohorts></div></div>
    <div class=card>
      <h3>Fed funds <span class=help tabindex=0>?<span>
        <b>The policy rate over the year you are looking at</b>
        Draws the Fed funds target (right-hand axis) for the live year, and for a
        single custom year if one is picked. Dashed vertical lines mark where a
        hiking or cutting cycle STARTED.
        <em>Cycles are derived from the target rate, not typed in: a run of
        same-direction moves totalling at least 75bp. That drops the 1980s
        habit of 1/16-point nudges while keeping 1994, 1999, 2004, 2015 and
        2022 for hikes and 2001, 2007, 2019 and 2024 for cuts. Recent dates are
        FRED's effective dates, which can trail the FOMC statement by a day.</em>
      </span></span></h3>
      <label class=ck><input type=checkbox id=fedOn><span>Show rate and cycle starts</span></label>
      <div id=fedNote style="color:var(--dim);font-size:11px;margin-top:4px"></div>
    </div>
    <div class=card>
      <h3>Custom years <span class=help tabindex=0>?<span>
        <b>Bull and bear are computed, not curated</b>
        A year is coloured by its own calendar-year return: green for a year
        that finished up, orange for one that finished down. Hover a year for
        the figure.
        <em>The reference tool keeps a hand-written bull/bear list, which covers
        one instrument and goes stale. Taking the sign of the year is objective
        and works for gold and copper too &ndash; and on Bitcoin it recovers the
        conventional bear years (2014, 2018, 2022) without being told.</em>
      </span></span></h3>
      <div class=years id=years></div>
      <div class=chiplegend id=chiplegend></div>
    </div>
  </div>

  <div class=main>
    <svg id=chart viewBox="0 0 900 470" preserveAspectRatio="xMidYMid meet"></svg>
    <svg id=brush viewBox="0 0 900 52" preserveAspectRatio="none"></svg>
    <div class=zoomrow>
      <span id=zoomLabel></span>
      <button id=extToggle>Context months: on</button>
      <button id=zoomReset>Reset zoom</button>
    </div>
    <div class=note id=note></div>
  </div>
</div>

<script>
const SYMBOLS = __SYMBOLS__;
const PERIODS = [{n:5,color:"#8bc34a"},{n:10,color:"#4dd0e1"},{n:20,color:"#7986cb"}];
const COHORTS = [
  {id:"all",    label:"All years",        color:"#26a69a"},
  {id:"y1",     label:"Y1 Post-election", color:"#ffb74d"},
  {id:"y2",     label:"Y2 Midterm",       color:"#ef5350"},
  {id:"y3",     label:"Y3 Pre-election",  color:"#b388ff"},
  {id:"y4",     label:"Y4 Election",      color:"#ff7043"},
  {id:"bull",   label:"Bull years",       color:"#26c6a6"},
  {id:"bear",   label:"Bear years",       color:"#ff7043"},
  {id:"halving",label:"Halving years",    color:"#9575cd"},
  {id:"fedhike",label:"Fed hike-start years", color:"#ef9a9a"},
  {id:"fedcut", label:"Fed cut-start years",  color:"#80deea"},
  {id:"custom", label:"Custom",           color:"#f06292"}
];
const S = {sym:SYMBOLS[0].key, align:"trading", stat:"mean", yaxis:"pct", scale:"linear",
           sampling:"consec", anchorMode:"rolling", anchorYear:null, ext:true, fedOn:false,
           on:new Set(["all"]), periods:new Set(), custom:new Set(),
           data:null, hover:null, x0:0, x1:1};

const $ = s => document.querySelector(s);
const median = a => { const b=[...a].sort((x,y)=>x-y), n=b.length;
  return n%2 ? b[(n-1)/2] : (b[n/2-1]+b[n/2])/2; };
const domainW = () => S.align==="trading"
  ? (S.data.tradingTypical || S.data.tradingLen) : S.data.calendarLen;
// Context months either side. PAD is 0 when the toggle is off, which collapses
// every bit of extension arithmetic below back to the original 12-month view.
const PAD = () => S.ext ? (S.data[S.align].pad || 0) : 0;
const fullW = () => PAD()*2 + domainW();
// Index of the focus year inside the extended domain.
const mainA = () => PAD(), mainB = () => PAD() + domainW() - 1;

function eligible(){
  const part = new Set(S.data.partialYears);
  return S.data[S.align].years.filter(y => !part.has(y));
}

// The 2x2: {consecutive | every Nth} x {rolling | fixed anchor}.
function periodYears(n){
  const ys = eligible();
  if(!ys.length) return [];
  const anchor = S.anchorMode==="fixed" && S.anchorYear ? S.anchorYear : S.data.currentYear;
  if(S.sampling==="consec")
    return ys.filter(y => y <= anchor).slice(-n);
  return ys.filter(y => Math.abs(y-anchor) % n === 0
                        && (S.anchorMode==="fixed" || y <= anchor));
}
function periodLabel(n){
  const mode = S.sampling==="consec" ? "consecutive" : "every "+n+"th";
  const anc  = S.anchorMode==="fixed" && S.anchorYear ? " from "+S.anchorYear : "";
  return n+"-year ("+mode+anc+")";
}
const yearRet = y => { const v=S.data.yearReturn && S.data.yearReturn[y];
  return (v===undefined||v===null) ? null : v; };
function cohortYears(id){
  const ys = eligible();
  if(id==="all")     return ys;
  if(id==="y1")      return ys.filter(y=>y%4===1);
  if(id==="y2")      return ys.filter(y=>y%4===2);
  if(id==="y3")      return ys.filter(y=>y%4===3);
  if(id==="y4")      return ys.filter(y=>y%4===0);
  if(id==="bull")    return ys.filter(y=>yearRet(y)>0);
  if(id==="bear")    return ys.filter(y=>yearRet(y)<0);
  if(id==="halving") return ys.filter(y=>[2012,2016,2020,2024,2028].includes(y));
  // Years in which the Fed STARTED a hiking or cutting cycle (derived from the
  // target rate, >= 75bp runs). The composite is "the average year in which
  // the Fed turned".
  if(id==="fedhike"||id==="fedcut"){
    if(!S.fed) return [];
    const k=id==="fedhike"?"hike":"cut";
    const set=new Set(S.fed.cycles.filter(c=>c.kind===k).map(c=>+c.date.slice(0,4)));
    return ys.filter(y=>set.has(y));
  }
  if(id==="custom")  return ys.filter(y=>S.custom.has(y));
  return [];
}

// One extended array per cohort: [pre months][the year][post months]. The three
// blocks are averaged the same way and by the same rule, so a dashed wing is as
// honest as the solid middle - it is just a part of the path that belongs to the
// neighbouring year.
function composite(years){
  const A = S.data[S.align], w = domainW(), pad = PAD();
  const out = new Array(pad*2 + w).fill(null);
  // A point must be backed by most of the cohort, or the final index is
  // averaged from leap years alone and the curve ends in a cliff.
  const need = Math.min(years.length, Math.max(2, Math.ceil(years.length*0.6)));
  const avg = v => S.stat==="mean" ? v.reduce((a,b)=>a+b,0)/v.length : median(v);
  const fill = (src, from, len) => {
    if(!src) return;
    for(let i=0;i<len;i++){
      const v=[];
      for(const y of years){ const p=src[y];
        if(p && p[i]!==null && p[i]!==undefined) v.push(p[i]); }
      if(v.length>=need) out[from+i] = avg(v);
    }
  };
  if(pad){ fill(A.pre, 0, pad); fill(A.post, pad+w, pad); }
  fill(A.paths, pad, w);
  return out;
}
function toPrice(arr){
  const p0 = S.data.currentStart;
  if(!p0) return arr;
  return arr.map(v => v===null||v===undefined ? null : p0*(1+v/100));
}
function series(){
  const out=[], px = S.yaxis==="price";
  // The live year goes through the same extended builder so its lead-in from
  // last autumn is drawn too. Its post wing is simply empty - it has not
  // happened - which is correct rather than something to hide.
  if(S.data[S.align].paths[S.data.currentYear]){
    const a = composite([S.data.currentYear]);
    out.push({id:"actual", label:"Actual "+S.data.currentYear, colorRaw:"#2196f3",
              data: px?toPrice(a):a, n:1});
  }
  for(const p of PERIODS){
    if(!S.periods.has(p.n)) continue;
    const ys = periodYears(p.n);
    if(ys.length<2) continue;
    const d0 = composite(ys);
    out.push({id:"p"+p.n, label:periodLabel(p.n), colorRaw:p.color,
              data:px?toPrice(d0):d0, n:ys.length, years:ys});
  }
  for(const c of COHORTS){
    if(!S.on.has(c.id)) continue;
    const ys = cohortYears(c.id);
    // One year is a legitimate selection - it is that year's own path rather
    // than an average of anything, which is exactly what picking a single year
    // off the grid should give you. Name it by the year so the legend does not
    // claim a composite that isn't one.
    if(!ys.length) continue;
    const d0 = composite(ys);
    out.push({id:c.id, label: ys.length===1 ? String(ys[0]) : c.label,
              colorRaw:c.color, data:px?toPrice(d0):d0, n:ys.length, years:ys});
  }
  return out;
}

const W=900,H=470,ML=64,MT=16,MB=54;
let MR=14;          // widens to make room for the Fed axis when the overlay is on
const BW=900,BH=52,BM=4;
const MON=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];

function viewRange(){
  const w=fullW();
  return [Math.max(0,Math.round(S.x0*(w-1))), Math.min(w-1,Math.round(S.x1*(w-1)))];
}
function niceStep(r){ if(!(r>0)) return 1;
  const p=Math.pow(10,Math.floor(Math.log10(r))), n=r/p;
  return (n<=1?1:n<=2?2:n<=5?5:10)*p; }
function fmt(v){
  if(S.yaxis==="pct") return (Math.abs(v)>=1000? v.toFixed(0) : v.toFixed(1))+"%";
  const a=Math.abs(v);
  if(a>=1000) return v.toLocaleString(undefined,{maximumFractionDigits:0});
  if(a>=10) return v.toFixed(1);
  if(a>=1) return v.toFixed(2);
  return v.toPrecision(3);
}
function dayLabel(i){ const d=new Date(2001,0,1); d.setDate(i+1);
  return d.toLocaleDateString(undefined,{day:"numeric",month:"short"}); }
// x index <-> calendar-day offset from 1 January of the focus year. Calendar
// mode is exact. Trading mode interpolates between the month-start knots in
// monthTicks (the median session at which each month begins), so a session
// number reads as an approximate date to within a session or two.
const MSTART=[0,31,59,90,120,151,181,212,243,273,304,334,365];
function knots(){ const w=domainW(), mt=S.data[S.align].monthTicks;
  return {xs:[...mt, w], ds:MSTART}; }
function offToX(off){
  const pad=PAD(), w=domainW();
  if(S.align==="calendar") return pad+off;
  const {xs,ds}=knots();
  if(off<0) return pad+off*w/365;
  if(off>=365) return pad+w+(off-365)*w/365;
  let k=0; while(k<11 && off>=ds[k+1]) k++;
  return pad+xs[k]+(off-ds[k])/(ds[k+1]-ds[k])*(xs[k+1]-xs[k]);
}
function xToOff(x){
  const pad=PAD(), w=domainW(), j=x-pad;
  if(S.align==="calendar") return j;
  const {xs,ds}=knots();
  if(j<0) return j*365/w;
  if(j>=w) return 365+(j-w)*365/w;
  let k=0; while(k<11 && j>=xs[k+1]) k++;
  return ds[k]+(j-xs[k])/Math.max(1,xs[k+1]-xs[k])*(ds[k+1]-ds[k]);
}
function offDate(off){ const d=new Date(2001,0,1); d.setDate(1+Math.round(off));
  return d.toLocaleDateString(undefined,{day:"numeric",month:"short"}); }
// An x index can land in the previous year, the focus year or the next one.
function axisLabel(i){
  const pad=PAD(), w=domainW(), off=xToOff(i);
  const when = (S.align==="trading" ? "≈" : "") + offDate(((off%365)+365)%365);
  const tag = i<pad ? " (prev yr)" : i>pad+w-1 ? " (next yr)" : "";
  if(S.align==="trading"){
    const sess = i<pad ? w-(pad-i)+1 : i>pad+w-1 ? i-pad-w+1 : i-pad+1;
    return when+tag+" · session "+sess;
  }
  return when+tag;
}

// Fed funds on the year(s) being looked at: always the live year, plus a single
// custom year when exactly one is picked. A multi-year composite has no single
// rate path, so it gets only the cycle-start markers of its member years.
function rateAt(ds){ const st=S.fed.steps; let lo=0, hi=st.length-1, r=null;
  while(lo<=hi){ const m=(lo+hi)>>1; if(st[m][0]<=ds){ r=st[m][1]; lo=m+1; } else hi=m-1; }
  return r; }
function fedYears(){
  const ys=[S.data.currentYear];
  if(S.on.has("custom") && S.custom.size===1) ys.push([...S.custom][0]);
  return ys;
}
function fedLayer(X, i0, i1){
  if(!S.fedOn || !S.fed) return "";
  let g="", rmax=0;
  const paths=[];
  const ymd=(y,off)=>{ const d=new Date(Date.UTC(y,0,1)); d.setUTCDate(1+Math.round(off)); return d.toISOString().slice(0,10); };
  fedYears().forEach((y,k)=>{
    const pts=[];
    for(let i=i0;i<=i1;i++){
      const ds=ymd(y, xToOff(i));
      if(ds>S.fed.last && y===S.data.currentYear && ds>new Date().toISOString().slice(0,10)) break;
      const r=rateAt(ds); if(r===null) continue;
      pts.push([i,r]); if(r>rmax) rmax=r;
    }
    paths.push({y,pts,col:k===0?"#ffd54f":"#f48fb1"});
  });
  rmax=Math.max(1, Math.ceil(rmax+0.5));
  const RY=r=>MT+(1-r/rmax)*(H-MT-MB);
  for(let r=0;r<=rmax;r+=rmax>8?2:1)
    g+=`<text x=${W-MR+6} y=${(RY(r)+4).toFixed(1)} fill="#a08a3c" font-size="10.5">${r}%</text>`;
  for(const p of paths){
    let d=""; p.pts.forEach(([i,r],j)=>{ d+=(j?"L":"M")+X(i).toFixed(1)+" "+RY(r).toFixed(1)+" "; });
    if(d) g+=`<path d="${d}" fill="none" stroke="${p.col}" stroke-width="1.6" stroke-linejoin="round" opacity=".9"/>`;
  }
  // Cycle-start markers: for the overlay years, and for every member year of
  // a Fed cohort that is switched on.
  const marks=[];
  for(const y of fedYears()) marks.push([y,null]);
  for(const id of ["fedhike","fedcut"]) if(S.on.has(id)) for(const y of cohortYears(id)) marks.push([y,id]);
  const seen=new Set();
  for(const [y,only] of marks) for(const c of S.fed.cycles){
    if(only && c.kind!==(only==="fedhike"?"hike":"cut")) continue;
    const off=(Date.parse(c.date)-Date.UTC(y,0,1))/864e5;
    const x=offToX(off); if(x<i0||x>i1) continue;
    const key=c.date+"|"+y; if(seen.has(key)) continue; seen.add(key);
    const col=c.kind==="hike"?"#ef5350":"#26c6da", xx=X(x).toFixed(1);
    if(only){
      // A cohort can hold a dozen years: full-height labelled lines would bury
      // the curve. Each member gets a short tick on the bottom edge with its
      // two-digit year, staggered so neighbours do not overprint.
      const st=(seen.size%3)*11;
      g+=`<line x1=${xx} y1=${H-MB-16-st} x2=${xx} y2=${H-MB} stroke="${col}" stroke-width="1.4" opacity=".9"/>`;
      g+=`<text x=${xx} y=${H-MB-19-st} fill="${col}" font-size="9.5" text-anchor="middle">'${c.date.slice(2,4)}</text>`;
    } else {
      g+=`<line x1=${xx} y1=${MT} x2=${xx} y2=${H-MB} stroke="${col}" stroke-width="1.2" stroke-dasharray="6 4" opacity=".85"/>`;
      g+=`<text x=${(+xx+4).toFixed(1)} y=${MT+11} fill="${col}" font-size="10.5">${c.kind} cycle ${c.date} (${c.size_bp}bp)</text>`;
    }
  }
  return g;
}

function draw(){
  MR = S.fedOn && S.fed ? 46 : 14;
  const ss=series(), [i0,i1]=viewRange(), span=Math.max(1,i1-i0);
  let lo=Infinity, hi=-Infinity;
  for(const s of ss) for(let i=i0;i<=i1;i++){ const v=s.data[i];
    if(v!==null&&v!==undefined){ if(v<lo)lo=v; if(v>hi)hi=v; } }
  if(!isFinite(lo)){ lo=-10; hi=10; }
  if(hi===lo){ hi=lo+1; lo-=1; }

  const logOn = (S.scale==="log" && S.yaxis==="price" && lo>0);
  if(logOn){ const f=Math.pow(hi/lo,0.04); lo/=f; hi*=f; }
  else { const pad=(hi-lo)*0.08||1; lo-=pad; hi+=pad; }

  const X = i => ML + ((i-i0)/span)*(W-ML-MR);
  const L = Math.log10, lLo=logOn?L(lo):0, lHi=logOn?L(hi):0;
  const Y = v => logOn ? MT + (1-(L(v)-lLo)/(lHi-lLo))*(H-MT-MB)
                       : MT + (1-(v-lo)/(hi-lo))*(H-MT-MB);

  let g="", tk=[];
  if(logOn){
    for(let e=Math.floor(lLo); e<=Math.ceil(lHi); e++)
      for(const m of [1,2,5]){ const v=m*Math.pow(10,e); if(v>=lo&&v<=hi) tk.push(v); }
    if(tk.length<3){ tk=[]; for(let k=0;k<=5;k++) tk.push(Math.pow(10,lLo+(lHi-lLo)*k/5)); }
  } else {
    const st=niceStep((hi-lo)/6);
    for(let v=Math.ceil(lo/st)*st; v<=hi; v+=st) tk.push(v);
  }
  for(const v of tk){
    const y=Y(v).toFixed(1), zero = S.yaxis==="pct" && Math.abs(v)<1e-9;
    g+=`<line x1=${ML} y1=${y} x2=${W-MR} y2=${y} stroke="${zero?'#3d4452':'#232735'}" stroke-width="1"/>`;
    g+=`<text x=${ML-8} y=${(+y+4).toFixed(1)} fill="#787b86" font-size="11" text-anchor="end">${fmt(v)}</text>`;
  }
  // Month ticks. The wings reuse the same monthTicks offsets shifted by a whole
  // year, which is exact in calendar mode and uses the same median session
  // numbers in trading mode - no second table to keep in step.
  const pad=PAD(), w=domainW(), mt=S.data[S.align].monthTicks, ticks=[];
  mt.forEach((t,i)=>{
    ticks.push([pad+t, MON[i], false]);
    if(pad){
      if(pad-(w-t) >= 0) ticks.push([pad-(w-t), MON[i], true]);
      if(pad+w+t < fullW()) ticks.push([pad+w+t, MON[i], true]);
    }
  });
  for(const [t,lab,dim] of ticks){
    if(t<i0||t>i1) continue;
    const x=X(t).toFixed(1);
    g+=`<line x1=${x} y1=${MT} x2=${x} y2=${H-MB} stroke="#1f2430" stroke-width="1"/>`;
    g+=`<text x=${x} y=${H-MB+16} fill="${dim?'#4b4f5a':'#787b86'}" font-size="11" text-anchor="middle">${lab}</text>`;
  }
  // Mark where the focus year starts and ends, so the dashed wings are
  // unambiguous even when a curve runs flat across the boundary.
  if(pad) for(const b of [mainA(), mainB()]){
    if(b<i0||b>i1) continue;
    g+=`<line x1=${X(b).toFixed(1)} y1=${MT} x2=${X(b).toFixed(1)} y2=${H-MB} stroke="#39404f" stroke-width="1" stroke-dasharray="2 4"/>`;
  }
  const seg=(s,a,b)=>{ let d="",pen=false;
    for(let i=Math.max(a,i0);i<=Math.min(b,i1);i++){ const v=s.data[i];
      if(v===null||v===undefined){ pen=false; continue; }
      d += (pen?"L":"M")+X(i).toFixed(1)+" "+Y(v).toFixed(1)+" "; pen=true; }
    return d; };
  for(const s of ss){
    const lw = s.id==="actual"?2.1:1.5;
    // Wings overlap the first/last focus-year point by one index so the dashed
    // and solid parts join instead of leaving a gap at the boundary.
    if(pad){
      // Join the wings to where the solid line ACTUALLY starts and ends, not to
      // the nominal year boundary. A 253-session year inside a 254-slot domain
      // leaves its last slot empty, and anchoring the dash there would open a
      // hairline gap at the join.
      let a=mainA(), b=mainB();
      while(a<b && (s.data[a]===null||s.data[a]===undefined)) a++;
      while(b>a && (s.data[b]===null||s.data[b]===undefined)) b--;
      for(const d of [seg(s,0,a), seg(s,b,fullW()-1)]){
        if(d) g+=`<path d="${d}" fill="none" stroke="${s.colorRaw}" stroke-width="${lw}" stroke-linejoin="round" stroke-dasharray="5 4" opacity=".72"/>`;
      }
    }
    g+=`<path d="${seg(s,mainA(),mainB())}" fill="none" stroke="${s.colorRaw}" stroke-width="${lw}" stroke-linejoin="round"/>`;
  }
  g += fedLayer(X, i0, i1);
  if(S.hover!==null && S.hover>=i0 && S.hover<=i1){
    const x=X(S.hover).toFixed(1);
    g+=`<line x1=${x} y1=${MT} x2=${x} y2=${H-MB} stroke="#5d6270" stroke-width="1" stroke-dasharray="3 3"/>`;
    for(const s of ss){ const v=s.data[S.hover]; if(v===null||v===undefined) continue;
      g+=`<circle cx=${x} cy=${Y(v).toFixed(1)} r="3" fill="${s.colorRaw}"/>`; }
    // The date under the cursor, on the axis itself, so it can be read without
    // looking away to the note below the chart.
    const lab=axisLabel(S.hover), tw=lab.length*6.3+14;
    const px=Math.min(Math.max(+x-tw/2, ML), W-MR-tw);
    g+=`<rect x=${px.toFixed(1)} y=${H-MB+2} width=${tw.toFixed(1)} height="18" rx="3" fill="#2a2e39" stroke="#5d6270"/>`;
    g+=`<text x=${(px+tw/2).toFixed(1)} y=${H-MB+15} fill="#d1d4dc" font-size="11" text-anchor="middle">${lab}</text>`;
  }
  let lx=ML, leg="";
  for(const s of ss){
    const t = (s.id==="actual"||s.n===1) ? s.label : `${s.label} ×${s.n}`;
    leg+=`<rect x=${lx} y=${H-26} width="9" height="9" rx="2" fill="${s.colorRaw}"/>`;
    leg+=`<text x=${lx+14} y=${H-18} fill="#d1d4dc" font-size="11.5">${t}</text>`;
    lx += 26 + t.length*6.1;
    if(lx > W-120){ lx=ML; }
  }
  $("#chart").innerHTML = g+leg;
  drawBrush(ss);
  tooltip(ss);
  saveState();   // every change routes through draw(), so this is the one hook
}

function drawBrush(ss){
  const w=fullW();
  const ctx = ss.find(s=>s.id!=="actual") || ss[0];
  let g=`<rect x="0" y="0" width="${BW}" height="${BH}" fill="#151922"/>`;
  if(ctx){
    let lo=Infinity,hi=-Infinity;
    for(const v of ctx.data) if(v!==null&&v!==undefined){ if(v<lo)lo=v; if(v>hi)hi=v; }
    if(isFinite(lo)&&hi>lo){
      let d="",pen=false;
      ctx.data.forEach((v,i)=>{ if(v===null||v===undefined){pen=false;return;}
        const x=(i/(w-1))*BW, y=BM+(1-(v-lo)/(hi-lo))*(BH-2*BM);
        d+=(pen?"L":"M")+x.toFixed(1)+" "+y.toFixed(1)+" "; pen=true; });
      g+=`<path d="${d}" fill="none" stroke="${ctx.colorRaw}" stroke-width="1" opacity=".75"/>`;
    }
  }
  const xa=S.x0*BW, xb=S.x1*BW;
  g+=`<rect x="0" y="0" width="${xa.toFixed(1)}" height="${BH}" fill="#0d1017" opacity=".68"/>`;
  g+=`<rect x="${xb.toFixed(1)}" y="0" width="${(BW-xb).toFixed(1)}" height="${BH}" fill="#0d1017" opacity=".68"/>`;
  g+=`<rect x="${xa.toFixed(1)}" y="0" width="${(xb-xa).toFixed(1)}" height="${BH}" fill="#2196f3" opacity=".07"/>`;
  for(const x of [xa,xb]){
    g+=`<rect x="${(x-3).toFixed(1)}" y="0" width="6" height="${BH}" rx="2" fill="#5d6270"/>`;
    g+=`<line x1="${x.toFixed(1)}" y1="${BH/2-6}" x2="${x.toFixed(1)}" y2="${BH/2+6}" stroke="#131722" stroke-width="1"/>`;
  }
  $("#brush").innerHTML=g;
  const [i0,i1]=viewRange();
  $("#zoomLabel").textContent = (S.x0>0.001||S.x1<0.999)
    ? "Showing "+axisLabel(i0)+" – "+axisLabel(i1)
    : (PAD() ? "Full year plus 4 months either side · drag the strip to zoom"
             : "Full year · drag the strip to zoom");
}

function tooltip(ss){
  const el=$("#note"), [i0,i1]=viewRange();
  if(S.hover===null||S.hover<i0||S.hover>i1){
    el.innerHTML = S.data.alwaysOpen
      ? `<b>${S.data.name}</b> &middot; ${S.data.first} to ${S.data.last} &middot; trades every day, so both alignments are identical.`
      : `<b>${S.data.name}</b> &middot; ${S.data.first} to ${S.data.last} &middot; hover the chart for values.`;
    return;
  }
  const lbl = axisLabel(S.hover);
  const rows = ss.filter(s=>s.data[S.hover]!==null&&s.data[S.hover]!==undefined)
    .map(s=>`<tr><td style="padding:1px 12px 1px 0"><span class=sw style="display:inline-block;background:${s.colorRaw}"></span> ${s.label}</td>
      <td style="text-align:right;font-variant-numeric:tabular-nums">${fmt(s.data[S.hover])}</td>
      <td style="text-align:right;color:var(--dim);padding-left:10px">${s.years?s.years.length+"y":""}</td></tr>`).join("");
  el.innerHTML = `<b>${lbl}</b><table class=tt>${rows}</table>`;
}

function buildControls(){
  const pc=$("#periods"); pc.innerHTML="";
  for(const p of PERIODS){
    const n=periodYears(p.n).length;
    const l=document.createElement("label"); l.className="ck";
    l.innerHTML=`<input type=checkbox ${S.periods.has(p.n)?"checked":""} ${n<2?"disabled":""}>
      <span class=sw style="background:${p.color}"></span><span>${p.n}-year</span>
      <span style="margin-left:auto;color:var(--dim);font-size:11px">${n||"–"}</span>`;
    l.querySelector("input").onchange=e=>{
      e.target.checked ? S.periods.add(p.n) : S.periods.delete(p.n); draw(); };
    pc.appendChild(l);
  }
  const c=$("#cohorts"); c.innerHTML="";
  for(const co of COHORTS){
    if(co.id==="halving" && !S.data.alwaysOpen) continue;
    if((co.id==="fedhike"||co.id==="fedcut") && !S.fed) continue;
    const n=cohortYears(co.id).length;
    const l=document.createElement("label"); l.className="ck";
    l.innerHTML=`<input type=checkbox ${S.on.has(co.id)?"checked":""}>
      <span class=sw style="background:${co.color}"></span><span>${co.label}</span>
      <span style="margin-left:auto;color:var(--dim);font-size:11px">${n}</span>`;
    l.querySelector("input").onchange=e=>{
      e.target.checked ? S.on.add(co.id) : S.on.delete(co.id); draw(); };
    c.appendChild(l);
  }
  const y=$("#years"); y.innerHTML="";
  for(const yr of eligible()){
    const b=document.createElement("button");
    const r=yearRet(yr);
    b.textContent=yr;
    b.className=[r===null?"":(r>0?"up":"down"), S.custom.has(yr)?"on":""].filter(Boolean).join(" ");
    b.title = r===null ? yr : `${yr}: ${r>0?"+":""}${r.toFixed(1)}% on the year`;
    b.onclick=()=>{ S.custom.has(yr)?S.custom.delete(yr):S.custom.add(yr);
                    S.on.add("custom"); buildControls(); draw(); };
    y.appendChild(b);
  }
  y.insertAdjacentHTML("afterend", "");
  const cl=document.getElementById("chiplegend");
  if(cl) cl.innerHTML = `<i style="color:#26c6a6">&#9632; bull</i>`
    + `<i style="color:#ff7043">&#9632; bear</i>`
    + `<i style="color:#f06292">&#9632; selected</i>`;
  const ay=$("#anchorYear"), ys=eligible();
  ay.innerHTML = ys.map(v=>`<option value="${v}">${v}</option>`).join("");
  if(!S.anchorYear || !ys.includes(S.anchorYear)) S.anchorYear = ys[ys.length-1] || null;
  ay.value = S.anchorYear;
  ay.style.display = S.anchorMode==="fixed" ? "block" : "none";
  $("#alignWarn").style.display = S.data.alwaysOpen ? "block" : "none";
  $("#alignWarn").textContent = "This market never closes, so both alignments give the same curve.";
}

// A percentage path crosses zero, where a log axis is undefined. Disable the
// control and say why rather than ignoring the click.
function syncScale(){
  const px=S.yaxis==="price", ok=px && S.data && S.data.currentStart;
  $("#scale").querySelectorAll("button").forEach(b=>{
    b.disabled=!ok; b.style.opacity=ok?1:.4; b.style.cursor=ok?"pointer":"not-allowed"; });
  const warn=$("#scaleWarn");
  if(!px){
    warn.style.display="block";
    warn.textContent="Log needs a price axis – percent paths cross zero.";
    S.scale="linear";
    $("#scale").querySelectorAll("button").forEach(b=>b.classList.toggle("on",b.dataset.v==="linear"));
  } else if(!ok){
    warn.style.display="block";
    warn.textContent="No bars yet this year, so there is no price to project from.";
  } else warn.style.display="none";
}

async function loadSym(k){
  // Year selection SURVIVES an asset change. Picking 2017 and 2021 on gold and
  // then switching to copper used to wipe the choice, which made comparing the
  // same years across instruments a retyping exercise. Years the new asset does
  // not have simply go unused by cohortYears() and come back if you switch
  // back, so nothing is silently discarded either.
  S.sym=k; S.x0=0; S.x1=1; S.hover=null;
  S.data = await (await fetch("cycles/"+k+".json")).json();
  $("#sub").innerHTML=`${S.data.name} &middot; ${S.data[S.align].years.length} years of daily history
    (${S.data.first} &rarr; ${S.data.last}) &middot; every year rebased to 0% at its first bar`;
  buildControls(); syncScale(); draw();
}

$("#sym").innerHTML=SYMBOLS.map(s=>`<option value="${s.key}">${s.name}</option>`).join("");
$("#sym").onchange=e=>loadSym(e.target.value);
$("#anchorYear").onchange=e=>{ S.anchorYear=+e.target.value; buildControls(); draw(); };
for(const grp of ["align","stat","yaxis","scale","sampling","anchorMode"]){
  $("#"+grp).querySelectorAll("button").forEach(b=>b.onclick=()=>{
    if(b.disabled) return;
    $("#"+grp).querySelectorAll("button").forEach(x=>x.classList.remove("on"));
    b.classList.add("on"); S[grp]=b.dataset.v;
    if(grp==="align"){ S.x0=0; S.x1=1; }
    syncScale(); buildControls(); draw();
  });
}
$("#zoomReset").onclick=()=>{ S.x0=0; S.x1=1; draw(); };
$("#extToggle").onclick=()=>{
  S.ext=!S.ext; S.x0=0; S.x1=1; S.hover=null;
  $("#extToggle").textContent="Context months: "+(S.ext?"on":"off");
  try{ localStorage.setItem("cyc.ext", S.ext?"1":"0"); }catch(_){}
  draw();
};

const chart=$("#chart");
chart.addEventListener("mousemove",e=>{
  const r=chart.getBoundingClientRect(), px=(e.clientX-r.left)/r.width*W;
  const [i0,i1]=viewRange();
  S.hover=Math.round(i0+(px-ML)/(W-ML-MR)*(i1-i0)); draw();
});
chart.addEventListener("mouseleave",()=>{S.hover=null;draw();});

// Brush: drag a handle to resize, drag inside to pan, click outside to jump.
const brush=$("#brush");
let drag=null;
const bx = e => { const r=brush.getBoundingClientRect();
  return Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)); };
brush.addEventListener("pointerdown",e=>{
  const f=bx(e), near=0.012;
  if(Math.abs(f-S.x0)<near) drag={m:"a"};
  else if(Math.abs(f-S.x1)<near) drag={m:"b"};
  else if(f>S.x0&&f<S.x1) drag={m:"pan", f, x0:S.x0, x1:S.x1};
  else { const half=(S.x1-S.x0)/2; S.x0=Math.max(0,f-half); S.x1=Math.min(1,f+half); draw(); return; }
  brush.setPointerCapture(e.pointerId);
});
brush.addEventListener("pointermove",e=>{
  if(!drag) return;
  const f=bx(e), MINW=0.02;
  if(drag.m==="a") S.x0=Math.min(f,S.x1-MINW);
  else if(drag.m==="b") S.x1=Math.max(f,S.x0+MINW);
  else { const d=f-drag.f, wdt=drag.x1-drag.x0;
    S.x0=Math.max(0,Math.min(1-wdt,drag.x0+d)); S.x1=S.x0+wdt; }
  draw();
});
for(const ev of ["pointerup","pointercancel"])
  brush.addEventListener(ev,e=>{ drag=null;
    try{ brush.releasePointerCapture(e.pointerId); }catch(_){} });

// Keep the year selection across asset changes AND across reloads. Only the
// selection and the view toggle are stored - not the instrument, because
// landing on an asset you did not choose is more surprising than helpful.
function saveState(){
  try{ localStorage.setItem("cyc.sel", JSON.stringify({
    custom:[...S.custom], on:[...S.on], periods:[...S.periods],
    anchorYear:S.anchorYear, ext:S.ext, fedOn:S.fedOn})); }catch(_){}
}
function restoreState(){
  try{
    const r = JSON.parse(localStorage.getItem("cyc.sel")||"null");
    if(!r) return;
    if(Array.isArray(r.custom))  S.custom  = new Set(r.custom.map(Number));
    if(Array.isArray(r.on))      S.on      = new Set(r.on);
    if(Array.isArray(r.periods)) S.periods = new Set(r.periods.map(Number));
    if(typeof r.anchorYear==="number") S.anchorYear = r.anchorYear;
    if(typeof r.ext==="boolean")       S.ext = r.ext;
    if(typeof r.fedOn==="boolean")     S.fedOn = r.fedOn;
  }catch(_){}
}
restoreState();
fetch("cycles/FED.json").then(r=>r.ok?r.json():null).then(f=>{
  S.fed=f;
  const n=$("#fedNote");
  if(!f){ n.textContent="Fed data unavailable."; $("#fedOn").disabled=true; }
  else n.textContent=`${f.cycles.filter(c=>c.kind==="hike").length} hike and ${f.cycles.filter(c=>c.kind==="cut").length} cut cycles since 1982 · target to ${f.last}`;
  if(S.data){ buildControls(); draw(); }
}).catch(()=>{});
$("#fedOn").checked=S.fedOn;
$("#fedOn").onchange=e=>{ S.fedOn=e.target.checked; draw(); };
$("#extToggle").textContent = "Context months: "+(S.ext?"on":"off");
loadSym(S.sym);
</script>
"""


def main(keys):
    os.makedirs(os.path.join(OUT, "cycles"), exist_ok=True)
    meta = []
    for k in keys:
        name = longhist.SYMBOLS[k][0]
        df = longhist.load(k)
        if df is None or df.empty:
            print("  %-7s NO DATA - skipped" % k)
            continue
        payload = cycles.build(df, k, name)
        p = os.path.join(OUT, "cycles", "%s.json" % k)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        meta.append({"key": k, "name": name})
        print("  %-7s %5d bars  %s -> %s  %2d years  %3dkB"
              % (k, len(df), payload["first"], payload["last"],
                 len(payload["trading"]["years"]), os.path.getsize(p) // 1024))
    # Fed funds as a step function plus the derived cycle starts. Before the
    # target series begins (Sep 1982) the effective rate's monthly mean stands
    # in, so a 1974 or 1980 overlay still has a line.
    try:
        steps, last = fed.steps()
        fdoc = {"steps": steps, "cycles": fed.cycles(), "min_bp": fed.MIN_CYCLE_BP,
                "last": last}
        with open(os.path.join(OUT, "cycles", "FED.json"), "w", encoding="utf-8") as f:
            json.dump(fdoc, f, separators=(",", ":"))
        print("  FED      %d steps, %d cycle starts" % (len(steps), len(fdoc["cycles"])))
    except Exception as e:                       # the page works without it
        print("  FED      skipped:", str(e)[:80])
    html = PAGE.replace("__SYMBOLS__", json.dumps(meta))
    with open(os.path.join(OUT, "cycles.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote %s/cycles.html (%d instruments)" % (OUT, len(meta)))


if __name__ == "__main__":
    main(sys.argv[1:] or list(longhist.SYMBOLS))
