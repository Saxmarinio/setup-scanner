#!/usr/bin/env python3
"""Write docs/spaghetti.html from whatever build_spaghetti.py produced.

Two independent chart sections - crypto above, tradfi below - so the two asset
classes can be read side by side without switching context. They share no
state: window, board, measure and drill-down are per-section, because the
question "which crypto sector leads on 4H" has nothing to do with "which equity
sector leads YTD".

Kept separate from the builder so the page can be reworked without refetching
a thousand symbols.

  python src/spaghetti_page.py
"""
import json, os

OUT = "docs"

PAGE = r"""<!doctype html><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Relative Strength</title>
<style>
:root{--bg:#131722;--panel:#1a1e29;--line:#2a2e39;--txt:#d1d4dc;--dim:#787b86;--base:#eceff4}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--txt);font:14px/1.5 -apple-system,Segoe UI,sans-serif;margin:0;padding:18px 20px 60px}
a{color:#2196f3}
.top{display:flex;align-items:baseline;gap:14px;margin-bottom:4px}
h1{font-size:19px;margin:0;font-weight:600}
.lead{color:var(--dim);font-size:12px;margin-bottom:20px}
section{margin-bottom:26px}
.shead{display:flex;align-items:center;gap:10px;margin-bottom:9px}
.shead h2{font-size:12px;text-transform:uppercase;letter-spacing:.09em;color:var(--dim);margin:0;font-weight:600}
.shead .meta{font-size:11.5px;color:#5d6270;margin-left:auto}
.tabs{display:flex;gap:5px;flex-wrap:wrap;margin-bottom:8px}
.tabs button{background:var(--panel);color:var(--dim);border:1px solid var(--line);border-radius:4px;
  padding:6px 12px;font:inherit;font-size:12.5px;cursor:pointer;white-space:nowrap}
.tabs button:hover{border-color:#3d4452;color:var(--txt)}
.tabs button.on{background:#2a3142;border-color:#4a5468;color:#fff;font-weight:600}
.tabs button:focus-visible{outline:2px solid #2196f3;outline-offset:1px}
.bar{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-bottom:9px}
.grp{display:flex;align-items:center;gap:6px}
.grp>.lbl{font-size:10.5px;text-transform:uppercase;letter-spacing:.07em;color:#5d6270}
.seg{display:flex;border:1px solid var(--line);border-radius:4px;overflow:hidden}
.seg button{background:var(--bg);color:var(--dim);border:0;padding:5px 10px;font:inherit;font-size:12px;cursor:pointer}
.seg button.on{background:#2a3142;color:#fff;font-weight:600}
.seg button:focus-visible{outline:2px solid #2196f3;outline-offset:-2px}
.row{display:block}
.chartbox{width:100%}
svg.chart{width:100%;height:auto;display:block;background:var(--panel);border:1px solid var(--line);border-radius:4px}
svg.chart .pill{cursor:pointer}
svg.chart .pill:hover rect{stroke:#fff;stroke-width:1.2}
.side{width:100%;background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:12px 14px;margin-top:10px;display:none;max-height:330px;flex-direction:column}
.side.open{display:flex}
/* The table only appears once a line is picked. Reserving half the page for an
   empty panel squeezed the chart into a third of the width and stacked the
   labels into an unreadable pile - the chart is the product here. */
/* A 48-member basket would otherwise make the section a thousand pixels tall and
   push the whole TradFi chart off the screen. The table scrolls instead. */
.side .scroll{overflow:auto;flex:1;min-height:0}
.side h3{font-size:13px}
.side h3{font-size:13px;margin:0 0 2px;font-weight:600}
.side .meta{font-size:11px;color:var(--dim);margin-bottom:9px}
.side .hint{color:var(--dim);font-size:12px}
table{border-collapse:collapse;width:100%;font-size:11.5px}
thead th{position:sticky;top:0;background:var(--panel);z-index:1}
th{font-size:10px;text-transform:uppercase;letter-spacing:.05em;color:var(--dim);font-weight:600;
  text-align:right;padding:0 0 6px 6px;border-bottom:1px solid var(--line);cursor:pointer;white-space:nowrap}
th:first-child{text-align:left;padding-left:0}
th.sorted{color:#d1d4dc}
td{text-align:right;padding:4px 0 4px 6px;border-bottom:1px solid #20242e;white-space:nowrap;font-variant-numeric:tabular-nums}
td:first-child{text-align:left;padding-left:0;font-weight:600}
/* Parenthesised and muted = listed on Binance but not tradable on Pionex. */
td.nopx{color:var(--dim);font-weight:500;font-style:italic}
.pxnote{font-size:11px;color:var(--dim);margin-top:7px}
tr:hover td{background:#20242e}
.up{color:#26a69a}.dn{color:#ef5350}
.legend{display:flex;flex-wrap:wrap;gap:3px 9px;margin-top:8px}
.lg{display:flex;align-items:center;gap:5px;font-size:11.5px;cursor:pointer;padding:1px 5px;border-radius:3px;color:var(--dim)}
.lg:hover{background:#20242e;color:var(--txt)}
.lg.off{opacity:.3}
.lg i{width:9px;height:9px;border-radius:2px;display:block;flex:none}
.note{color:#5d6270;font-size:11.5px;margin-top:7px}
</style>

<div class=top><h1>Relative Strength</h1><a href="index.html">&larr; dashboard</a></div>
<div class=lead>Equal-weight baskets, every member rebased to 0% at the window start.
Click a label on the right of a chart to see what is inside that line.</div>

<section id=sec-crypto>
  <div class=shead><h2>Crypto</h2><span class=meta id=crypto-meta></span></div>
  <div class="tabs" id=crypto-boards></div>
  <div class=bar>
    <div class=grp><span class=lbl>Window</span><div class=seg id=crypto-win></div></div>
    <div class=grp><span class=lbl>Measure</span><div class=seg id=crypto-mode>
      <button data-v=abs class=on>Absolute %</button><button data-v=rel>vs baseline</button></div></div>
  </div>
  <div class=row>
    <div class=chartbox>
      <svg class=chart id=crypto-chart viewBox="0 0 1680 620" preserveAspectRatio="xMidYMid meet"></svg>
      <div class=legend id=crypto-legend></div>
      <div class=note id=crypto-note></div>
    </div>
    <div class=side id=crypto-panel></div>
  </div>
</section>

<section id=sec-tradfi>
  <div class=shead><h2>TradFi</h2><span class=meta id=tradfi-meta></span></div>
  <div class="tabs" id=tradfi-boards></div>
  <div class=bar>
    <div class=grp><span class=lbl>Window</span><div class=seg id=tradfi-win></div></div>
    <div class=grp><span class=lbl>Measure</span><div class=seg id=tradfi-mode>
      <button data-v=abs class=on>Absolute %</button><button data-v=rel>vs baseline</button></div></div>
  </div>
  <div class=row>
    <div class=chartbox>
      <svg class=chart id=tradfi-chart viewBox="0 0 1680 620" preserveAspectRatio="xMidYMid meet"></svg>
      <div class=legend id=tradfi-legend></div>
      <div class=note id=tradfi-note></div>
    </div>
    <div class=side id=tradfi-panel></div>
  </div>
</section>

<script>
const IDX = __INDEX__;
const SPANS = __SPANS__;
const COLORS = ["#b388ff","#9e9e9e","#ef5350","#26a69a","#ffb74d","#4dd0e1","#f06292",
                "#8bc34a","#7986cb","#ff7043","#4db6ac","#ba68c8","#aed581","#ffd54f"];
const COLS=[["sym","Symbol"],["price","Price"],["m15","15m"],["h4","4H"],["d1","Day"],
            ["d1abs","Day Δ"],["pct","Window"],["contrib","Contrib"]];
const W=1680,H=620,ML=58,MR=150,MT=16,MB=36;
const $ = s => document.querySelector(s);
function niceStep(r){ if(!(r>0)) return 1; const p=Math.pow(10,Math.floor(Math.log10(r))), x=r/p;
  return (x<=1?1:x<=2?2:x<=5?5:10)*p; }

// Each section owns its state entirely: the two charts answer different
// questions and must not drag each other's window or selection around.
function makeSection(kind){
  const boards = IDX.boards.filter(b=>b.kind===kind);
  const S = {kind, board:boards[0] && boards[0].id, win:null, mode:"abs",
             data:null, hidden:new Set(), pick:null, hover:null, sort:"contrib"};
  const el = n => $("#"+kind+"-"+n);
  const cur = () => S.data[S.win];
  const names = () => Object.keys(cur().lines).filter(k=>k!=="__baseline__").sort();
  const colorOf = k => k==="__baseline__" ? "#eceff4" : COLORS[names().indexOf(k)%COLORS.length];

  // "vs baseline" subtracts the benchmark's own path, so the benchmark becomes
  // a flat zero line and what is left is pure relative strength.
  function pathOf(k){
    const L=cur().lines, p=L[k].path;
    if(S.mode==="abs" || !L.__baseline__) return p;
    const b=L.__baseline__.path;
    return p.map((v,i)=> (v===null||v===undefined||b[i]===null||b[i]===undefined) ? null : v-b[i]);
  }
  function tlabel(sec){
    const d=new Date(sec*1000);
    // Intraday windows want clock times; anything a week or longer wants dates.
    return (S.win==="24H"||S.win==="7D")
      ? d.toLocaleTimeString([],{hour:"2-digit",minute:"2-digit"})
      : d.toLocaleDateString([],{day:"numeric",month:"short"});
  }

  // Full date for the hover readout: intraday windows need the clock time,
  // longer ones need the year that the axis ticks leave out.
  function hoverDate(sec){
    const d=new Date(sec*1000);
    const t=cur().t, intraday = t.length>1 && (t[t.length-1]-t[0])/(t.length-1) < 20*3600;
    if(intraday)
      return d.toLocaleDateString([],{weekday:"short",day:"numeric",month:"short"})+" "
           + d.toLocaleTimeString([],{hour:"2-digit",minute:"2-digit"});
    return d.toLocaleDateString([],{weekday:"short",day:"numeric",month:"short",year:"numeric"});
  }

  function draw(){
    const c=cur(), t=c.t, n=t.length;
    const series=names().filter(k=>!S.hidden.has(k))
      .map(k=>({k, label:k, raw:colorOf(k), data:pathOf(k)}));
    if(c.lines.__baseline__ && !S.hidden.has("__baseline__"))
      series.push({k:"__baseline__", label:c.baseline, raw:"#eceff4", data:pathOf("__baseline__")});
    let lo=Infinity, hi=-Infinity;
    for(const s of series) for(const v of s.data)
      if(v!==null&&v!==undefined){ if(v<lo)lo=v; if(v>hi)hi=v; }
    if(!isFinite(lo)){lo=-1;hi=1;}
    if(hi===lo){hi=lo+1;lo-=1;}
    const pad=(hi-lo)*0.07; lo-=pad; hi+=pad;
    const X=i=>ML+(i/Math.max(1,n-1))*(W-ML-MR), Y=v=>MT+(1-(v-lo)/(hi-lo))*(H-MT-MB);
    let g="";
    const step=niceStep((hi-lo)/6);
    for(let v=Math.ceil(lo/step)*step; v<=hi; v+=step){
      const y=Y(v).toFixed(1), zero=Math.abs(v)<1e-9;
      g+=`<line x1=${ML} y1=${y} x2=${W-MR} y2=${y} stroke="${zero?'#3d4452':'#232735'}" stroke-width="1"/>`;
      g+=`<text x=${ML-7} y=${(+y+4).toFixed(1)} fill="#787b86" font-size="11" text-anchor="end">${v.toFixed(1)}%</text>`;
    }
    const ticks=Math.min(8,n);
    for(let k=0;k<ticks;k++){
      const i=Math.round(k*(n-1)/(ticks-1||1)), x=X(i).toFixed(1);
      g+=`<line x1=${x} y1=${MT} x2=${x} y2=${H-MB} stroke="#1f2430" stroke-width="1"/>`;
      g+=`<text x=${x} y=${H-MB+15} fill="#787b86" font-size="10.5" text-anchor="middle">${tlabel(t[i])}</text>`;
    }
    for(const s of series){
      let d="",pen=false;
      s.data.forEach((v,i)=>{ if(v===null||v===undefined){pen=false;return;}
        d+=(pen?"L":"M")+X(i).toFixed(1)+" "+Y(v).toFixed(1)+" "; pen=true; });
      const sel=S.pick===s.k, base=s.k==="__baseline__";
      g+=`<path d="${d}" fill="none" stroke="${s.raw}" stroke-width="${sel?2.9:(base?2.1:1.4)}"
          opacity="${S.pick&&!sel?0.72:1}" stroke-linejoin="round"/>`;
    }
    // Right-edge labels are the hit target, not the lines: picking a 1.4px
    // stroke out of a dozen overlapping ones with a mouse is miserable.
    const ends=series.map(s=>{
      let v=null; for(let i=s.data.length-1;i>=0;i--)
        if(s.data[i]!==null&&s.data[i]!==undefined){v=s.data[i];break;}
      return {k:s.k, label:s.label, color:s.raw, v};
    }).filter(e=>e.v!==null).sort((a,b)=>b.v-a.v);
    let prev=-1e9;
    for(const e of ends){
      let y=Y(e.v); if(y-prev<17) y=prev+17; prev=y;
      const txt=`${e.label} ${e.v>=0?"+":""}${e.v.toFixed(2)}%`;
      const w=Math.min(MR-6, txt.length*6.0+11);
      const dim=S.pick&&S.pick!==e.k;
      g+=`<g class="pill" data-k="${e.k}"><title>Show the assets inside ${e.label}</title>`
       + `<rect x="${W-MR+4}" y="${(y-8).toFixed(1)}" width="${w}" height="17" rx="3"
            fill="${e.color}" opacity="${dim?0.6:0.95}"/>`
       + `<text x="${W-MR+9}" y="${(y+3.5).toFixed(1)}" font-size="11.5" fill="#10131a"
            font-weight="600" opacity="${dim?0.75:1}">${txt}</text></g>`;
    }
    if(S.hover!==null&&S.hover>=0&&S.hover<n){
      const x=+X(S.hover).toFixed(1);
      g+=`<line x1=${x} y1=${MT} x2=${x} y2=${H-MB} stroke="#5d6270" stroke-width="1" stroke-dasharray="3 3"/>`;
      // Every line's value at the cursor, best first, in a box beside it - and
      // the full date on the axis, so a reading never needs a guess at "when".
      const pts=series.map(s=>({s,v:s.data[S.hover]}))
        .filter(p=>p.v!==null&&p.v!==undefined).sort((a,b)=>b.v-a.v);
      for(const p of pts)
        g+=`<circle cx=${x} cy=${Y(p.v).toFixed(1)} r="3" fill="${p.s.raw}" stroke="#131722" stroke-width="1"/>`;
      if(pts.length){
        const rows=pts.slice(0,16), bw=Math.max(...rows.map(p=>p.s.label.length))*6.4+62, bh=rows.length*15+8;
        const bx = x+12+bw < W-MR ? x+12 : x-12-bw, by=MT+4;
        g+=`<rect x=${bx.toFixed(1)} y=${by} width=${bw.toFixed(1)} height=${bh} rx="4" fill="#1a1e29" stroke="#3d4452" opacity=".96"/>`;
        rows.forEach((p,j)=>{
          const yy=by+15+j*15, lab=p.s.k==="__baseline__"?p.s.label+" (base)":p.s.label;
          g+=`<rect x=${(bx+7).toFixed(1)} y=${yy-8} width="8" height="8" rx="2" fill="${p.s.raw}"/>`;
          g+=`<text x=${(bx+20).toFixed(1)} y=${yy} fill="#d1d4dc" font-size="11">${lab}</text>`;
          g+=`<text x=${(bx+bw-7).toFixed(1)} y=${yy} fill="${p.v>=0?'#26a69a':'#ef5350'}" font-size="11" text-anchor="end" font-variant-numeric="tabular-nums">${p.v>=0?"+":""}${p.v.toFixed(2)}%</text>`;
        });
        if(pts.length>rows.length)
          g+=`<text x=${(bx+7).toFixed(1)} y=${by+bh+12} fill="#787b86" font-size="10.5">+${pts.length-rows.length} more</text>`;
      }
      const lab=hoverDate(t[S.hover]), tw=lab.length*6.4+16;
      const px=Math.min(Math.max(x-tw/2, ML), W-MR-tw);
      g+=`<rect x=${px.toFixed(1)} y=${H-MB+2} width=${tw.toFixed(1)} height="18" rx="3" fill="#2a2e39" stroke="#5d6270"/>`;
      g+=`<text x=${(px+tw/2).toFixed(1)} y=${H-MB+15} fill="#d1d4dc" font-size="11" text-anchor="middle">${lab}</text>`;
    }
    el("chart").innerHTML=g;
    el("chart").querySelectorAll("g.pill").forEach(p=>p.onclick=()=>{
      S.pick = S.pick===p.dataset.k ? null : p.dataset.k; render(); });
    legend();
    el("note").textContent = S.pick
      ? "Showing " + S.pick + ". Click its label again to clear."
      : "Click a label on the right of the chart to see its assets.";
  }

  function legend(){
    const c=cur(), e=el("legend"); e.innerHTML="";
    const mk=(k,label,color)=>{
      const d=document.createElement("div");
      d.className="lg"+(S.hidden.has(k)?" off":"");
      d.title="Show or hide this line";
      d.innerHTML=`<i style="background:${color}"></i><span>${label}</span>`;
      d.onclick=()=>{ S.hidden.has(k)?S.hidden.delete(k):S.hidden.add(k);
        if(S.pick===k) S.pick=null; render(); };
      e.appendChild(d);
    };
    names().forEach(k=>mk(k, `${k} (${c.lines[k].n})`, colorOf(k)));
    if(c.lines.__baseline__) mk("__baseline__", c.baseline+" (baseline)", "#eceff4");
  }

  // How much of a basket you can actually act on. A sector that is leading on
  // names you cannot buy is a different piece of information from one that is
  // leading on names you can.
  function pxmeta(rows){
    const known = rows.filter(r=>r.px!==undefined);
    if(!known.length) return "";
    const n = known.filter(r=>r.px).length;
    return ` &middot; <b>${n}/${known.length}</b> on Pionex`;
  }
  function panel(){
    const e=el("panel"), c=cur();
    if(!S.pick || !c.members[S.pick]){ e.className="side"; e.innerHTML=""; return; }
    e.className="side open";
    const rows=[...c.members[S.pick]], k=S.sort;
    rows.sort((a,b)=> k==="sym" ? String(a.sym).localeCompare(b.sym)
                                : ((b[k]??-1e9)-(a[k]??-1e9)));
    const f=(v,suf="%")=> v===null||v===undefined ? "<span style='color:#4a505e'>&ndash;</span>"
      : `<span class="${v>=0?'up':'dn'}">${v>=0?"+":""}${v.toFixed(2)}${suf}</span>`;
    const px=v=> v===null||v===undefined ? "&ndash;"
      : (Math.abs(v)>=1000? v.toLocaleString(undefined,{maximumFractionDigits:0})
        : Math.abs(v)>=1? v.toFixed(3) : v.toPrecision(4));
    e.innerHTML=`<h3>${S.pick}</h3>
      <div class=meta>${rows.length} members &middot; equal weight &middot; ${SPANS[S.win]||S.win}${pxmeta(rows)}</div>
      <div class=scroll><table><thead><tr>`
      + COLS.map(([k2,l])=>`<th data-k="${k2}" class="${k===k2?'sorted':''}">${l}</th>`).join("")
      + `</tr></thead><tbody>`
      + rows.map(r=>`<tr><td class="${r.px===false?'nopx':''}" ${r.px===false?'title="Not listed on Pionex"':''}>${r.px===false?"("+r.sym+")":r.sym}${r.name?` <span style="color:#787b86">${r.name}</span>`:""}</td><td>${px(r.price)}</td><td>${f(r.m15)}</td>
          <td>${f(r.h4)}</td><td>${f(r.d1)}</td>
          <td>${r.d1abs===null||r.d1abs===undefined?"&ndash;":px(r.d1abs)}</td>
          <td>${f(r.pct)}</td><td>${f(r.contrib,"pp")}</td></tr>`).join("")
      + `</tbody></table></div>`
      + (rows.some(r=>r.px===false)
          ? "<div class=pxnote>(Parenthesised) = listed on Binance but not tradable on Pionex. "
            + "Kept in the basket so the composite stays honest.</div>" : "");
    e.querySelectorAll("th").forEach(th=>th.onclick=()=>{ S.sort=th.dataset.k; panel(); });
  }

  function leader(){
    const L=cur().lines;
    let best=null, bv=-Infinity;
    for(const k of names()){
      const p=L[k].path;
      for(let i=p.length-1;i>=0;i--)
        if(p[i]!==null&&p[i]!==undefined){ if(p[i]>bv){bv=p[i];best=k;} break; }
    }
    return best;
  }
  function render(){
    el("meta").innerHTML = `${SPANS[S.win]||S.win} &middot; baseline <b>${cur().baseline}</b>`;
    draw(); panel();
  }
  function windows(){
    const e=el("win"); e.innerHTML="";
    for(const w of Object.keys(S.data)){
      const b=document.createElement("button");
      b.textContent=w; b.className = w===S.win?"on":""; b.title=SPANS[w]||w;
      b.onclick=()=>{ S.win=w; S.pick=leader(); windows(); render(); };
      e.appendChild(b);
    }
  }
  function tabs(){
    const e=el("boards"); e.innerHTML="";
    for(const b of boards){
      const btn=document.createElement("button");
      btn.textContent=b.title; btn.className = b.id===S.board?"on":"";
      btn.onclick=()=>load(b.id);
      e.appendChild(btn);
    }
  }
  async function load(id){
    S.board=id; S.pick=null; S.hidden.clear();
    // Cache-bust on the build stamp. Without it a browser keeps serving the
    // previous build's JSON after a rebuild - which is exactly how a "the page
    // did not change" bug happens on GitHub Pages.
    const v = encodeURIComponent(IDX.built || "");
    S.data = await (await fetch("spaghetti/"+id+".json?v="+v)).json();
    const ws=Object.keys(S.data);
    // Default to the SHORTEST window. The board exists to answer "what is
    // leading right now"; opening on a 90-day view made the numbers look
    // inexplicably large for an intraday question.
    if(!ws.includes(S.win)) S.win = ws[0];
    // Open on the leading line's members, the way the reference board does:
    // "AI is leading, and AKT and FET are leading AI" is one glance, not two
    // clicks. The panel sits below the chart so this costs no chart width.
    S.pick = leader();
    tabs(); windows(); render();
  }
  el("mode").querySelectorAll("button").forEach(b=>b.onclick=()=>{
    el("mode").querySelectorAll("button").forEach(x=>x.classList.remove("on"));
    b.classList.add("on"); S.mode=b.dataset.v; render(); });
  const ch=el("chart");
  ch.addEventListener("mousemove",ev=>{
    const r=ch.getBoundingClientRect(), x=(ev.clientX-r.left)/r.width*W;
    S.hover=Math.round((x-ML)/(W-ML-MR)*(cur().t.length-1)); draw(); });
  ch.addEventListener("mouseleave",()=>{S.hover=null;draw();});
  if(!boards.length){ $("#sec-"+kind).style.display="none"; return; }
  load(S.board);
}
makeSection("crypto");
makeSection("tradfi");
</script>
"""


def _spans():
    """Human text for each window, from the same config the builder used so the
    two can never drift apart."""
    import yaml
    cfg = yaml.safe_load(open(os.path.join("config", "sectors.yaml"), encoding="utf-8"))
    out = {}
    for group in cfg["windows"].values():
        for name, w in group.items():
            if w["span_days"] == 0:
                out[name] = "%s bars, year to date" % w["tf"]
            elif w["span_days"] >= 365:
                out[name] = "%s bars, last %.0f years" % (w["tf"], w["span_days"] / 365.0)
            elif w["span_days"] == 1:
                out[name] = "%s bars, last 24 hours" % w["tf"]
            else:
                out[name] = "%s bars, last %d days" % (w["tf"], w["span_days"])
    return out


def main():
    idx = json.load(open(os.path.join(OUT, "spaghetti", "index.json"), encoding="utf-8"))
    html = (PAGE.replace("__INDEX__", json.dumps(idx))
                .replace("__SPANS__", json.dumps(_spans())))
    with open(os.path.join(OUT, "spaghetti.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote %s/spaghetti.html (%d boards)" % (OUT, len(idx["boards"])))


if __name__ == "__main__":
    main()
