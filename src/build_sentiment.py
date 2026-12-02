#!/usr/bin/env python3
"""Build the Sentiment page: docs/sentiment.html + docs/sentiment/data.json.

Nightly. Fetches every feed in sentiment.feeds (each in isolation - a dead
endpoint falls back to its cache and is marked stale on the page), builds the
daily feature frame with causal percentiles, tags the current cycle regime,
and writes a static page that draws everything in the browser.

The evidence table is a separate file (docs/sentiment/evidence.json) written
by the monthly re-score, src/sentiment/score.py. If it does not exist yet, the
spec's own section-1 results are written as the baseline, so the page always
carries its justification.

  python src/build_sentiment.py
  python src/build_sentiment.py --offline     # rebuild from cache, no fetching
"""
import argparse, json, math, os, sys, time
import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sentiment import feeds, features, regime, baseline_evidence

OUT = "docs"
START = pd.Timestamp("2018-01-01")
BTC_BAND = (57, 68)        # CF Trading's published BTC daily-cycle window
# How old a feed's newest row may be before the page calls it stale. Weekly
# CFTC and weekday FRED series legitimately lag; monthly macro lags a lot.
STALE_DAYS = {"cftc_btc": 12, "cftc_copper": 12, "vix": 5, "hy": 5, "copper_gold": 5,
              "psavert": 75, "umcsent": 75, "rsafs": 75, "funding": 4, "gdelt": 4,
              "cftc_sp500": 12, "nfci": 12, "etf_btc": 5, "etf_eth": 5,
              # AAII is weekly and its download is often blocked, so two weeks
              # is normal. NAAIM went subscription-only in Aug 2026: the free
              # series cannot advance, so it is permanently - and correctly -
              # reported stale until data_import/NAAIM.csv supplies more.
              "aaii": 16, "naaim": 10}


def run_feeds(offline=False):
    raw, status = {}, {}
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    for name, fn, essential in feeds.FEEDS:
        t0, err = time.time(), None
        df = None
        if not offline:
            try:
                df = fn()
            except Exception as e:
                err = str(e)[:160]
        if df is None:
            df = feeds.load(name)
        raw[name] = df
        last = None if df is None or df.empty else pd.to_datetime(df["date"]).max()
        age = None if last is None else int((today - last).days)
        stale = age is None or age > STALE_DAYS.get(name, 3)
        status[name] = {"ok": (not offline) and err is None and df is not None, "error": err,
                        "last": None if last is None else str(last.date()),
                        "age": age, "stale": bool(stale), "essential": essential,
                        "rows": 0 if df is None else int(len(df)),
                        "secs": round(time.time() - t0, 1)}
        print("  %-16s %-5s last %s  %s" % (name, "ok" if err is None else "CACHE" if df is not None else "FAIL",
                                             status[name]["last"], err or ""), flush=True)
    return raw, status


def _r(v, nd):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    return round(float(v), nd)


def _sig(v, n=4):
    """Round to n significant figures - ratios near 1 and USD in billions in one rule."""
    if v is None or not np.isfinite(v):
        return None
    if v == 0:
        return 0.0
    return float(f"{v:.{n}g}")


def payload(F, raw, status, cur, T, manual, monthly):
    G = F.loc[F.index >= START]
    dates = [d.strftime("%Y-%m-%d") for d in G.index]
    series = {}
    for k in features.KEYS:
        m = features.META[k]
        series[k] = {"label": m["label"], "tier": m["tier"], "unit": m["unit"],
                     "how": m["how"], "tag": m["tag"],
                     "raw": [_sig(v) for v in G[k].to_numpy(float)],
                     "pct": [_r(v, 1) for v in G[k + "_pct"].to_numpy(float)]}
    fs = G["fund_src"] if "fund_src" in G else None
    okx_from = None
    if fs is not None:
        o = fs[fs == "okx"]
        okx_from = None if o.empty else str(o.index.min().date())
    return {
        "asof": dates[-1] if dates else None,
        "built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "dates": dates,
        "close": [_sig(v, 6) for v in G["close"].to_numpy(float)],
        "ret30_pct": [_r(v, 1) for v in G["ret30_pct"].to_numpy(float)],
        "series": series,
        "dcls": [{"date": str(r.date.date()), "low": _sig(r.low, 6),
                  "lower_low": r.lower_low} for r in T.itertuples()] if T is not None else [],
        "regime": cur,
        "feeds": status,
        "okx_funding_from": okx_from,
        "manual": manual,
        "monthly": {k: {"dates": [d.strftime("%Y-%m-%d") for d in s.index],
                        "v": [_r(v, 2) for v in s.to_numpy(float)]} for k, s in monthly.items()},
    }


def load_manual():
    p = os.path.join("config", "sentiment_manual.yaml")
    if not os.path.exists(p):
        return []
    y = yaml.safe_load(open(p, encoding="utf-8")) or {}
    out = []
    for e in y.get("entries") or []:
        try:
            out.append({"date": str(pd.Timestamp(str(e["date"])).date()),
                        "kind": str(e.get("kind", "other")), "value": e.get("value"),
                        "note": str(e.get("note", ""))})
        except Exception:
            continue
    return out


PAGE = r"""<!doctype html>
<html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Crowd Sentiment</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<style>
:root{--bg:#131722;--panel:#1a1e29;--line:#2a2e39;--txt:#d1d4dc;--dim:#787b86;
      --lo:#42a5f5;--hi:#ffa726;--ll:#ef5350;--hl:#26a69a;--tier1:#26a69a;--tier2:#ff9800;--tier3:#7986cb;--tier4:#9e9e9e;--tier5:#4db6ac;--tier6:#b39ddb}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--txt);font:14px/1.5 -apple-system,Segoe UI,sans-serif;margin:0;padding:20px 24px 60px}
.page{max-width:1280px;margin:0 auto}
a{color:#4c9eeb}
h1{font-size:22px;font-weight:600;margin:0}
.top{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap}
.sub{color:var(--dim);font-size:12px;margin:2px 0 16px}
.regime{border:1px solid var(--line);border-left:4px solid var(--dim);background:var(--panel);
        border-radius:4px;padding:12px 16px;margin-bottom:14px;display:flex;gap:28px;flex-wrap:wrap;align-items:center}
.regime.ll{border-left-color:var(--ll)} .regime.hl{border-left-color:var(--hl)}
.regime .big{font-size:18px;font-weight:600}
.regime .k{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.07em}
.regime .note{color:var(--dim);font-size:12.5px;max-width:520px}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(205px,1fr));gap:10px;margin-bottom:18px}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:10px 12px 8px;position:relative}
.tile .rail{position:absolute;left:0;top:0;bottom:0;width:3px;border-radius:4px 0 0 4px}
.tile .lab{font-size:11.5px;color:var(--dim);line-height:1.3;min-height:30px}
.tile .row{display:flex;align-items:baseline;justify-content:space-between;margin-top:2px}
.tile .pct{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
.tile .pct small{font-size:12px;color:var(--dim);font-weight:400;margin-left:2px}
.tile .raw{font-size:12px;color:var(--dim);font-variant-numeric:tabular-nums}
.tile.lo .pct{color:var(--lo)} .tile.hi .pct{color:var(--hi)}
.tile .tag{font-size:10.5px;margin-top:4px;color:var(--dim)}
.tile .stale{color:#ef5350;font-size:10.5px}
.ctrl{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:6px 0 10px;font-size:12px;color:var(--dim)}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:3px;overflow:hidden}
.seg button{background:var(--bg);color:var(--dim);border:0;padding:5px 11px;font:inherit;cursor:pointer}
.seg button.on{background:#2a2e39;color:var(--txt)}
section{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:12px 14px 6px;margin-bottom:14px}
section h2{font-size:14px;margin:0;font-weight:600;display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}
section h2 .t{font-size:10.5px;font-weight:600;letter-spacing:.07em;text-transform:uppercase;padding:2px 7px;border-radius:3px;color:#131722}
section .desc{color:var(--dim);font-size:12.5px;margin:4px 0 2px;max-width:980px}
.plot{width:100%}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--dim);font-weight:500;font-size:11.5px}
td:first-child,th:first-child{text-align:left}
td.sig{color:#26c6a6} td.ns{color:var(--dim)}
.verdict{font-size:11px;padding:1px 6px;border-radius:3px;border:1px solid var(--line)}
.v-beyond{color:#26c6a6;border-color:#26c6a6} .v-echo{color:#ff9800;border-color:#ff9800} .v-none{color:var(--dim)} .v-un{color:#9e9e9e}
.scroll{overflow-x:auto}
.notes{color:var(--dim);font-size:12.5px} .notes li{margin:3px 0}
.alert{background:#3b2a14;border:1px solid #ff9800;color:#ffcc80;border-radius:4px;padding:8px 12px;font-size:12.5px;margin:8px 0}
.legend{font-size:11.5px;color:var(--dim)} .legend i{font-style:normal;margin-right:12px}
.sig{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:14px 16px;margin-bottom:14px}
.sig .head{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;margin-bottom:10px}
.sig .count{font-size:22px;font-weight:700}
.sig .count.live{color:#ffb74d}
.sig .cav{color:var(--dim);font-size:12px;max-width:760px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:10px}
.card{border:1px solid var(--line);border-radius:4px;padding:10px 12px;background:#161a24;opacity:.55}
.card.on{opacity:1;border-color:#ffa726;background:linear-gradient(180deg,rgba(255,167,38,.13),rgba(255,167,38,.03));box-shadow:0 0 0 1px rgba(255,167,38,.25) inset}
.card.held{opacity:.85;border-style:dashed;border-color:#8d6e3a}
.card .t{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.card .n{font-weight:600;font-size:13.5px}
.card .st{font-size:10.5px;font-weight:700;letter-spacing:.06em;padding:1px 6px;border-radius:3px;background:#2a2e39;color:var(--dim)}
.card.on .st{background:#ffa726;color:#131722}
.card .g{font-size:10.5px;margin-top:2px}
.card .b{font-size:12px;color:var(--txt);margin-top:6px;line-height:1.45}
.card .b .dim{color:var(--dim)}
.ep{margin-top:12px}
.ep table td,.ep table th{padding:3px 8px}
@media (max-width:640px){body{padding:14px 12px 40px}.tile .pct{font-size:20px}}
</style></head><body><div class=page>

<div class=top><h1>Crowd Sentiment</h1><a href="index.html">&larr; dashboard</a></div>
<div class=sub id=sub>loading&hellip;</div>

<div class=sig id=signals></div>

<div class=regime id=regime></div>

<div class=legend style="margin:-4px 0 8px">Percentile vs the trailing 365 days (causal &mdash; never the full history). 50 = a typical day.
  <i style="color:var(--lo)">&#9632; &le;10th</i><i style="color:var(--hi)">&#9632; &ge;90th</i></div>
<div class=tiles id=tiles></div>

<div class=ctrl>
  <span>View</span>
  <div class=seg id=view><button data-v=both class=on>Raw + percentile</button><button data-v=pct>Percentile</button><button data-v=raw>Raw</button></div>
  <span>Range</span>
  <div class=seg id=range><button data-v=365>1y</button><button data-v=730 class=on>2y</button><button data-v=metrics>Since L/S data</button><button data-v=all>All</button></div>
  <span class=legend><i style="color:var(--ll)">&#9474; lower-low DCL</i><i style="color:var(--hl)">&#9474; higher-low DCL</i></span>
</div>

<section><h2><span class=t style="background:var(--tier1)">Tier 1</span>Tested positioning signals</h2>
<div class=desc>The two series that survive removing price. At BTC daily cycle lows the Binance crowd is crowded <b>long</b> &mdash; buying the dip &mdash; around the 80th percentile, and that holds after the 30-day price move is regressed out. Attention rises into lows beyond what price explains.</div>
<div class=plot id=t1></div></section>

<section><h2><span class=t style="background:var(--tier2)">Tier 2</span>Price-echo gauges</h2>
<div class=desc id=t2desc>These look strong at lows only because price is low there. Once the price component is removed, nothing is left: Fear &amp; Greed and the open-interest change carry no information beyond price at DCLs.</div>
<div class=plot id=t2></div></section>

<section><h2><span class=t style="background:var(--tier3)">Tier 3</span>Flow &amp; positioning context</h2>
<div class=desc id=t3desc>No measurable edge at BTC daily-cycle scale. Shown for context, not as signals.</div>
<div class=plot id=t3></div></section>

<section><h2><span class=t style="background:var(--tier4)">Tier 4</span>Cross-asset &amp; macro</h2>
<div class=desc>No measurable edge at daily-cycle scale. Macro context only.</div>
<div class=plot id=t4></div>
<div class=desc style="margin-top:10px"><b>Say vs do</b> &mdash; monthly. Consumer sentiment (what people say) against retail sales growth (what they do) and the saving rate. Untested: monthly prints are far too coarse for a 57&ndash;68-day cycle.</div>
<div class=plot id=t4m></div></section>

<section><h2><span class=t style="background:var(--tier5)">Tier 5</span>Spot ETF flows</h2>
<div class=desc>Net creations and redemptions across the US spot bitcoin and ether ETFs, as a rolling
5-day sum, from <a href="https://farside.co.uk/btc/">farside.co.uk</a>. A redemption is negative, so
the <b>bottom</b> decile is the capitulation tail &mdash; allocators handing stock back. The series
begin in January 2024 (BTC) and July 2024 (ETH), which is far too short a record to test against the
cycle-low history, so both are marked untested until the monthly re-score has enough lows to speak.
A day with no published flow is treated as a day of no flow, not a missing reading.</div>
<div class=plot id=t5></div></section>

<section><h2><span class=t style="background:var(--tier6)">Tier 6</span>Investor surveys &amp; equity positioning</h2>
<div class=desc>What investors <i>say</i> (AAII), what managers <i>hold</i> (NAAIM, and the CFTC's
S&amp;P 500 report) and the conditions they face (Chicago Fed NFCI). These are equity-market gauges,
not crypto ones: they are here because risk appetite is shared across markets, not because anything
yet shows they time BTC daily cycle lows. All untested.</div>
<div class=plot id=t6></div>
<div class=desc style="margin-top:10px" id=t6note></div></section>

<section><h2>Evidence<span class=legend id=evsrc></span></h2>
<div id=crossed></div>
<div class=scroll><table id=ev></table></div>
<div class=desc style="margin-top:8px">
<b>Method.</b> Percentile at each DCL, tested against a circular-shift null: the whole set of lows is shifted by one random offset, spacing preserved, 2,000 draws. <b>Beyond price</b> = the series' percentile regressed on the 30-day-return percentile; the mean residual at DCLs is what it says that price does not. <b>Extremes</b> = &le;10th or &ge;90th percentile, fixed in advance, never swept. Lift = P(within &plusmn;7 days of a DCL | extreme) / base rate; recall = share of DCLs with an extreme day within &plusmn;7 days.
</div>
<ul class=notes>
<li><b>Fear only shows at lower-low lows.</b> At higher lows in uptrends sentiment sits near neutral, so "wait for extreme fear" misses the bull-market lows &mdash; the same right-translation trap as oversold filters.</li>
<li><b>Greed and attention extremes lean towards continuation</b> over 30 days, not reversal (weak, p 0.06&ndash;0.11). Nothing supports contrarian selling at extreme greed.</li>
<li><b>No composite score.</b> The evidence supports two independent series; any weighting would be in-sample fitting.</li>
<li><b>Caveats.</b> 22&ndash;29 events in one 4.5-year window containing one bear-to-bull transition; one pre-set threshold; L/S ratios only from Dec 2021. The L/S finding could be partly mechanical (Binance's retail-account mix) &mdash; re-check as new DCLs print.</li>
</ul></section>

<section><h2>Feeds</h2><div class=scroll><table id=feeds></table></div>
<div class=desc id=feednote></div></section>

</div>
<script>
const $=s=>document.querySelector(s);
const TIERS={1:["global_ls","tt_acct_ls","wiki"],2:["fng","oi30"],
             3:["fund7","tt_pos_ls","taker7","cbprem7","stable30","cme_lev","cme_am"],
             4:["cu_spec","cugo_z","vix","hy","gdelt14"],
             5:["etf5","etfeth5"],
             6:["aaii_spread","aaii_bbr","naaim","sp_am","sp_lev","nfci"]};
const COL={global_ls:"#26c6a6",tt_acct_ls:"#80cbc4",wiki:"#ce93d8",fng:"#ffb74d",oi30:"#ff8a65",
  fund7:"#9fa8da",tt_pos_ls:"#80deea",taker7:"#a5d6a7",cbprem7:"#90caf9",stable30:"#c5e1a5",
  cme_lev:"#f48fb1",cme_am:"#b39ddb",cu_spec:"#bcaaa4",cugo_z:"#ffcc80",vix:"#ef9a9a",hy:"#e6ee9c",gdelt14:"#b0bec5",
  etf5:"#4db6ac",etfeth5:"#9fa8da",aaii_spread:"#ffb74d",aaii_bbr:"#ffcc80",naaim:"#ce93d8",
  sp_am:"#90caf9",sp_lev:"#f48fb1",nfci:"#e6ee9c"};
const FEEDOF={global_ls:"binance_metrics",tt_acct_ls:"binance_metrics",tt_pos_ls:"binance_metrics",
  taker7:"binance_metrics",oi30:"binance_metrics",wiki:"wikipedia",fng:"fear_greed",fund7:"funding",
  cbprem7:"coinbase",stable30:"stablecoins",cme_lev:"cftc_btc",cme_am:"cftc_btc",cu_spec:"cftc_copper",
  cugo_z:"copper_gold",vix:"vix",hy:"hy",gdelt14:"gdelt",
  etf5:"etf_btc",etfeth5:"etf_eth",aaii_spread:"aaii",aaii_bbr:"aaii",naaim:"naaim",
  sp_am:"cftc_sp500",sp_lev:"cftc_sp500",nfci:"nfci"};
let D,E,EV={},VIEW="both",RANGE="730";
const figs=[];

function fmtRaw(k,v){
  if(v===null||v===undefined) return "–";
  const u=D.series[k].unit;
  if(u==="%"||u==="% p.a."||u==="% OI") return (v>=0?"+":"")+v.toFixed(Math.abs(v)<10?2:1)+(u==="% OI"?"% OI":"%");
  if(u==="share") return (v*100).toFixed(3)+"%";
  if(u==="$m") return (v>=0?"+$":"-$")+Math.abs(v).toLocaleString(undefined,{maximumFractionDigits:0})+"m";
  if(u==="pts") return (v>=0?"+":"")+v.toFixed(1)+" pts";
  if(u==="x median") return v.toFixed(2)+"×";
  if(u==="z") return (v>=0?"+":"")+v.toFixed(2);
  return Math.abs(v)>=100? v.toFixed(0) : v.toFixed(2);
}
const lastIdx=a=>{for(let i=a.length-1;i>=0;i--) if(a[i]!==null&&a[i]!==undefined) return i; return -1;};
const band=p=>p===null||p===undefined?"":p<=10?"lo":p>=90?"hi":"";

// The verdict comes from the evidence file, not a hard-coded label, so a
// monthly re-score that moves a series across p=0.05 relabels its panel.
function verdict(k){
  const r=EV[k];
  if(!r||r.p===undefined) return ["untested","v-un"];
  if(r.p>=0.05) return ["no DCL edge","v-none"];
  if(r.resid_p!==undefined && r.resid_p<0.05) return ["tested: beyond price","v-beyond"];
  if(r.resid_p!==undefined) return ["price-echo","v-echo"];
  return ["DCL edge, price test pending","v-un"];
}

function spark(arr){
  const n=60, a=arr.slice(-n), w=180, h=26;
  let d="",pen=false;
  a.forEach((v,i)=>{ if(v===null){pen=false;return;}
    const x=(i/(n-1))*w, y=h-(v/100)*h; d+=(pen?"L":"M")+x.toFixed(1)+" "+y.toFixed(1)+" "; pen=true;});
  const g=y=>(h-(y/100)*h).toFixed(1);
  // Attributes MUST be quoted here: an unquoted value swallows the "/" of
  // "/>", the <line> never closes, and the path becomes its invisible child.
  return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" style="width:100%;height:26px;display:block;margin-top:4px">
    <line x1="0" x2="${w}" y1="${g(90)}" y2="${g(90)}" stroke="#4a3f28" stroke-width="1" vector-effect="non-scaling-stroke"/>
    <line x1="0" x2="${w}" y1="${g(10)}" y2="${g(10)}" stroke="#223a55" stroke-width="1" vector-effect="non-scaling-stroke"/>
    <path d="${d}" fill="none" stroke="#9aa0ac" stroke-width="1.3" vector-effect="non-scaling-stroke"/></svg>`;
}

function tiles(){
  const keys=[...TIERS[1],...TIERS[2]];
  let h="";
  const pi=lastIdx(D.close);
  h+=`<div class=tile><div class=rail style="background:#5d6270"></div><div class=lab>BTC price &middot; 30d return pct</div>
      <div class=row><div class=pct>${D.ret30_pct[pi]===null?"–":D.ret30_pct[pi].toFixed(0)}<small>pct</small></div>
      <div class=raw>$${Math.round(D.close[pi]).toLocaleString()}</div></div>${spark(D.ret30_pct)}
      <div class=tag>the baseline everything else is tested against</div></div>`;
  for(const k of keys){
    const s=D.series[k], i=lastIdx(s.pct), p=i<0?null:s.pct[i], f=D.feeds[FEEDOF[k]]||{};
    const [vt,vc]=verdict(k);
    const sg=SIGNALS.find(x=>x.key===k), st=sg&&sigState(sg), lit=!!(st&&st.on);
    h+=`<div class="tile ${band(p)}" style="${lit?"border-color:#ffa726;box-shadow:0 0 0 1px rgba(255,167,38,.35) inset":""}"><div class=rail style="background:${s.tier===1?"var(--tier1)":"var(--tier2)"}"></div>${lit?'<div style="position:absolute;top:8px;right:10px;font-size:10px;font-weight:700;color:#131722;background:#ffa726;border-radius:3px;padding:0 5px">SIGNAL</div>':""}
      <div class=lab>${s.label}</div>
      <div class=row><div class=pct>${p===null?"–":p.toFixed(0)}<small>pct</small></div><div class=raw>${fmtRaw(k,i<0?null:s.raw[i])}</div></div>
      ${spark(s.pct)}
      <div class=tag><span class="verdict ${vc}">${vt}</span> ${i>=0?"&middot; "+D.dates[i]:""}</div>
      ${f.stale?`<div class=stale>feed stale${f.last?" since "+f.last:""}</div>`:""}</div>`;
  }
  $("#tiles").innerHTML=h;
}

// The conditions the evidence ties to BTC daily cycle lows, each with the tail
// that matters. Deliberately a checklist, not a score: the spec rules out a
// composite, since any weighting of two independent series would be fitted.
// `regime` gates a condition the evidence says only means something in one
// regime (fear marks lower-low lows, not higher-low ones).
const SIGNALS=[
  {key:"global_ls", tail:"hi", name:"Crowd crowded long", grade:"tested",
   what:"Binance retail accounts net long into the drop - the dip is being bought."},
  {key:"tt_acct_ls",tail:"hi", name:"Top traders crowded long", grade:"tested",
   what:"Binance's top-trader accounts leaning long as well."},
  {key:"wiki",      tail:"hi", name:"Attention spike", grade:"tested",
   what:"Wikipedia traffic well above its yearly norm - crash-driven curiosity."},
  {key:"fng",       tail:"lo", name:"Extreme fear", grade:"price-echo", regime:"lower-low",
   what:"Fear & Greed in its bottom decile. Mostly restates the price fall."},
  {key:"oi30",      tail:"lo", name:"Leverage flushed", grade:"price-echo",
   what:"Open interest down hard over 30 days - positions closed out."},
  {key:"vix",       tail:"hi", name:"Equity stress", grade:"context",
   what:"VIX in its top decile. Cross-asset risk-off."},
  {key:"etf5",      tail:"lo", name:"ETF redemptions", grade:"untested",
   what:"Spot BTC ETF net flow over 5 days in its bottom decile - allocators handing stock back."},
  {key:"aaii_spread",tail:"lo",name:"Retail investors bearish", grade:"untested",
   what:"AAII bulls minus bears in its bottom decile. An equity survey, not a crypto one."},
  {key:"naaim",     tail:"lo", name:"Managers de-risked", grade:"untested",
   what:"NAAIM members' average US equity exposure in its bottom decile."},
];
const inTail=(p,t)=>p!==null&&p!==undefined&&(t==="hi"?p>=90:p<=10);
// One place decides whether a condition is live, so a tile and its card can
// never disagree. A STALE feed can never fire: NAAIM's free series froze in
// August 2026, and a three-month-old reading lighting up as a signal today
// would be the single most misleading thing this page could do.
function sigState(sg){
  const s=D.series[sg.key];
  if(!s) return null;
  const i=lastIdx(s.pct), p=i<0?null:s.pct[i];
  const tail=inTail(p,sg.tail);
  const gated=!!(sg.regime && D.regime && D.regime.regime!==sg.regime);
  const stale=!!((D.feeds[FEEDOF[sg.key]]||{}).stale);
  return {i,p,tail,gated,stale,on:tail&&!gated&&!stale};
}
function runLength(arr,t){ let i=lastIdx(arr), n=0; while(i>=0&&inTail(arr[i],t)){ n++; i--; } return n; }

function signalsBox(){
  const base=E.base_rate||0.26, reg=D.regime&&D.regime.regime;
  let live=0, liveUn=0;
  const cards=SIGNALS.map(sg=>{
    const s=D.series[sg.key], st=sigState(sg); if(!s||!st) return "";
    const {i,p,tail,gated,stale,on}=st;
    if(on){ live++; if(sg.grade==="untested") liveUn++; }
    const tl=(EV[sg.key]||{})[sg.tail]||{};
    // lift x base rate = the share of extreme days that sat within a week of
    // a DCL. 1.63 x 0.26 = 42%: said plainly, "about 4 in 10".
    const prec = tl.lift ? Math.round(tl.lift*base*100) : null;
    const gcol = sg.grade==="tested"?"#26c6a6":sg.grade==="price-echo"?"#ffa726":"#9e9e9e";
    const days = runLength(s.pct, sg.tail);
    const pctTxt = p===null?"–":p.toFixed(0)+(p>=99.5?" (max of the past year)":"");
    let body;
    if(on) body=`<b>On for ${days} day${days===1?"":"s"}</b> &middot; percentile ${pctTxt}. `
      + (prec!==null ? `At past readings this extreme, about <b>${prec} in 100</b> days were within a week of a cycle low <span class=dim>(${tl.lift.toFixed(2)}&times; the base rate; ${Math.round(tl.recall*100)}% of lows showed one)</span>.`
                     : `<span class=dim>No tail statistic in the evidence table for this series.</span>`);
    else if(tail&&stale) body=`In its tail (percentile ${pctTxt}) but the reading is from ${D.dates[i]} and the feed has stopped updating, so it is history, not a signal.`;
    else if(tail&&gated) body=`In its tail (percentile ${pctTxt}) but this is a <b>${reg}</b> cycle. At higher-low DCLs Fear &amp; Greed averaged the 54th percentile - extreme fear there has not marked lows.`;
    else body=`<span class=dim>Off &middot; percentile ${pctTxt} (fires at ${sg.tail==="hi"?"&ge;90":"&le;10"})${
      stale&&i>=0?`, and the last reading is from ${D.dates[i]} &mdash; this feed has stopped updating`:""}.</span>`;
    return `<div class="card ${on?"on":tail&&(gated||stale)?"held":""}">
      <div class=t><span class=n>${sg.name}</span><span class=st>${on?"ON":tail&&stale?"STALE":tail&&gated?"HELD":"off"}</span></div>
      <div class=g style="color:${gcol}">${sg.grade}</div>
      <div class=b>${sg.what}<br>${body}</div></div>`;
  }).join("");
  $("#signals").innerHTML=`<div class=head>
      <span class="count ${live?"live":""}">${live} signal${live===1?"":"s"} on now</span>
      <span class=cav>Conditions that have tended to sit within about a week of BTC daily cycle lows.
      They are not entries: they fire away from lows too, and most extreme days were <i>not</i> near a low.
      Tested series carry information beyond price; price-echoes mostly restate the move.
      <b>Untested</b> cards carry no statistic at all yet &mdash; they are extremes in a series too young
      or too far from crypto to have been scored${liveUn?`, and ${liveUn} of the ${live} showing now ${liveUn===1?"is":"are"} one`:""}.
      A card whose feed has stopped updating reads STALE and never counts.</span></div>
    <div class=cards>${cards}</div>${episodes()}`;
}

// Past episodes of the headline condition: both crowd ratios in their top
// decile together. Episode = first day of a run, with a gap of more than 10
// days before the next counts as new (the spec's forward-return rule).
function episodes(){
  const a=D.series.global_ls.pct, b=D.series.tt_acct_ls.pct, n=D.dates.length, out=[];
  let last=-1e9;
  for(let i=0;i<n;i++){
    if(inTail(a[i],"hi")&&inTail(b[i],"hi")){ if(i-last>10) out.push(i); last=i; }
  }
  if(!out.length) return "";
  const dcl=D.dcls.map(d=>Date.parse(d.date));
  const ret=(i,k)=> i+k<n && D.close[i] && D.close[i+k] ? (D.close[i+k]/D.close[i]-1)*100 : null;
  const f=v=>v===null?'<span style="color:#4a505e">pending</span>':`<span style="color:${v>=0?"#26a69a":"#ef5350"}">${v>=0?"+":""}${v.toFixed(1)}%</span>`;
  const rows=out.slice(-12).reverse().map(i=>{
    const t=Date.parse(D.dates[i]);
    let best=null; for(const d of dcl){ const g=Math.round((d-t)/864e5); if(best===null||Math.abs(g)<Math.abs(best)) best=g; }
    const near = best===null?"–":Math.abs(best)<=7?`<b style="color:#ffb74d">${best>=0?"+":""}${best}d</b>`:`${best>=0?"+":""}${best}d`;
    return `<tr><td>${D.dates[i]}</td><td>$${Math.round(D.close[i]).toLocaleString()}</td><td>${f(ret(i,7))}</td><td>${f(ret(i,30))}</td><td>${near}</td></tr>`;
  }).join("");
  return `<div class=ep><div class=legend style="margin-bottom:4px"><b style="color:var(--txt)">Last times both crowd ratios hit their top decile together</b> &mdash; ${out.length} episodes since the L/S data began. Highlighted = within a week of a DCL in config/btc_dcl.txt.</div>
    <div class=scroll><table><tr><th>Episode start</th><th>BTC</th><th>+7d</th><th>+30d</th><th>Nearest DCL</th></tr>${rows}</table></div></div>`;
}

function regimeBox(){
  const r=D.regime, el=$("#regime");
  if(!r){ el.innerHTML="No DCL list - regime unavailable."; return; }
  const ll=r.regime==="lower-low";
  el.className="regime "+(ll?"ll":"hl");
  const dayTxt = r.past_band ? `day ${r.days_since} &mdash; past the ${r.band[0]}&ndash;${r.band[1]}-day band`
               : r.in_band ? `day ${r.days_since} &mdash; inside the ${r.band[0]}&ndash;${r.band[1]}-day band`
               : `day ${r.days_since} of a ${r.band[0]}&ndash;${r.band[1]}-day band`;
  el.innerHTML=`<div><div class=k>Current cycle</div><div class=big style="color:${ll?"var(--ll)":"var(--hl)"}">${ll?"Lower-low":"Higher-low"}</div></div>
    <div><div class=k>Last DCL</div><div>${r.last_dcl} &middot; low $${Math.round(r.last_dcl_low).toLocaleString()}</div></div>
    <div><div class=k>Low since</div><div>$${Math.round(r.low_since).toLocaleString()} ${ll?"(undercut)":"(held)"}</div></div>
    <div><div class=k>Cycle clock</div><div>${dayTxt}</div></div>
    <div class=note>${ll
      ? "The last DCL's low has failed. Lower-low cycles are where fear readings mean something: at the 13 lower-low DCLs Fear &amp; Greed averaged the 20th percentile against 54th at higher lows."
      : "The last DCL is holding. At higher-low DCLs sentiment sits near neutral &mdash; a rule of waiting for extreme fear would miss these lows."}
      The band is an expectation, not a schedule.</div>`;
}

// One figure per tier: BTC (log) on top, one row per series below, all on a
// single shared x axis. Each series row carries its raw value (left axis) and
// its percentile (right axis, 0-100, with the 10th/90th tails shaded).
function tierFig(div, keys, opts={}){
  // Drop any key the payload does not carry. A page deployed ahead of its
  // data.json - or a feed retired from the catalogue - then loses one row
  // instead of throwing and leaving every later tier undrawn.
  keys=keys.filter(k=>D.series[k]);
  if(!keys.length){ document.getElementById(div).innerHTML=""; return Promise.resolve(); }
  const n=keys.length, priceW=1.5, gap=0.035;
  const ws=[priceW,...keys.map(()=>1)], tot=ws.reduce((a,b)=>a+b,0), usable=1-gap*n;
  let top=1; const doms=ws.map(w=>{ const h=usable*w/tot, d=[top-h,top]; top-=h+gap; return d; });
  const x=D.dates, tr=[], lay={paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",
    font:{color:"#9aa0ac",size:11},margin:{l:58,r:52,t:8,b:30},hovermode:"x unified",showlegend:false,
    hoverlabel:{bgcolor:"#1f2430",bordercolor:"#2a2e39",font:{color:"#d1d4dc"}},
    xaxis:{type:"date",gridcolor:"#20242f",linecolor:"#2a2e39",anchor:"y"+(2*n),
           spikemode:"across",spikethickness:1,spikecolor:"#5d6270",showspikes:true},
    shapes:[],annotations:[],height:Math.max(330,150+n*128)};
  lay.yaxis={domain:doms[0],type:"log",gridcolor:"#20242f",title:{text:"BTC",font:{size:10}},tickformat:"$,.0f"};
  tr.push({x,y:D.close,type:"scatter",mode:"lines",line:{color:"#d1d4dc",width:1.2},name:"BTC",
           hovertemplate:"BTC $%{y:,.0f}<extra></extra>",yaxis:"y"});
  keys.forEach((k,i)=>{
    const s=D.series[k], a=2+2*i, b=3+2*i, f=D.feeds[FEEDOF[k]]||{}, [vt]=verdict(k);
    const logAx = (k==="wiki");
    // Plotly DROPS an axis that no trace uses. So percentile-only view draws the
    // percentile on the primary axis rather than on an overlay of an empty one -
    // otherwise relayouting that axis throws and the overlay loses its domain.
    const pAx = VIEW==="pct" ? a : b;
    const pctAxis = {range:[0,100],tickvals:[10,50,90],title:{text:"pct",font:{size:10}}};
    if(VIEW==="pct") lay["yaxis"+a]={domain:doms[i+1],gridcolor:"#20242f",zeroline:false,...pctAxis};
    else lay["yaxis"+a]={domain:doms[i+1],gridcolor:"#20242f",zeroline:false,type:logAx?"log":"linear",
                    ...(logAx?{tickvals:[0.25,0.5,1,2,4,8],ticktext:["0.25","0.5","1","2","4","8"]}:{}),
                    title:{text:s.unit,font:{size:10}}};
    if(VIEW==="both") lay["yaxis"+b]={domain:doms[i+1],overlaying:"y"+a,side:"right",showgrid:false,...pctAxis};
    if(VIEW!=="raw") for(const [y0,y1,c] of [[90,100,"rgba(255,167,38,.10)"],[0,10,"rgba(66,165,245,.10)"]])
      lay.shapes.push({type:"rect",xref:"paper",x0:0,x1:1,yref:"y"+pAx,y0,y1,fillcolor:c,line:{width:0},layer:"below"});
    if(VIEW!=="pct")
      tr.push({x,y:s.raw,type:"scatter",mode:"lines",line:{color:COL[k],width:1.3},yaxis:"y"+a,
               hovertemplate:s.label+" %{y:.4g}<extra></extra>",connectgaps:false});
    if(VIEW!=="raw")
      tr.push({x,y:s.pct,type:"scatter",mode:"lines",yaxis:"y"+pAx,connectgaps:false,
               line:{color:VIEW==="pct"?COL[k]:"rgba(200,204,212,.45)",width:VIEW==="pct"?1.3:1},
               hovertemplate:s.label+" pct %{y:.0f}<extra></extra>"});
    // Shade every stretch this series spent in its signal tail, on its own row,
    // so past occurrences - and what price did next - are visible at a glance.
    const sg=SIGNALS.find(x=>x.key===k);
    if(sg){ let st=null;
      for(let j=0;j<=s.pct.length;j++){ const inn=j<s.pct.length&&inTail(s.pct[j],sg.tail);
        if(inn&&st===null) st=j;
        if(!inn&&st!==null){ lay.shapes.push({type:"rect",xref:"x",yref:"paper",x0:D.dates[st],x1:D.dates[Math.min(j,s.pct.length-1)],
          y0:doms[i+1][0],y1:doms[i+1][1],fillcolor:sg.tail==="hi"?"rgba(255,167,38,.16)":"rgba(66,165,245,.16)",line:{width:0},layer:"below"}); st=null; } } }
    const stale = f.stale ? `  <span style="color:#ef5350">${f.last?"stale since "+f.last:"feed unavailable"}</span>` : "";
    lay.annotations.push({xref:"paper",yref:"paper",x:0,y:doms[i+1][1],xanchor:"left",yanchor:"bottom",
      showarrow:false,font:{size:11.5,color:"#d1d4dc"},
      text:`<b>${s.label}</b>  <span style="color:#787b86">[${vt}]</span>${stale}`});
  });
  if(opts.manual){
    // Price-row markers at each "crowd long" episode start (both L/S ratios in
    // their top decile), the condition in the panel above.
    const a=D.series.global_ls.pct, b=D.series.tt_acct_ls.pct, mx=[], my=[]; let last=-1e9;
    for(let j=0;j<D.dates.length;j++) if(inTail(a[j],"hi")&&inTail(b[j],"hi")){ if(j-last>10){ mx.push(D.dates[j]); my.push(D.close[j]*0.93); } last=j; }
    tr.push({x:mx,y:my,type:"scatter",mode:"markers",yaxis:"y",name:"crowd long",
      marker:{symbol:"triangle-up",size:9,color:"#ffa726",line:{color:"#131722",width:1}},
      hovertemplate:"crowd crowded long (both L/S &ge;90th)<extra></extra>"});
  }
  for(const dc of D.dcls) lay.shapes.push({type:"line",xref:"x",yref:"paper",x0:dc.date,x1:dc.date,y0:0,y1:1,
      line:{color:dc.lower_low===true?"rgba(239,83,80,.7)":dc.lower_low===false?"rgba(38,166,154,.7)":"rgba(150,150,150,.5)",width:1.2,dash:"dot"}});
  if(opts.manual) for(const m of D.manual){
    const i=D.dates.indexOf(m.date); if(i<0) continue;
    lay.annotations.push({x:m.date,y:Math.log10(D.close[i]),xref:"x",yref:"y",text:m.kind==="headline"?"✱":m.kind,
      hovertext:m.note+(m.value!==null&&m.value!==undefined?" ("+m.value+")":""),showarrow:true,arrowhead:0,ay:-26,
      font:{size:10,color:"#ffcc80"},arrowcolor:"#ffcc80"});
  }
  lay.xaxis.range=xRange();
  // newPlot is async: fitting y before it resolves relayouts a half-built
  // figure, Plotly throws, and every tier after this one silently never draws.
  const f={div,keys}; figs.push(f);
  return Plotly.newPlot(div,tr,lay,{displaylogo:false,responsive:true,modeBarButtonsToRemove:["select2d","lasso2d"]})
    .then(()=>fitY(f,lay.xaxis.range));
}

// Plotly autoranges y over the WHOLE series, so at a 2-year zoom BTC's log axis
// still spans $5k-$100k and the line is crushed against the top. Every axis is
// refitted to the visible window instead, on load and after any zoom.
function idxRange(r){
  const a=String(r[0]).slice(0,10), b=String(r[1]).slice(0,10);
  let i0=D.dates.findIndex(d=>d>=a); if(i0<0) i0=0;
  let i1=D.dates.length-1; while(i1>0 && D.dates[i1]>b) i1--;
  return [i0,i1];
}
function mm(arr,i0,i1){ let lo=Infinity,hi=-Infinity;
  for(let i=i0;i<=i1;i++){ const v=arr[i]; if(v===null||v===undefined) continue; if(v<lo)lo=v; if(v>hi)hi=v; }
  return isFinite(lo)?[lo,hi]:null; }
function fitY(f,r){
  const [i0,i1]=idxRange(r), up={};
  const p=mm(D.close,i0,i1); if(p) up["yaxis.range"]=[Math.log10(p[0]*0.94),Math.log10(p[1]*1.06)];
  if(VIEW!=="pct") f.keys.forEach((k,i)=>{ const a=2+2*i, m=mm(D.series[k].raw,i0,i1); if(!m) return;
    if(k==="wiki") up["yaxis"+a+".range"]=[Math.log10(Math.max(m[0],1e-3)*0.9),Math.log10(m[1]*1.1)];
    else { const pad=(m[1]-m[0])*0.08||Math.abs(m[0])*0.05||1; up["yaxis"+a+".range"]=[m[0]-pad,m[1]+pad]; } });
  return Plotly.relayout(f.div,up);
}

function xRange(){
  const end=D.dates[D.dates.length-1];
  if(RANGE==="all") return [D.dates[0],end];
  if(RANGE==="metrics") return ["2021-11-15",end];
  const d=new Date(end); d.setDate(d.getDate()-(+RANGE)); return [d.toISOString().slice(0,10),end];
}

function monthlyFig(){
  const M=D.monthly||{}, tr=[];
  if(M.umcsent) tr.push({x:M.umcsent.dates,y:M.umcsent.v,name:"Michigan sentiment (say)",type:"scatter",mode:"lines",line:{color:"#ffb74d",width:1.4}});
  if(M.rsafs) tr.push({x:M.rsafs.dates,y:M.rsafs.v,name:"Retail sales YoY % (do)",yaxis:"y2",type:"scatter",mode:"lines",line:{color:"#26c6a6",width:1.4}});
  if(M.psavert) tr.push({x:M.psavert.dates,y:M.psavert.v,name:"Personal saving rate %",yaxis:"y2",type:"scatter",mode:"lines",line:{color:"#90caf9",width:1.2,dash:"dot"}});
  Plotly.newPlot("t4m",tr,{paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",height:260,
    font:{color:"#9aa0ac",size:11},margin:{l:52,r:52,t:6,b:30},hovermode:"x unified",
    legend:{orientation:"h",y:1.12,font:{size:11}},
    xaxis:{gridcolor:"#20242f"},yaxis:{gridcolor:"#20242f",title:{text:"index",font:{size:10}}},
    yaxis2:{overlaying:"y",side:"right",showgrid:false,title:{text:"%",font:{size:10}}}},
    {displaylogo:false,responsive:true});
}

let syncing=false;
function linkZoom(){
  for(const {div} of figs){
    document.getElementById(div).on("plotly_relayout",ev=>{
      if(syncing) return;
      let r=null;
      if(ev["xaxis.range[0]"]) r=[ev["xaxis.range[0]"],ev["xaxis.range[1]"]];
      else if(ev["xaxis.range"]) r=ev["xaxis.range"];
      else if(ev["xaxis.autorange"]) r=[D.dates[0],D.dates[D.dates.length-1]];
      if(!r) return;
      syncing=true;
      Promise.all(figs.map(f=>(f.div===div?Promise.resolve():Plotly.relayout(f.div,{"xaxis.range":r})).then(()=>fitY(f,r))))
        .then(()=>{syncing=false;});
    });
  }
}

async function drawAll(){
  // Purge first: it drops the old figures' event listeners, so a view switch
  // does not stack a second zoom-sync handler on every chart.
  for(const f of figs) Plotly.purge(f.div);
  figs.length=0;
  await tierFig("t1",TIERS[1],{manual:true});
  await tierFig("t2",TIERS[2]); await tierFig("t3",TIERS[3]); await tierFig("t4",TIERS[4]);
  await tierFig("t5",TIERS[5]); await tierFig("t6",TIERS[6]);
  linkZoom();
}

const pTxt=p=>p===undefined||p===null?"–":p<0.001?"<0.001":p.toFixed(p<0.01?3:2);
function evidence(){
  const lab=k=>k==="ret30"?"BTC 30d return (price itself)":(D.series[k]?D.series[k].label:k);
  const src = E.source==="spec"
    ? `from the build spec &middot; ${E.run_date} &middot; hindsight count, ${E.n_dcls} DCLs &middot; data to ${E.data_cut}. Re-scored monthly once the full DCL list is in the repo.`
    : `re-scored ${E.run_date} &middot; ${E.n_dcls} DCLs from ${E.dcl_file} &middot; data to ${E.data_cut} &middot; ${E.draws} draws`;
  $("#evsrc").innerHTML=src;
  if(E.crossed&&E.crossed.length) $("#crossed").innerHTML=`<div class=alert>Crossed p = 0.05 since the last run: ${
    E.crossed.map(c=>`${lab(c.key)} (${pTxt(c.was)} &rarr; ${pTxt(c.now)})`).join(", ")}</div>`;
  let h=`<tr><th>Series</th><th>Verdict</th><th>Pct at DCL</th><th>p</th><th>Camel p</th>
    <th>Beyond price</th><th>p</th><th>Corr w/ price</th><th>Extreme tail: lift / recall</th>
    <th>Lower-low / higher-low</th><th>Fwd 30d after tail</th></tr>`;
  const order=[...TIERS[1],...TIERS[2],...TIERS[3],...TIERS[4],...TIERS[5],...TIERS[6],"ret30"];
  for(const k of order){
    const r=EV[k]; if(!r) continue;
    const [vt,vc]=k==="ret30"?["baseline","v-un"]:verdict(k);
    const sig=p=>p===undefined?"":p<0.05?"sig":"ns";
    const tails=["lo","hi"].filter(t=>r[t]&&r[t].lift!==undefined)
      .map(t=>`${t==="lo"?"&le;10th":"&ge;90th"} ${r[t].lift.toFixed(2)} / ${(r[t].recall*100).toFixed(0)}%`).join("<br>");
    const fw=["lo","hi"].filter(t=>r[t]&&r[t].fwd30!==undefined)
      .map(t=>`${t==="lo"?"&le;10th":"&ge;90th"} ${r[t].fwd30>=0?"+":""}${r[t].fwd30.toFixed(1)}% (p ${pTxt(r[t].fwd_p)})`).join("<br>");
    h+=`<tr><td>${lab(k)}</td><td><span class="verdict ${vc}">${vt}</span></td>
      <td>${r.pct_at_dcl!==undefined?r.pct_at_dcl.toFixed(1):"–"}</td>
      <td class=${sig(r.p)}>${pTxt(r.p)}</td><td class=${sig(r.camel_p)}>${pTxt(r.camel_p)}</td>
      <td>${r.resid!==undefined?(r.resid>=0?"+":"")+r.resid.toFixed(1)+" pts":"–"}</td>
      <td class=${sig(r.resid_p)}>${pTxt(r.resid_p)}</td>
      <td>${r.corr_price!==undefined?(r.corr_price>=0?"+":"")+r.corr_price.toFixed(2):"–"}</td>
      <td>${tails||"–"}</td>
      <td>${r.lower_low!==undefined?r.lower_low.toFixed(1)+" / "+r.higher_low.toFixed(1):"–"}</td>
      <td>${fw||"–"}</td></tr>`;
  }
  $("#ev").innerHTML=h+`<tr><td colspan=11 style="text-align:left;color:var(--dim)">Base rate of a day within &plusmn;7 days of a DCL: ${
    E.base_rate!==undefined?E.base_rate:"–"}. Unconditional forward 30d return: ${E.fwd_uncond!==undefined?"+"+E.fwd_uncond+"%":"–"}. No tail reached p &lt; 0.05 on forward returns.</td></tr>`;
}

function feedTable(){
  const names={btc_price:"BTC price (Binance spot)",binance_metrics:"Binance futures metrics (OI, L/S, taker)",
    wikipedia:"Wikipedia pageviews",fear_greed:"Crypto Fear & Greed",funding:"Funding (Binance archive + OKX)",
    stablecoins:"Stablecoin supply (DefiLlama)",coinbase:"Coinbase BTC-USD / USDT-USD",cftc_btc:"CFTC CME Bitcoin (TFF)",
    cftc_copper:"CFTC copper (legacy)",copper_gold:"Copper / gold futures (Yahoo)",vix:"VIX (FRED)",hy:"HY spread (FRED)",
    psavert:"Saving rate (FRED, monthly)",umcsent:"Michigan sentiment (FRED, monthly)",rsafs:"Retail sales (FRED, monthly)",
    gdelt:"GDELT news share",etf_btc:"Spot BTC ETF flows (Farside)",etf_eth:"Spot ETH ETF flows (Farside)",
    aaii:"AAII survey (aaii.com workbook)",naaim:"NAAIM exposure index",
    cftc_sp500:"CFTC S&P 500 Consolidated (TFF)",nfci:"Chicago Fed NFCI (FRED)"};
  let h="<tr><th>Feed</th><th>Newest row</th><th>Age</th><th>This run</th><th>Rows</th></tr>";
  for(const [k,f] of Object.entries(D.feeds)){
    const st=f.ok?(f.stale?"ok &middot; <span style='color:#ffa726'>stale</span>":"ok")
      :(f.last?"<span style='color:#ffa726'>failed &mdash; using cache</span>":"<span style='color:#ef5350'>unavailable</span>");
    h+=`<tr><td>${names[k]||k}</td><td>${f.last||"–"}</td><td>${f.age===null?"–":f.age+"d"}</td>
        <td style="text-align:left" title="${(f.error||"").replace(/"/g,"'")}">${st}</td><td>${f.rows}</td></tr>`;
  }
  $("#feeds").innerHTML=h;
  $("#feednote").innerHTML=`Weekly CFTC reports are shifted +3 days to their Friday publication, so no chart shows a position before it was public. `
   +(D.okx_funding_from?`Funding from ${D.okx_funding_from} comes from OKX: Binance's archive is monthly and lags to month end. `:"")
   +`The high-yield spread covers ~3 years only (ICE licence on FRED). GDELT allows about one request every 5 seconds and is backfilled best-effort.`;
}

// Said once, plainly: which of the things asked for exist as feeds, which do
// not, and what stands in for them. The NAAIM cut-off is read from the feed so
// the sentence cannot drift from the data.
function surveyNote(){
  const n=D.feeds.naaim||{}, a=D.feeds.aaii||{};
  $("#t6note").innerHTML=`<b>What is not here, and what stands in for it.</b>
  The <b>Investors Intelligence</b> advisors' bull/bear ratio is a paid Chartcraft product with no
  public feed. The AAII bull/bear ratio above is the closest free stand-in &mdash; note it polls
  individual investors, not newsletter writers, so it is a different crowd, not the same number.
  The <b>BofA Global Fund Manager Survey</b> is proprietary, monthly, and reaches the public only
  through press coverage, so there is nothing to read nightly; the two CFTC rows stand in for its
  positioning questions, being what institutions actually hold rather than what they tell a
  surveyor, and the NFCI for the conditions it asks about.
  <b>NAAIM</b> moved to a subscription on 1 August 2026${n.last?`, so the free series stops at <b>${n.last}</b>`:""} &mdash;
  it is charted as history and can never light a signal while it sits stale.
  To extend or replace either survey, drop a CSV at <code>data_import/NAAIM.csv</code>
  (date,exposure[,deviation]) or <code>data_import/AAII.csv</code> (date,bull,neutral,bear);
  imported rows win over scraped ones${a.last?`, which matters because aaii.com's bot shield blocks the
  nightly download more often than not (newest row ${a.last})`:""}.
  Survey dates are shifted +1 day to publication, CFTC reports +3 days, so no chart shows a reading
  before it was public.`;
}

function bind(){
  for(const [id,key] of [["#view","VIEW"],["#range","RANGE"]])
    $(id).querySelectorAll("button").forEach(b=>b.onclick=()=>{
      $(id).querySelectorAll("button").forEach(x=>x.classList.remove("on")); b.classList.add("on");
      if(key==="VIEW"){ VIEW=b.dataset.v; drawAll(); }
      else { RANGE=b.dataset.v; const r=xRange(); syncing=true;
             Promise.all(figs.map(f=>Plotly.relayout(f.div,{"xaxis.range":r}).then(()=>fitY(f,r)))).then(()=>{syncing=false;}); }
      try{ localStorage.setItem("sent."+key, b.dataset.v); }catch(_){}
    });
  try{
    for(const [id,key] of [["#view","VIEW"],["#range","RANGE"]]){
      const v=localStorage.getItem("sent."+key); if(!v) continue;
      const b=$(id).querySelector(`button[data-v="${v}"]`); if(!b) continue;
      $(id).querySelectorAll("button").forEach(x=>x.classList.remove("on")); b.classList.add("on");
      if(key==="VIEW") VIEW=v; else RANGE=v;
    }
  }catch(_){}
}

(async()=>{
  [D,E]=await Promise.all([fetch("sentiment/data.json").then(r=>r.json()),
                           fetch("sentiment/evidence.json").then(r=>r.json()).catch(()=>({rows:[]}))]);
  for(const r of E.rows||[]) EV[r.key]=r;
  $("#sub").innerHTML=`BTC crowd positioning, attention and macro context around daily cycle lows &middot; data to ${D.asof} &middot; built ${D.built}`;
  bind(); signalsBox(); regimeBox(); tiles(); drawAll(); monthlyFig(); evidence(); feedTable(); surveyNote();
})();
</script></body></html>
"""


def main(offline=False):
    os.makedirs(os.path.join(OUT, "sentiment"), exist_ok=True)
    raw, status = run_feeds(offline)
    missing = [n for n, _, ess in feeds.FEEDS if ess and (raw.get(n) is None or raw[n].empty)]
    if missing:
        # Without price or the Tier-1 feeds the page would be misleading rather
        # than merely incomplete, so leave the last good build in place.
        print("essential feeds missing, not publishing:", missing)
        sys.exit(1)
    F = features.build(raw)
    dcls = regime.load_dcls()
    T = regime.dcl_table(F, dcls)
    cur = regime.current(F, dcls, BTC_BAND)
    data = payload(F, raw, status, cur, T, load_manual(), features.monthly(raw))
    p = os.path.join(OUT, "sentiment", "data.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
    ev = os.path.join(OUT, "sentiment", "evidence.json")
    if not os.path.exists(ev):
        json.dump(baseline_evidence.build(), open(ev, "w", encoding="utf-8"), indent=1)
        print("  wrote baseline evidence from the spec")
    with open(os.path.join(OUT, "sentiment.html"), "w", encoding="utf-8") as f:
        f.write(PAGE)
    # small status file for the dashboard card
    t1 = {k: data["series"][k]["pct"][-1] for k in ("global_ls", "tt_acct_ls", "wiki")}
    json.dump({"asof": data["asof"], "built": data["built"], "regime": cur,
               "tier1_pct": t1,
               "stale": [k for k, s in status.items() if s["stale"]]},
              open(os.path.join(OUT, "sentiment", "status.json"), "w", encoding="utf-8"))
    print("wrote %s (%d kB) and docs/sentiment.html  - data to %s, regime %s"
          % (p, os.path.getsize(p) // 1024, data["asof"], cur and cur["regime"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="build from cache only")
    main(ap.parse_args().offline)
