"""Reads open positions and their liquidation prices from Hyperliquid's public API (no key, nothing sent but the public wallet address).
Limit is 1200 weight a minute per IP: a wallet costs 2, listing a wallet's sub-accounts (with their positions) costs 20.
Sub-accounts matter: big traders split positions over them and none are on the leaderboard."""
import json, threading, time, urllib.request as u, concurrent.futures as cf
API = "https://api.hyperliquid.xyz/info"; COINS = ("BTC", "ETH", "HYPE", "XRP"); GAP = 60 / 1100          # seconds per unit of weight

def post(b, t=20):
    return json.load(u.urlopen(u.Request(API, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}), timeout=t))

def get(x, t=60): return json.load(u.urlopen(u.Request(x, headers={"User-Agent": "Mozilla/5.0"}), timeout=t))

def market():
    # the published open interest counts longs AND shorts (checked 31 Dec 2026: on 154 coins no single side ever passes 50% of it), so halve it to get one side
    m, c = post(dict(type="metaAndAssetCtxs")); n = [a["name"] for a in m["universe"]]
    return {k: dict(oi=float(c[n.index(k)]["openInterest"]) / 2, px=float(c[n.index(k)]["markPx"])) for k in COINS}

def wallets():
    """Most likely holders first: best rank on account size or on the week's volume. Vaults trade from their own address, so they are added."""
    L = [(r["ethAddress"], float(r["accountValue"]), float(dict(r["windowPerformances"])["week"]["vlm"])) for r in get("https://stats-data.hyperliquid.xyz/Mainnet/leaderboard")["leaderboardRows"]]
    try: L += [(v["summary"]["vaultAddress"], float(v["summary"]["tvl"]), 0.) for v in get("https://stats-data.hyperliquid.xyz/Mainnet/vaults") if float(v["summary"]["tvl"]) > 5000]
    except Exception as e: print("  no vault list", type(e).__name__, e)
    a = {w: i for i, (w, _, _) in enumerate(sorted(L, key=lambda r: -r[1]))}; b = {w: i for i, (w, _, v) in enumerate(sorted(L, key=lambda r: -r[2])) if v > 0}
    ok = [w for w, s, v in L if s > 500 or v > 0]
    return sorted(dict.fromkeys(ok), key=lambda w: min(a[w], b.get(w, 1e9)))

def rows(state): return [[p["coin"], float(p["szi"]), float(p["liquidationPx"] or 0), float(p["entryPx"]), p["leverage"]["value"]] for p in (x["position"] for x in state["assetPositions"]) if p["coin"] in COINS]

def read(jobs, budget, each=None):
    """jobs: a wallet address, or "+address" for all its sub-accounts. -> ({address: [[coin, size, liquidation price, entry, leverage], ...]}, jobs done).
    Reads as many as fit in `budget` seconds. A job that fails is left out."""
    t0 = time.time(); lock = threading.Lock(); nx = [t0]; out = {}; done = []; bad = [0]
    def f(w):
        sub = w[0] == "+"
        with lock: s = max(nx[0], time.time()); nx[0] = s + GAP * (20 if sub else 2)
        if s - t0 > budget: return
        time.sleep(max(0, s - time.time()))
        for k in range(3):
            try: j = post(dict(type="subAccounts", user=w[1:]) if sub else dict(type="clearinghouseState", user=w)); break
            except Exception as e:
                if "429" in str(e):
                    with lock: nx[0] = max(nx[0], time.time() + 10)
                time.sleep(2 + 8 * k)
        else: bad[0] += 1; return
        with lock:
            if sub: out.update({x["subAccountUser"]: rows(x["clearinghouseState"]) for x in j or []})
            else: out[w] = rows(j)
            done.append(w); snap = (dict(out), list(done)) if each and len(done) % 300 == 0 else None
        if snap: each(*snap)
    with cf.ThreadPoolExecutor(12) as p: list(p.map(f, jobs))
    print(f"  did {len(done)} of {len(jobs)} reads, {len(out)} accounts, {bad[0]} failed, {time.time() - t0:.0f}s"); return out, done

class Feed(threading.Thread):
    """Listens to the public trade feed, which names both sides of every trade: finds accounts that are on no list. Costs none of the read limit. Optional: needs the websockets package."""
    def __init__(self): super().__init__(daemon=True); self.seen = {}
    def run(self):
        try: from websockets.sync.client import connect
        except ImportError: print("  no websockets package, skipping the trade feed"); return
        while True:
            try:
                with connect("wss://api.hyperliquid.xyz/ws", max_size=None) as w:
                    for c in COINS: w.send(json.dumps(dict(method="subscribe", subscription=dict(type="trades", coin=c))))
                    while True:
                        m = json.loads(w.recv(timeout=60))
                        for x in m["data"] if m.get("channel") == "trades" else []:
                            for a in x["users"]: self.seen[a] = self.seen.get(a, 0) + float(x["px"]) * float(x["sz"])
            except Exception as e: print("  trade feed dropped:", type(e).__name__); time.sleep(5)
