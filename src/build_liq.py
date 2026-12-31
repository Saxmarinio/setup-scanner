"""Liquidation zones for the Range System charts, from real open positions on Hyperliquid (not a model).
  py src/build_liq.py [seconds]      read wallets for that long, then write docs/ranges/liq.json and add a line to liq_log.jsonl
Known holders are read first, then accounts seen trading, big wallets' sub-accounts and the leaderboard in turn, so coverage grows run by run."""
import datetime as dt, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import hl_read as h
OUT, STATE, SEED = "docs/ranges", "data/hl_state.json", "config/hl_holders.txt"          # SEED: public addresses of the biggest holders, for a machine with no saved state
BIN, WIN, FAR = .005, .02, .40          # bar height, zone width, how far from price to look

def zones(P, px, n=3):
    """The n separate 2%-wide bands on one side of price holding the most money. P = [(price, dollars)]"""
    P = sorted(P); out = []
    for _ in range(n):
        best = None; j = 0; s = 0.
        for i, (p, v) in enumerate(P):          # i = right end of the window, j = left end
            s += v
            while P[j][0] < p * (1 - WIN): s -= P[j][1]; j += 1
            if best is None or s > best[0]: best = (s, j, i)
        if not best or best[0] <= 0: break
        s, j, i = best; W = P[j:i + 1]; out.append(dict(p=sum(p * v for p, v in W) / s, lo=W[0][0], hi=W[-1][0], usd=s, n=len(W))); P = [x for x in P if x[0] < W[0][0] * (1 - WIN / 2) or x[0] > W[-1][0] * (1 + WIN / 2)]
    return out

def coin(pos, c, m):
    px = m["px"]; A = [p for p in pos if p[0] == c]; L = sum(p[1] for p in A if p[1] > 0); S = -sum(p[1] for p in A if p[1] < 0)
    # a long is liquidated below price, a short above; no liquidation price = hedged or fully covered, so not at risk
    dn = [(p[2], p[1] * p[2]) for p in A if p[1] > 0 and px * (1 - FAR) < p[2] < px]; up = [(p[2], -p[1] * p[2]) for p in A if p[1] < 0 and px < p[2] < px * (1 + FAR)]; B = {}
    for p, v in dn + up: k = math.floor(math.log(p / px) / BIN); B[k] = B.get(k, 0) + v
    r = lambda v: float(f"{v:.5g}")
    Z = lambda P: [{k: (r(v) if k != "n" else v) for k, v in z.items()} for z in zones(P, px)]
    return dict(px=px, oi=m["oi"], read_long=round(L / m["oi"], 3), read_short=round(S / m["oi"], 3), positions=len(A), above=Z(up), below=Z(dn), sum_above=r(sum(v for _, v in up)), sum_below=r(sum(v for _, v in dn)),
                bars=[[r(px * math.exp(k * BIN)), r(px * math.exp((k + 1) * BIN)), r(v)] for k, v in sorted(B.items())])

def write(got, M, when):
    pos = [p for x in got.values() for p in x]; C = {c + "USDT": coin(pos, c, M[c]) for c in h.COINS}
    j = dict(asof=when, wallets=len(got), coins=C); json.dump(j, open(f"{OUT}/liq.json", "w"), separators=(",", ":"))
    with open(f"{OUT}/liq_log.jsonl", "a") as f: f.write(json.dumps(dict(t=when, w=len(got), c={k: dict(px=v["px"], r=[v["read_long"], v["read_short"]], up=[[z["p"], z["usd"]] for z in v["above"]], dn=[[z["p"], z["usd"]] for z in v["below"]]) for k, v in C.items()}), separators=(",", ":")) + "\n")
    return C

def main(budget):
    try: S = json.load(open(STATE))
    except Exception: S = dict(hold={w: 1 for w in open(SEED).read().split()} if os.path.exists(SEED) else {}, done=[])
    feed = h.Feed(); feed.start(); M = h.market(); W = h.wallets(); H = S["hold"]
    first = sorted(H, key=lambda w: -H[w]); known = set(first); old = set(S["done"])
    # then look for new holders: big wallets' sub-accounts (20x the cost of a wallet) mixed with the wallets not yet read this round
    a = ["+" + w for w in W[:3000]]; b = [w for w in W if w not in known]; look = [x for i in range(0, max(len(a), len(b) // 8 + 1)) for x in a[i:i + 1] + b[8 * i:8 * i + 8]]; F = S.get("found", {}); new = [w for w in sorted(F, key=lambda w: -F[w]) if w not in known]; look = new + look; todo = [x for x in look if x not in old]
    if not todo: old, todo = set(), look          # everything read once: start the round again
    got, done = h.read(first + todo, budget)
    share = {c: sum(abs(p[1]) for x in got.values() for p in x if p[0] == c) / 2 / M[c]["oi"] for c in h.COINS}; print("  share of open positions read:", {c: f"{v:.0%}" for c, v in share.items()})
    if share["BTC"] < .5: raise SystemExit("too few positions read, keeping the last file")
    M = h.market(); C = write(got, M, dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"))
    H.update({w: sum(abs(p[1]) * M[p[0]]["px"] for p in x) for w, x in got.items()}); H = {w: round(v) for w, v in H.items() if v > 1000}
    gone = old | set(done) | set(got); F.update({w: round(v) for w, v in list(feed.seen.items())}); F = {w: F[w] for w in sorted(F, key=lambda w: -F[w]) if w not in gone and w not in H}; F = dict(list(F.items())[:15000]); print(f"  {len(H)} holders known, {len(F)} more accounts to check next time")
    os.makedirs("data", exist_ok=True); json.dump(dict(hold=H, done=sorted(old | (set(done) - known)), found=F), open(STATE, "w"))
    for k, v in C.items(): print(" ", k, "above", [(z["p"], round(z["usd"] / 1e6, 1)) for z in v["above"]], "below", [(z["p"], round(z["usd"] / 1e6, 1)) for z in v["below"]])

if __name__ == "__main__": main(float(sys.argv[1]) if len(sys.argv) > 1 else 600)
