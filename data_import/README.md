# Imported index history

Indices with no free daily history land here as CSV exports from TradingView,
and are picked up automatically by the Cycle Composites and Event Studies pages.

| File | TradingView symbol | What it is |
|---|---|---|
| `TOTAL3.csv` | `CRYPTOCAP:TOTAL3` | Total crypto market cap excluding BTC and ETH |
| `OTHERS.csv` | `CRYPTOCAP:OTHERS` | Total crypto market cap excluding the top 10 |
| `TOTAL2.csv` | `CRYPTOCAP:TOTAL2` | Total crypto market cap excluding BTC |

**How to export:** open the symbol on a **daily** chart, scroll back to the
start of its history so it is all loaded, then chart menu > *Export chart
data...* > ISO time. Save as the file name above. The loader needs a `time`
(or `date`) column and a `close` column; any other columns are ignored.

**Why not fetched automatically:** CoinGecko's free tier stops at 365 days and
its global market-cap chart is paid-only. CoinMetrics' free market caps cover
135 assets but miss SOL, TON, SUI, HYPE and native TRX/AVAX, so summing them
would understate TOTAL3 badly from 2021 on. An exact export beats a wrong
reconstruction.

**Staleness:** an import is a snapshot. The "Actual" line for the current
year stops at the export date until the file is re-exported.
