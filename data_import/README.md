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

---

## Sentiment surveys

Two of the survey feeds on the Crowd Sentiment page cannot be relied on to
fetch, so each takes an optional override here. Imported rows win over
scraped ones, and the files are merged with whatever the feed managed to get
rather than replacing it.

| File | Columns | What it is |
|---|---|---|
| `NAAIM.csv` | `date,exposure[,deviation]` | NAAIM Exposure Index, 0&ndash;200 |
| `AAII.csv` | `date,bull,neutral,bear` | AAII weekly survey, **percent** (e.g. `33.3`, not `0.333`) |

Use the survey date exactly as the source publishes it &mdash; the Wednesday
close for NAAIM, the dated row for AAII. The loader applies the +1 day
publication shift itself, so do not pre-shift the dates or a reading will
appear a day after it should.

**Why NAAIM needs one:** NAAIM moved the index behind a subscription on
1 August 2026. The free embed the feed reads is frozen at its last free week
and will never advance, so the page marks it stale and it can never light a
signal. A subscriber's export dropped in here revives it, and the same file
can carry the pre-2024 history the embed does not go back far enough to show.

**Why AAII needs one:** aaii.com sits behind a bot shield that answers a
JavaScript challenge instead of the workbook whenever it dislikes the caller's
address. Defeating that is out of bounds, so the download is simply allowed to
fail; the cached history (1987 onwards) stays in place and this file tops it
up. One row a week is enough.
