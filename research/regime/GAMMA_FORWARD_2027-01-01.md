# Gamma flip: forward rules and logged calls

Written 2027-01-01, reading of 14:14 UTC. Cannot be backtested: Deribit gives no history of open positions.

## The two readings
- **Usual**: dealers long calls, short puts. Calls count plus, puts minus. Calm above the flip, wild below.
- **Mirror**: every sign swapped. Same flip, wild above, calm below.

(The brief had the usual equity one the other way round. It makes no difference to the test, because the two are exact mirrors.)

## Settling it
- One row a day: the first reading in `docs/ranges/gamma_log.jsonl`.
- Number per day: log(volatility delivered over the next 24 hours / 7-day implied volatility at the reading). Delivered volatility is rebuilt from hourly Binance closes after the reading.
- Statistic: average above the flip minus average below. Negative supports usual, positive supports mirror.
- Luck: slide the above/below calendar at least 5 days along the record, 2,000 times, two-sided, 5% level.
- **It must also beat a dummy line.** Volatility rises after falls whatever dealers hold, so the same statistic is taken with price against its own 20-day average. The flip has to separate calm from wild by more than that.
- BTC decides, ETH is the check and must have the same sign.
- Looked at ONCE, at 120 daily rows, if there are at least 25 on each side and 10 crossings. Otherwise once at 240.
- If neither reading passes, the flip level is not behaving like a flip level, and the page will say so.

## State when the calls were logged
BTC 49,356. Flip 48,313 (2.1% below). Usual reading: just on the CALM side. Calls $103m, puts $88m per 1% move.
Range 40,833 to 51,100, middle 45,679. Largest long liquidation zone 44,555 ($116m), nearest 47,921 ($88m). Largest short zone 56,936 ($242m). (Zones read 10:00 UTC.)
Volatility state: outrun for 25 days (30-day delivered 91 against 61 implied), DVOL higher than 93% of its last year.

So gamma (usual) and the volatility state DISAGREE today. They would agree only below the flip.

## Call 1: below the flip, falls feed themselves
If BTC has a daily close (UTC) under **48,313** by 31 Jan 2027, it reaches **44,555** before it reaches **51,100**.
Luck alone: about 41% (a coin-flip walk from 48,313 to those two distances). One call proves little either way.
Void if there is no such close by 31 Jan. Open until one of the two prices trades.

## Call 2: a fade of the low edge fails while gamma is expansive
If BTC comes within 4% of the range height of the low edge (**41,201**) by 28 Feb 2027, and that day's previous reading had price under its flip,
the edge breaks: a daily close under **38,606** comes before **45,679** trades.
Void if the edge is not reached or price is above the flip. The backtest base rate for "held" on BTC and ETH low edges is 59%, so this call goes against the base rate.

Levels are frozen as written, even if the flip, the zones or the range move.

The rule as code: `settle_gamma.py` (refuses to look early). On made-up records of 120 days it was fooled by pure luck 2% of the time,
caught a 30% difference in volatility 76% of the time and a 15% difference 22% of the time. So "no" after 120 days would rule out a large effect, not a small one.
