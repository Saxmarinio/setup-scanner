"""FOMC meeting dates, scraped from federalreserve.gov and cached.

Two page formats cover everything:
  fomccalendars.htm        the current window - recent years plus scheduled
                           future ones. Rows carry month + day span, with a
                           trailing '*' marking a press-conference meeting.
  fomchistorical<YYYY>.htm one page per year, released on a five-year delay.
                           Headings read "January 29-30 Meeting - 2019", and
                           also cover conference calls, unscheduled meetings,
                           notation votes and cancellations.

The EVENT DATE is the last day of the meeting - the day the decision lands.

Scraping is fragile by nature, so the parse is checked rather than trusted:
`meetings()` raises if a year it believed complete yields fewer than six
scheduled meetings, and the cache is only written when the parse passes. A
failed refresh therefore leaves the last good cache in place instead of
quietly publishing a half-empty set.

Decision type (hike / cut / hold) is NOT scraped - it is read off the Fed
funds target either side of the meeting, so it cannot drift from the rate
data the rest of the dashboard uses.
"""
import datetime as dt
import os
import re
import time

import pandas as pd
import requests

CACHE = os.path.join("data", "longhist")
BASE = "https://www.federalreserve.gov/monetarypolicy"
UA = {"User-Agent": "setup-scanner/1.0 (research dashboard)"}

# The FOMC only began announcing decisions on the day of the meeting in
# February 1994; before that, markets inferred policy from open-market
# operations over the following days. An announcement study has no meaning
# before that date, so this is the default start.
ANNOUNCE_ERA = 1994

MONTHS = ["january", "february", "march", "april", "may", "june",
          "july", "august", "september", "october", "november", "december"]
ABBR = {m[:3]: i + 1 for i, m in enumerate(MONTHS)}


def _mon(tok):
    t = re.sub(r"[^A-Za-z]", "", tok or "").lower()[:3]
    return ABBR.get(t)


def _last_day(year, month_tok, span):
    """('April/May', '30-1') -> date(year, 5, 1). Returns the decision day."""
    span = (span or "").replace("–", "-").replace("—", "-")
    span = re.sub(r"\(.*?\)", " ", span).replace("*", " ").strip()
    months = [m for m in re.split(r"[/&]", month_tok or "") if m.strip()]
    first_mon = _mon(months[0]) if months else None
    end_mon = _mon(months[-1]) if months else None
    if first_mon is None:
        return None
    parts = [p.strip() for p in span.split("-") if p.strip()]
    if not parts:
        return None
    tail = parts[-1]
    m = re.match(r"([A-Za-z]+)\.?\s*(\d+)", tail)
    if m:                                   # "...-May 1": month named in the tail
        end_mon, day = _mon(m.group(1)) or end_mon, int(m.group(2))
    else:
        d = re.search(r"\d+", tail)
        if not d:
            return None
        day = int(d.group())
        start = re.search(r"\d+", parts[0])
        # "30-1" and "31-1": the span runs into the next month. Only treat a
        # falling number that way - a single-day meeting has no roll.
        if len(parts) > 1 and start and day < int(start.group()):
            end_mon = (first_mon % 12) + 1
        elif end_mon is None:
            end_mon = first_mon
    if end_mon is None:
        return None
    if end_mon < first_mon:                 # December meeting running into January
        year += 1
    try:
        return dt.date(year, end_mon, day)
    except ValueError:
        return None


def _classify(head_or_span):
    s = (head_or_span or "").lower()
    if "cancel" in s:
        return "cancelled"
    if "notation" in s:
        return "notation"
    if "unscheduled" in s:
        return "unscheduled"
    if "conference call" in s:
        return "call"
    return "scheduled"


def _get(url):
    r = requests.get(url, headers=UA, timeout=45)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.text


def _parse_current():
    t = _get(BASE + "/fomccalendars.htm")
    if not t:
        return []
    out = []
    heads = list(re.finditer(r'>(\d{4}) FOMC Meetings<', t))
    for k, ym in enumerate(heads):
        year = int(ym.group(1))
        end = heads[k + 1].start() if k + 1 < len(heads) else len(t)
        block = t[ym.end():end]
        for mm in re.finditer(
                r'fomc-meeting__month[^>]*>\s*(?:<strong>)?\s*([A-Za-z/\.]+)'
                r'.*?fomc-meeting__date[^>]*>\s*(?:<strong>)?\s*([^<]+)', block, re.S):
            mon, span = mm.group(1).strip(), mm.group(2).strip()
            d = _last_day(year, mon, span)
            if d:
                out.append({"date": d, "kind": _classify(span),
                            "presser": "*" in span, "src": "calendar"})
    return out


def _parse_historical(year):
    t = _get("%s/fomchistorical%d.htm" % (BASE, year))
    if not t:
        return []
    out = []
    for m in re.finditer(r"<h5[^>]*>([^<]+)</h5>", t):
        head = m.group(1).strip()
        if not head.endswith(str(year)):
            continue
        body = re.sub(r"\s*-\s*%d$" % year, "", head).strip()
        mm = re.match(r"([A-Za-z/\.]+)\s+(.+)$", body)
        if not mm:
            continue
        d = _last_day(year, mm.group(1), mm.group(2))
        if d:
            out.append({"date": d, "kind": _classify(body),
                        "presser": False, "src": "historical"})
    return out


def _decisions(dates):
    """hike / cut / hold for each date, from the Fed funds target around it."""
    from fetch import fed
    t = fed.target().set_index("date")["v"].sort_index()
    out = {}
    for d in dates:
        ts = pd.Timestamp(d)
        before = t.loc[:ts - pd.Timedelta(days=1)]
        # +3 days: the target's effective date is normally the day after the
        # decision, and later if the meeting ends on a Friday.
        after = t.loc[:ts + pd.Timedelta(days=3)]
        if before.empty or after.empty:
            out[d] = None
            continue
        delta = float(after.iloc[-1]) - float(before.iloc[-1])
        out[d] = "hike" if delta > 1e-9 else "cut" if delta < -1e-9 else "hold"
    return out


def meetings(start_year=ANNOUNCE_ERA, refresh_days=7):
    """DataFrame: date, kind, presser, decision - one row per FOMC gathering."""
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "FOMC.csv.gz")
    if os.path.exists(p) and (time.time() - os.path.getmtime(p)) / 86400.0 < refresh_days:
        df = pd.read_csv(p, parse_dates=["date"])
        return df[df["date"].dt.year >= start_year].reset_index(drop=True)

    rows = _parse_current()
    seen_years = {r["date"].year for r in rows}
    this_year = dt.date.today().year
    try:
        for y in range(start_year, this_year + 1):
            if y in seen_years:
                continue
            got = _parse_historical(y)
            rows += got
            time.sleep(0.4)                      # be polite to the Fed's server
        if not rows:
            raise RuntimeError("no meetings parsed")
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df = (df.sort_values(["date", "src"]).drop_duplicates("date", keep="first")
                .reset_index(drop=True))
        # Some historical pages split a two-day meeting into one heading per
        # day (September 2003 is listed as both the 15th and the 16th). A
        # two-day meeting decides on day two, so where two scheduled meetings
        # sit on consecutive days, keep only the later one.
        drop = [i for i in range(len(df) - 1)
                if df.at[i, "kind"] == "scheduled" and df.at[i + 1, "kind"] == "scheduled"
                and (df.at[i + 1, "date"] - df.at[i, "date"]).days == 1]
        if drop:
            df = df.drop(index=drop).reset_index(drop=True)
        # Sanity gate. A complete year holds eight scheduled meetings; fewer
        # than six means the markup moved and the parse is wrong, so keep the
        # old cache rather than publish a set with holes in it.
        sched = df[df["kind"] == "scheduled"]
        per = sched[sched["date"].dt.year < this_year].groupby(sched["date"].dt.year).size()
        bad = per[per < 6]
        if len(bad):
            raise RuntimeError("parse looks wrong - years with <6 scheduled meetings: %s"
                               % dict(bad))
        dec = _decisions([d.date() for d in df["date"]])
        # A meeting that has not happened has no decision. Without this the
        # target simply has not moved yet and every future meeting reads
        # "hold", which would quietly pad that group with guesses.
        today = dt.date.today()
        df["decision"] = [dec.get(d.date()) if d.date() < today else None
                          for d in df["date"]]
        df.to_csv(p, index=False, compression="gzip")
    except Exception as e:
        if os.path.exists(p):
            print("    FOMC refresh failed (%s); using cache" % str(e)[:90])
            df = pd.read_csv(p, parse_dates=["date"])
        else:
            raise
    return df[df["date"].dt.year >= start_year].reset_index(drop=True)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    df = meetings()
    sch = df[df["kind"] == "scheduled"]
    print("%d rows, %d scheduled, %s -> %s"
          % (len(df), len(sch), df["date"].min().date(), df["date"].max().date()))
    print("kinds:", df["kind"].value_counts().to_dict())
    print("decisions (scheduled):", sch["decision"].value_counts().to_dict())
    per = sch.groupby(sch["date"].dt.year).size()
    print("per year:", dict(per))
    print("press-conference meetings:", int(df["presser"].sum()))
    print(df.tail(6).to_string(index=False))
