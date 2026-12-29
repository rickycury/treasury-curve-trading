"""Rate path implied by fed funds futures. Optional module: Yahoo's feed is unofficial and unsettled."""
import calendar
import json
import subprocess
from datetime import date, timedelta

import numpy as np
import pandas as pd

from data import CACHE

# Decision days, federalreserve.gov/monetarypolicy/fomccalendars.htm (page updated 2026-12-09; tentative)
MEETINGS = [date(2027, 1, 27), date(2027, 3, 17), date(2027, 4, 28), date(2027, 6, 9),
            date(2027, 7, 28), date(2027, 9, 15), date(2027, 10, 27), date(2027, 11, 17)]
CODES = "FGHJKMNQUVXZ"


def post_meeting_rate(average, current, days_in_month, days_before):
    """One contract, one meeting: undo the month's average to get the rate after the decision."""
    return (days_in_month * average - days_before * current) / (days_in_month - days_before)


def implied_path(avg_by_month, current, meetings=MEETINGS):
    """Solve every month at once: each average is a day-weighted mix of the rates between meetings.
    A decision takes effect the next day. Avoids the blow-up when a meeting falls near month-end."""
    A, b = [], []
    for (y, m), avg in avg_by_month.items():
        n = calendar.monthrange(y, m)[1]
        w = np.zeros(len(meetings) + 1)
        for d in (date(y, m, 1) + timedelta(i) for i in range(n)):
            w[sum(d > mt for mt in meetings)] += 1 / n
        A.append(w)
        b.append(avg)
    A, b = np.array(A), np.array(b)
    rates = np.linalg.lstsq(A[:, 1:], b - A[:, 0] * current, rcond=None)[0]
    fit = A[:, 0] * current + np.einsum("ij,j->i", A[:, 1:], rates)
    return rates, b - fit


def fetch(year=2027):
    rows = []
    for i, c in enumerate(CODES, 1):
        sym = f"ZQ{c}{year % 100}.CBT"
        txt = subprocess.run(["curl", "-sSfL", "-m", "30", "-A", "Mozilla/5.0",
                              f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=5d&interval=1d"],
                             check=True, capture_output=True, text=True).stdout
        r = json.loads(txt)["chart"]["result"][0]
        rows.append({"contract": sym, "year": year, "month": i, "price": round(r["indicators"]["quote"][0]["close"][-1], 4),
                     "asof": str(pd.to_datetime(r["timestamp"][-1], unit="s").date())})
    df = pd.DataFrame(rows)
    df.to_csv(CACHE / "fed_funds_futures.csv", index=False)
    return df


def table():
    f = CACHE / "fed_funds_futures.csv"
    px = pd.read_csv(f) if f.exists() else fetch()
    current = pd.read_csv(CACHE / "raw_percent.csv", index_col=0, usecols=["date", "DFF"])["DFF"].dropna().iloc[-1]
    path, err = implied_path({(r.year, r.month): 100 - r.price for r in px.itertuples()}, current)
    step = np.diff(np.concatenate([[current], path]))
    return pd.DataFrame({"meeting": MEETINGS, "rate_after": path, "change_bp": step * 100, "cumulative_bp": (path - current) * 100}), current, np.abs(err).max() * 100, px["asof"].iloc[0]


if __name__ == "__main__":
    t, cur, err, asof = table()
    print(f"Futures as of {asof}; effective fed funds {cur:.2f}%; worst contract misfit {err:.1f}bp")
    print(t.round(2).to_string(index=False))
