"""Download, clean and cache public rates data. Decimals everywhere after load."""
import io, json, subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
CACHE = ROOT / "data"
TENORS = {"DGS6MO": 0.5, "DGS1": 1.0, "DGS2": 2.0, "DGS3": 3.0, "DGS5": 5.0, "DGS7": 7.0, "DGS10": 10.0}
FUNDING = ["DGS3MO", "DFF", "SOFR"]
START = "1990-01-02"
HOLDOUT = pd.Timestamp("2015-01-01")
SOFR_START = pd.Timestamp("2018-04-03")


def fetch(series):
    # FRED drops requests that claim to be a browser, so use curl's own identity.
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    txt = subprocess.run(["curl", "-sSfL", "-m", "60", url], check=True, capture_output=True, text=True).stdout
    s = pd.read_csv(io.StringIO(txt), index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
    return s.rename(series)


def download():
    CACHE.mkdir(exist_ok=True)
    raw = pd.concat([fetch(s) for s in list(TENORS) + FUNDING], axis=1).sort_index().loc[START:]
    raw.index.name = "date"
    raw.to_csv(CACHE / "raw_percent.csv")
    (CACHE / "source.json").write_text(json.dumps(
        {"source": "FRED fredgraph.csv", "downloaded": datetime.now().isoformat(timespec="seconds"),
         "last_date": str(raw.index[-1].date())}, indent=1))
    return raw


def rules_are_locked():
    """True only if rules.json is marked final and the whole project is committed with no changes."""
    f = ROOT / "rules.json"
    if not f.exists() or json.loads(f.read_text()).get("final") is not True:
        return False
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    tracked, status = git("ls-files", "--error-unmatch", "rules.json"), git("status", "--porcelain")
    return tracked.returncode == 0 and status.returncode == 0 and not status.stdout.strip()


def load(holdout=False, funding="overnight"):
    """Return (yields, funding_rate): yields is dates x tenors in decimals."""
    f = CACHE / "raw_percent.csv"
    raw = pd.read_csv(f, index_col=0, parse_dates=True) if f.exists() else download()
    if holdout:
        # Once the one-time run is on record there is nothing left to protect.
        if not (rules_are_locked() or (ROOT / "results" / "holdout.json").exists()):
            raise PermissionError("Holdout is sealed: set final=true in rules.json and commit everything first.")
    else:
        raw = raw.loc[raw.index < HOLDOUT]
    y = raw[list(TENORS)].dropna() / 100
    y.columns = [TENORS[c] for c in y.columns]
    if funding == "overnight":
        r = raw["DFF"].where(raw.index < SOFR_START, raw["SOFR"])
    elif funding == "bill":
        r = raw["DGS3MO"]
    else:
        raise ValueError(funding)
    r = (r.dropna() / 100).reindex(raw.index.union(y.index)).ffill().reindex(y.index)
    assert r.notna().all() and np.isfinite(y.values).all()
    return y, r


if __name__ == "__main__":
    download()
    y, r = load()
    print(f"{len(y)} in-sample days, {y.index[0].date()} to {y.index[-1].date()}")
    print("rows dropped for gaps:", int(pd.read_csv(CACHE / 'raw_percent.csv', index_col=0, parse_dates=True)[list(TENORS)].dropna(how='all').loc[:'2014'].shape[0] - len(y)))
