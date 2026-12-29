"""The one-time 2015+ test. Reads its rules from rules.json, refuses to run twice."""
import json
import subprocess
from datetime import datetime

import backtest as B
import data
import fly_signal as F

RESULT = data.ROOT / "results" / "holdout.json"


def evaluate(mkt, spec, start):
    """Run every pre-declared variant at every pre-declared cost level, entries from `start` on."""
    out, row = {}, mkt.dates.searchsorted(start)
    for name, kw in spec["variants"].items():
        rules = F.Rules(**{**kw, "fly": tuple(kw["fly"])})
        out[name] = {}
        for h in spec["half_spreads"]:
            tr, daily = B.run(mkt, rules, B.Costs(**{**spec["costs"], "half_spread": h}), start=row)
            if tr.empty:
                out[name][str(h)] = {"trades": 0}
                continue
            costs = tr[["bidask", "slippage", "fees"]].sum(axis=1)
            out[name][str(h)] = {**{k: float(v) for k, v in B.summary(tr, daily.iloc[row:]).items()},
                                 "before_costs_bp": float((tr["pnl"] - costs).mean() / B.BELLY_DV01)}
            if h == spec["costs"]["half_spread"]:
                tr.to_csv(RESULT.parent / f"holdout_trades_{name}.csv", index=False)
    return out


def main():
    if RESULT.exists():
        raise SystemExit("The holdout has already been run. See results/holdout.json.")
    y, r = data.load(holdout=True)  # raises unless the rules are final and the git tree is clean
    spec = json.loads((data.ROOT / "rules.json").read_text())
    res = {"run_at": datetime.now().isoformat(timespec="seconds"), "last_date": str(y.index[-1].date()),
           "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=data.ROOT, capture_output=True, text=True).stdout.strip(),
           "rules": spec, "results": evaluate(B.Market(y, r), spec, data.HOLDOUT)}
    RESULT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["results"], indent=1))


if __name__ == "__main__":
    main()
