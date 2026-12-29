"""Is the edge real? Walk-forward, parameter nudges, Monte Carlo, entry delay. 1990-2014 only."""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

import backtest as B
import data
import fly_signal as F

OUT = Path(__file__).parent / "results"
NO_STOP = 1e9
GRID = {"entry": [1.5, 2.0, 2.5, 3.0], "z_window": [60, 120, 250], "exit": [0.0, 0.5, 1.0],
        "stop_sd": [2.0, 3.0, NO_STOP], "pca_window": [125, 250, 500]}
FLIES = [(2.0, 5.0, 10.0), (2.0, 3.0, 5.0), (2.0, 5.0, 7.0), (3.0, 5.0, 7.0), (3.0, 5.0, 10.0), (5.0, 7.0, 10.0)]
BASE = F.Rules()
WORKERS = 6
_mkt = None


def market():
    global _mkt
    if _mkt is None:
        _mkt = B.Market(*data.load())
    return _mkt


def configs():
    return [F.Rules(**dict(zip(GRID, v))) for v in itertools.product(*GRID.values())]


def grid_row(rules):
    tr, daily = B.run(market(), rules, detail=False)
    return {**{k: getattr(rules, k) for k in GRID}, **B.summary(tr, daily)}, tr[["signal", "exit", "pnl", "days"]], daily.sum(axis=1).values


def deflated_sharpe(daily, trial_sharpes):
    """Chance the true Sharpe beats what the best of N skill-less trials would show (Bailey & Lopez de Prado)."""
    sr, n = daily.mean() / daily.std(ddof=1), len(daily)
    sd, N, g = np.std(trial_sharpes, ddof=1), len(trial_sharpes), 0.5772156649
    hurdle = sd * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    var = 1 - skew(daily) * sr + (kurtosis(daily, fisher=False) - 1) / 4 * sr**2
    return float(norm.cdf((sr - hurdle) * np.sqrt(n - 1) / np.sqrt(var))), float(hurdle * np.sqrt(250))


def walk_forward(cfgs, trades, first_test=2000, step=2, last=2014, min_trades=20):
    """Pick the best past t-stat, trade it for the next two years, repeat."""
    m, rows, all_tr, resume = market(), [], [], 0
    for yr in range(first_test, last + 1, step):
        t0, t1 = pd.Timestamp(yr, 1, 1), pd.Timestamp(min(yr + step, last + 1), 1, 1)
        score = []
        for tr in trades:
            p = tr.loc[tr["exit"] < t0, "pnl"]
            score.append(p.mean() / p.std(ddof=1) * np.sqrt(len(p)) if len(p) >= min_trades else -np.inf)
        k = int(np.argmax(score))
        a, b = m.dates.searchsorted(t0), m.dates.searchsorted(t1)
        tr, _ = B.run(m, cfgs[k], start=max(a, resume), stop=b, detail=False)
        if len(tr):
            resume = m.dates.get_loc(tr["exit"].iloc[-1])
            all_tr.append(tr)
        rows.append({"test_years": f"{yr}-{t1.year - 1}", **{g: getattr(cfgs[k], g) for g in GRID}, "train_t": score[k],
                     "trades": len(tr), "test_bp": tr["pnl"].mean() / 1e4 if len(tr) else np.nan, "test_total": tr["pnl"].sum() if len(tr) else 0.0})
    return pd.DataFrame(rows), pd.concat(all_tr)


def _random_trades(args):
    seed, count, holds = args
    m, g = market(), np.random.default_rng(seed)
    sig = F.compute(m.fly_bp(BASE.fly), BASE)
    out = []
    for _ in range(count):
        h = int(g.choice(holds))
        t = int(g.integers(sig["first"], len(m.dates) - h - 2))
        tr = F.Trade(t, t + 1, t + h, t + 1 + h, int(g.choice([-1, 1])), "random")
        _, parts, total, _ = B.run_trade(m, BASE.fly, tr, sig["w"][t], sig["pcs"][t], B.Costs(), detail=False)
        out.append((total, total - parts[:, 7:].sum()))
    return out


def block_bootstrap(daily, n=5000, block=20, seed=0):
    """Stationary bootstrap of daily P&L: random restarts, average block of `block` days."""
    g, T = np.random.default_rng(seed), len(daily)
    tot, dd = np.empty(n), np.empty(n)
    for i in range(n):
        new = g.random(T) < 1 / block
        new[0] = True
        starts = np.flatnonzero(new)
        run = np.arange(T) - np.repeat(starts, np.diff(np.append(starts, T)))
        idx = (np.repeat(g.integers(0, T, len(starts)), np.diff(np.append(starts, T))) + run) % T
        c = daily[idx].cumsum()
        tot[i], dd[i] = c[-1], (np.maximum(np.maximum.accumulate(c), 0) - c).max()
    return tot, dd


def brief(tr, daily):
    return {k: float(v) for k, v in B.summary(tr, daily).items()}


def main():
    OUT.mkdir(exist_ok=True)
    m, res = market(), {}
    tr0, d0 = B.run(m)
    tr0.to_csv(OUT / "baseline_trades.csv", index=False)
    d0.to_csv(OUT / "baseline_daily.csv")
    res["baseline"] = brief(tr0, d0)
    res["baseline_parts_bp"] = (tr0[B.PARTS].mean() / 1e4).to_dict()
    res["by_reason"] = {k: {"n": len(g), "bp": g["pnl"].mean() / 1e4} for k, g in tr0.groupby("reason")}
    res["cost_levels"] = {str(h): brief(*B.run(m, costs=B.Costs(half_spread=h), detail=False)) for h in (0.1, 0.25, 0.5)}
    res["with_2sd_stop"] = {str(h): brief(*B.run(m, B.with_(BASE, stop_sd=2.0), B.Costs(half_spread=h), detail=False)) for h in (0.0, 0.1, 0.25, 0.5)}
    res["breakeven_bp_per_leg_per_side"] = {}
    for name, r in (("main_no_stop", BASE), ("with_2sd_stop", B.with_(BASE, stop_sd=2.0))):
        p0, p1 = (B.run(m, r, B.Costs(half_spread=h, slip=0), detail=False)[0]["pnl"].mean() for h in (0, 0.1))
        res["breakeven_bp_per_leg_per_side"][name] = p0 / (p0 - p1) * 0.1  # bid-ask plus slippage, all in
    res["all_costs_zero"] = brief(*B.run(m, costs=B.Costs(0, 0, 0, 0), detail=False))
    res["delay"] = {}
    for lag in (0, 1, 2, 3, 5):
        t, d = B.run(m, B.with_(BASE, lag=lag))
        res["delay"][lag] = {**brief(t, d), "before_costs_bp": (t["pnl"] - t[["bidask", "slippage", "fees"]].sum(axis=1)).mean() / 1e4}
    res["funding"] = {f"spread_{b}bp": brief(*B.run(m, costs=B.Costs(repo_spread=b / 1e4), detail=False)) for b in (0, 5, 10, 25)}
    mb = B.Market(*data.load(funding="bill"))
    res["funding"]["bill_rate"] = brief(*B.run(mb, detail=False))
    res["slippage"] = {str(s): brief(*B.run(m, costs=B.Costs(slip=s), detail=False)) for s in (0, 0.02, 0.05)}
    res["flies"] = {}
    for f in FLIES:
        t, d = B.run(m, B.with_(BASE, fly=f))
        res["flies"]["s".join(str(int(x)) for x in f) + "s"] = {**brief(t, d), "before_costs_bp": (t["pnl"] - t[["bidask", "slippage", "fees"]].sum(axis=1)).mean() / 1e4}

    cfgs = configs()
    with ProcessPoolExecutor(WORKERS) as ex:
        out = list(ex.map(grid_row, cfgs, chunksize=9))
        pool = np.array(sum(ex.map(_random_trades, [(s, 1000, tr0["days"].values) for s in range(6)]), []))
    grid = pd.DataFrame([o[0] for o in out])
    grid.to_csv(OUT / "grid.csv", index=False)
    best = int(grid["sharpe"].argmax())
    srs = np.array([o[2].mean() / o[2].std(ddof=1) for o in out])
    dsr, hurdle = deflated_sharpe(out[best][2], srs)
    # The spread of trial Sharpes includes real differences between settings, so also try sampling error alone.
    noise = np.random.default_rng(2).normal(size=len(srs))
    noise = (noise - noise.mean()) / noise.std(ddof=1) / np.sqrt(len(out[best][2]))
    dsr_low, _ = deflated_sharpe(out[best][2], noise)
    res["grid"] = {"configs": len(grid), "profitable": int((grid["total"] > 0).sum()), "median_bp": grid["per_trade_bp"].median(),
                   "best": grid.loc[best].to_dict(), "best_deflated_prob_range": [dsr, dsr_low], "sharpe_hurdle_from_luck": hurdle}
    res["one_at_a_time"] = {k: {str(v): float(grid.loc[(grid[[j for j in GRID if j != k]] == [getattr(BASE, j) for j in GRID if j != k]).all(axis=1) & (grid[k] == v), "per_trade_bp"].iloc[0]) for v in vs} for k, vs in GRID.items()}

    wf, wtr = walk_forward(cfgs, [o[1] for o in out])
    wf.to_csv(OUT / "walk_forward.csv", index=False)
    p = wtr["pnl"]
    res["walk_forward"] = {"trades": len(p), "total": p.sum(), "per_trade_bp": p.mean() / 1e4, "t": p.mean() / p.std(ddof=1) * np.sqrt(len(p)), "windows_positive": int((wf["test_total"] > 0).sum()), "windows": len(wf),
                           "total_without_2008_09": float(wf.loc[wf["test_years"] != "2008-2009", "test_total"].sum())}

    g = np.random.default_rng(1)
    draws = pool[g.integers(0, len(pool), (10000, len(tr0)))].mean(axis=1) / 1e4
    actual_net = tr0["pnl"].mean() / 1e4
    actual_gross = (tr0["pnl"] - tr0[["bidask", "slippage", "fees"]].sum(axis=1)).mean() / 1e4
    gross = tr0["pnl"] - tr0[["bidask", "slippage", "fees"]].sum(axis=1)
    # "before costs" is still after funding, including the 5bp repo spread
    res["luck"] = {"before_costs_t_vs_zero": gross.mean() / gross.std(ddof=1) * np.sqrt(len(gross)), "actual_net_bp": actual_net, "random_net_bp": draws[:, 0].mean(), "p_random_beats_net": float((draws[:, 0] >= actual_net).mean()),
                   "actual_before_costs_bp": actual_gross, "random_before_costs_bp": draws[:, 1].mean(), "p_random_beats_before_costs": float((draws[:, 1] >= actual_gross).mean())}
    np.save(OUT / "luck_draws.npy", draws)
    tot, dd = block_bootstrap(d0.sum(axis=1).values)
    np.save(OUT / "bootstrap.npy", np.column_stack([tot, dd]))
    res["drawdown"] = {"actual": res["baseline"]["max_dd"], "p5": np.percentile(dd, 5), "median": np.median(dd), "p95": np.percentile(dd, 95), "p99": np.percentile(dd, 99), "prob_losing_total": float((tot < 0).mean())}
    (OUT / "insample.json").write_text(json.dumps(res, indent=1, default=float))
    return res, grid, wf


if __name__ == "__main__":
    res, grid, wf = main()
    f = lambda o: {k: f(v) for k, v in o.items()} if isinstance(o, dict) else round(o, 3) if isinstance(o, float) else o
    for k, v in f(res).items():
        print(k, json.dumps(v, default=float) if not isinstance(v, dict) or not any(isinstance(x, dict) for x in v.values()) else "")
        if isinstance(v, dict) and any(isinstance(x, dict) for x in v.values()):
            for a, b in v.items():
                print("   ", a, b)
    print(wf.round(2).to_string())
