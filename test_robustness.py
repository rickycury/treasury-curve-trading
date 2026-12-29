import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import backtest as B
import fly_signal as F
import robustness as Q
from test_backtest import synthetic


def test_bootstrap_keeps_a_constant_series_constant():
    tot, dd = Q.block_bootstrap(np.full(300, 2.0), n=50)
    assert (tot == 600).all() and (dd == 0).all()
    tot, dd = Q.block_bootstrap(np.full(300, -2.0), n=50)
    assert (dd == 600).all()  # drawdown counts from the zero start


def test_deflated_sharpe_against_hand_formula():
    d = np.random.default_rng(0).normal(0.05, 1, 4000)
    trials = np.random.default_rng(1).normal(0, 0.01, 100)
    p, hurdle = Q.deflated_sharpe(d, trials)
    h = np.std(trials, ddof=1) * (0.42278434 * norm.ppf(0.99) + 0.57721566 * norm.ppf(1 - 1 / (100 * np.e)))
    assert hurdle == pytest.approx(h * np.sqrt(250), rel=1e-6)
    assert p == pytest.approx(norm.cdf((d.mean() / d.std(ddof=1) - h) * np.sqrt(3999)), abs=0.02)


def test_walk_forward_choice_ignores_everything_after_the_cutoff(monkeypatch):
    m = synthetic(5, revert=0.05)
    monkeypatch.setattr(Q, "_mkt", m)
    cfgs = [F.Rules(entry=1.5), F.Rules(entry=2.0), F.Rules(entry=2.5)]
    trades = [B.run(m, c, detail=False)[0][["signal", "exit", "pnl", "days"]] for c in cfgs]
    kw = dict(first_test=2003, step=1, last=2005, min_trades=3)
    a, _ = Q.walk_forward(cfgs, trades, **kw)
    poisoned = [t.assign(pnl=t["pnl"].where(t["exit"] < pd.Timestamp("2003-01-01"), g * 1e6)) for g, t in zip((9, -9, 5), trades)]
    b, tr = Q.walk_forward(cfgs, poisoned, **kw)
    assert a.loc[0, ["entry", "train_t"]].tolist() == b.loc[0, ["entry", "train_t"]].tolist()
    assert (tr["signal"] >= "2003-01-01").all() and (tr["fill"].values[1:] >= tr["exit"].values[:-1]).all()
