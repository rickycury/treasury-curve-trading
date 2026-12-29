"""Realized yield volatility by tenor, date and lookback. A risk diagnostic, never a trading filter."""
import numpy as np
import pandas as pd

import backtest as B


def surface(yields, window=60):
    """Annualised realized vol in bp: dates x tenors."""
    return (yields * 1e4).diff().rolling(window).std() * np.sqrt(250)


def cone(yields, windows=(20, 60, 120, 250)):
    """Latest realized vol: lookback x tenor."""
    return pd.DataFrame({w: surface(yields, w).iloc[-1] for w in windows}).T


def pnl_by_regime(trades, yields, tenor=5.0, window=60):
    """Trades grouped by how volatile the belly was on the signal day (thirds of the trades)."""
    v = surface(yields, window)[tenor].reindex(trades["signal"]).values
    g = pd.qcut(v, 3, labels=["calm", "normal", "volatile"])
    t = trades.assign(vol=v, before_costs=trades["pnl"] - trades[["bidask", "slippage", "fees"]].sum(axis=1))
    return t.groupby(g, observed=True).agg(trades=("pnl", "size"), vol_bp=("vol", "mean"), net_bp=("pnl", lambda x: x.mean() / B.BELLY_DV01),
                                           before_costs_bp=("before_costs", lambda x: x.mean() / B.BELLY_DV01), worst_bp=("pnl", lambda x: x.min() / B.BELLY_DV01))
