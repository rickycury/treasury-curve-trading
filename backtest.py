"""Reprice frozen bonds every day; charge funding, bid-ask, slippage and fees."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

import fly_signal
import rates as R

BELLY_DV01 = 10_000.0
PARTS = ["carry", "roll", "level", "slope", "curvature", "other", "funding", "bidask", "slippage", "fees"]


@dataclass(frozen=True)
class Costs:
    half_spread: float = 0.25     # bp of yield, per leg per side
    slip: float = 0.02            # x 20-day realized daily vol (bp), per leg per side
    fee: float = 2.0              # $ per $1mm face, per leg per side
    repo_spread: float = 0.0005   # longs pay r + this, shorts receive r - this


class Market:
    """Yields, funding and precomputed curves for a fixed set of dates."""

    def __init__(self, yields, funding):
        self.dates = yields.index
        self.tenors = list(yields.columns)
        self.y = yields.values
        self.r = np.asarray(funding, float)
        self.curves = R.Curves(self.tenors, self.y)
        self.cal = (self.dates - self.dates[0]).days.values
        self.vol20 = (yields * 1e4).diff().rolling(20).std().values
        self._cache = {}

    def fly_bp(self, fly):
        return self.y[:, [self.tenors.index(m) for m in fly]] * 1e4


def run_trade(mkt, fly, tr, w, pcs, costs, detail=True):
    """One trade. Returns (entry-to-exit rows, parts by day, total computed from end values, faces)."""
    i0, i1 = tr.fill, tr.exit_fill
    rows = np.arange(i0, i1 + 1)
    prev = rows[:-1]
    age = (mkt.cal[rows] - mkt.cal[i0]) / 365.25
    days = np.diff(mkt.cal[rows])
    cols = [mkt.tenors.index(m) for m in fly]
    dy = np.diff(mkt.y[rows][:, cols], axis=0) * 1e4
    factor = np.einsum("ij,kj->ik", dy, pcs)                                    # days x 3 factor moves, bp
    parts = np.zeros((len(rows), len(PARTS)))
    total, faces = 0.0, []
    for leg, (m, col) in enumerate(zip(fly, cols)):
        cpn = mkt.y[i0, col]
        unit = R.dv01(cpn, cpn, m)
        sign = tr.side * (1 if leg == 1 else -1)
        dv = BELLY_DV01 * (1.0 if leg == 1 else w[0] if leg == 0 else w[1])
        face = sign * dv / unit                               # signed; wings short when side = +1
        faces.append(face)
        v = R.curve_values(mkt.curves, rows, cpn, m, age)
        dv_exit = R.values_at_yield(R.yield_from_value(v[-1:], cpn, m, age[-1:]) + np.array([-5e-5, 5e-5]), cpn, m, np.repeat(age[-1:], 2))
        unit_exit = dv_exit[0] - dv_exit[1]
        # funding on yesterday's dirty value: longs pay r + b, shorts receive r - b
        rate = mkt.r[prev] + np.sign(face) * costs.repo_spread
        fund = -face * v[:-1] * rate * days / 360
        parts[1:, 6] += fund
        for row, u, k in ((0, unit, i0), (-1, unit_exit, i1)):
            parts[row, 7] -= costs.half_spread * abs(face) * u
            parts[row, 8] -= costs.slip * mkt.vol20[k, col] * abs(face) * u
            parts[row, 9] -= costs.fee * abs(face) / 1e6
        total += face * (v[-1] - v[0]) + fund.sum()
        if detail:
            v_aged = R.curve_values(mkt.curves, prev, cpn, m, age[1:])           # old curve, new age
            y_prev = R.yield_from_value(v[:-1], cpn, m, age[:-1])
            carry = R.values_at_yield(y_prev, cpn, m, age[1:]) - v[:-1]
            y_aged = R.yield_from_value(v_aged, cpn, m, age[1:])
            u = R.values_at_yield(y_aged - 5e-5, cpn, m, age[1:]) - R.values_at_yield(y_aged + 5e-5, cpn, m, age[1:])
            curve = v[1:] - v_aged
            fac = -u[:, None] * factor * pcs[:, leg]
            parts[1:, 0] += face * carry
            parts[1:, 1] += face * (v_aged - v[:-1] - carry)
            parts[1:, 2:5] += face * fac
            parts[1:, 5] += face * (curve - fac.sum(1))
        else:
            parts[1:, 5] += face * np.diff(v)
    total += parts[[0, -1], 7:].sum() if len(rows) > 1 else parts[0, 7:].sum()
    return rows, parts, total, faces


def run(mkt, rules=fly_signal.Rules(), costs=Costs(), detail=True, start=None, stop=None):
    """Full backtest. Returns (trades table, daily P&L parts for every date)."""
    ybp = mkt.fly_bp(rules.fly)
    key = (rules.fly, rules.pca_window, rules.z_window)
    if key not in mkt._cache:
        mkt._cache[key] = fly_signal.compute(ybp, rules)
    sig = mkt._cache[key]
    daily = np.zeros((len(mkt.dates), len(PARTS)))
    out = []
    for tr in fly_signal.find_trades(ybp, sig, rules, start, stop):
        w = sig["w"][tr.signal]
        rows, parts, total, faces = run_trade(mkt, rules.fly, tr, w, sig["pcs"][tr.signal], costs, detail)
        assert abs(parts.sum() - total) < 1e-4, "P&L parts do not add up"
        daily[rows] += parts
        out.append({"signal": mkt.dates[tr.signal], "fill": mkt.dates[tr.fill], "exit": mkt.dates[tr.exit_fill],
                    "side": tr.side, "z": sig["z"][tr.signal], "reason": tr.reason, "days": tr.exit_fill - tr.fill,
                    "w1": w[0], "w2": w[1], "face1": faces[0], "face2": faces[1], "face3": faces[2],
                    **dict(zip(PARTS, parts.sum(0))), "pnl": total})
    return pd.DataFrame(out), pd.DataFrame(daily, index=mkt.dates, columns=PARTS)


def max_drawdown(daily_pnl):
    c = np.concatenate([[0.0], np.cumsum(daily_pnl)])
    return float((np.maximum.accumulate(c) - c).max())


def summary(trades, daily, years=None):
    """Headline numbers in $ (belly DV01 $10,000, so $10,000 = 1bp of belly)."""
    d = daily.sum(axis=1).values
    if trades.empty:
        return {"trades": 0, "total": 0.0, "per_trade_bp": 0.0, "hit": np.nan, "max_dd": 0.0, "avg_days": np.nan, "t": 0.0, "sharpe": 0.0}
    p = trades["pnl"]
    return {"trades": len(p), "total": p.sum(), "per_trade_bp": p.mean() / BELLY_DV01, "hit": (p > 0).mean(),
            "max_dd": max_drawdown(d), "avg_days": trades["days"].mean(),
            "t": p.mean() / p.std(ddof=1) * np.sqrt(len(p)) if len(p) > 1 else 0.0,
            "sharpe": d.mean() / d.std(ddof=1) * np.sqrt(250)}


def with_(obj, **kw):
    return replace(obj, **kw)
