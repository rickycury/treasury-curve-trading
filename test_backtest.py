import numpy as np
import pandas as pd
import pytest

import backtest as B
import fly_signal as F
import rates as R

TEN = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
FREE = B.Costs(0, 0, 0, 0)


def synthetic(seed, n=1500, revert=0.0, bump=0.7):
    """Smooth curve from slow level/slope factors, plus a belly bump that is a random walk (revert=0) or mean-reverting."""
    g = np.random.default_rng(seed)
    t = np.array(TEN)
    lvl, slp = 500 + np.cumsum(g.normal(0, 5, n)) * 0.8, 100 + np.cumsum(g.normal(0, 3, n))
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = x[i - 1] * (1 - revert) + g.normal(0, bump)
    y = lvl[:, None] + slp[:, None] * np.log(t / 2) / np.log(5) + x[:, None] * np.exp(-((t - 5) / 2) ** 2)
    idx = pd.bdate_range("2000-01-03", periods=n)
    return B.Market(pd.DataFrame(y / 1e4, idx, TEN), pd.Series(0.05, idx))


def test_rolling_signal_equals_brute_force():
    m = synthetic(1)
    r = F.Rules()
    y = m.fly_bp(r.fly)
    s = F.compute(y, r)
    for t in (250, 700, 1499):
        pcs, _ = R.pca(np.diff(y[t - 250:t + 1], axis=0))
        w = R.hedge_weights(pcs)
        sp = y[t - 119:t + 1] @ np.array([-w[0], 1, -w[1]])
        assert s["w"][t] == pytest.approx(w, rel=1e-6)
        assert s["z"][t] == pytest.approx((sp[-1] - sp.mean()) / sp.std(ddof=1), rel=1e-5)
        assert abs(s["pcs"][t]) == pytest.approx(abs(pcs), abs=1e-6)


def test_no_lookahead():
    """Scrambling the future must not change any trade that finished before it."""
    m = synthetic(2)
    cut = 900
    y2 = pd.DataFrame(m.y.copy(), m.dates, TEN)
    y2.iloc[cut:] += np.random.default_rng(9).normal(0, 0.003, (len(y2) - cut, 7)).cumsum(0) * 0.1
    a, _ = B.run(m)
    b, _ = B.run(B.Market(y2, pd.Series(0.05, m.dates)))
    done = lambda d: d[d["exit"] < m.dates[cut]].reset_index(drop=True)
    assert len(done(a)) > 3
    pd.testing.assert_frame_equal(done(a), done(b))


def test_parts_sum_to_independent_total_and_daily_matches_trades():
    tr, daily = B.run(synthetic(3))
    assert tr[B.PARTS].sum(axis=1).values == pytest.approx(tr["pnl"].values, abs=1e-4)
    assert daily.values.sum() == pytest.approx(tr["pnl"].sum(), abs=1e-3)


def one_trade(y, funding, side, costs, hold=30, w=(0.5, 0.6)):
    idx = pd.bdate_range("2000-01-03", periods=len(y))
    m = B.Market(pd.DataFrame(y, idx, TEN), pd.Series(funding, idx))
    tr = F.Trade(24, 25, 24 + hold, 25 + hold, side, "converged")
    return m, B.run_trade(m, (2.0, 5.0, 10.0), tr, np.array(w), np.eye(3), costs)


def test_unchanged_flat_curve_earns_only_yield_and_pays_only_funding():
    m, (rows, parts, total, faces) = one_trade(np.full((80, 7), 0.05), 0.04, 1, FREE)
    p = dict(zip(B.PARTS, parts.sum(0)))
    days = m.cal[rows[-1]] - m.cal[rows[0]]
    net = sum(faces)
    assert p["roll"] == pytest.approx(0, abs=1e-3)
    assert abs(p["level"]) + abs(p["slope"]) + abs(p["curvature"]) + abs(p["other"]) < 1e-3
    assert p["carry"] == pytest.approx(net * (1.025 ** (2 * days / 365.25) - 1), rel=1e-9)
    assert p["funding"] == pytest.approx(-net * 0.04 * days / 360, rel=1e-2)


def test_costs_match_hand_calculation():
    _, (_, parts, _, faces) = one_trade(np.full((80, 7), 0.05), 0.05, 1, B.Costs(0.25, 0, 2, 0))
    p = dict(zip(B.PARTS, parts.sum(0)))
    assert parts[0, 7] == pytest.approx(-0.25 * 10_000 * (1 + 0.5 + 0.6))  # entry
    assert p["bidask"] == pytest.approx(2 * -0.25 * 21_000, rel=0.03)      # exit DV01 is a little smaller
    assert p["fees"] == pytest.approx(-2 * 2 * sum(abs(f) for f in faces) / 1e6)


def test_sides_are_mirror_images_before_costs():
    y = synthetic(4, 200).y
    a, b = one_trade(y, 0.04, 1, FREE)[1], one_trade(y, 0.04, -1, FREE)[1]
    assert a[2] == pytest.approx(-b[2])


def test_belly_rally_pays_the_long_belly():
    y = np.full((80, 7), 0.05)
    y[40:, 4] -= 0.0001  # 5-year yield falls 1bp after entry
    p = dict(zip(B.PARTS, one_trade(y, 0.05, 1, FREE)[1][1].sum(0)))
    assert p["slope"] == pytest.approx(10_000, rel=0.05)  # identity "PCs": column 1 is the belly


def test_synthetic_curve_hedges_like_a_real_one():
    m = synthetic(0)
    w = F.compute(m.fly_bp((2.0, 5.0, 10.0)), F.Rules())["w"][250:]
    assert (w > 0.2).all() and (w < 1.2).all()


def curve_pnl(revert, seeds):
    out = []
    for s in seeds:
        t, _ = B.run(synthetic(s, revert=revert), costs=FREE)
        out += list(t[["level", "slope", "curvature", "other"]].sum(axis=1) / 1e4)
    return np.array(out)


def test_engine_finds_nothing_in_a_random_walk_and_something_in_real_reversion():
    none, real = curve_pnl(0.0, range(12)), curve_pnl(0.10, range(4))
    t = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(len(x))
    assert abs(t(none)) < 2.5
    assert t(real) > 5


# ---------- hand-worked execution, funding and cost cases ----------
def test_funding_spread_hurts_both_sides():
    m, (rows, parts, _, f) = one_trade(np.full((80, 7), 0.05), 0.04, 1, B.Costs(0, 0, 0, 0.0005))
    free = one_trade(np.full((80, 7), 0.05), 0.04, 1, FREE)[1][1]
    days = m.cal[rows[-1]] - m.cal[rows[0]]
    extra = parts[:, 6].sum() - free[:, 6].sum()
    assert extra == pytest.approx(-sum(abs(x) for x in f) * 0.0005 * days / 360, rel=0.01)


def test_slippage_uses_vol_known_at_the_fill():
    y = np.full((80, 7), 0.05)
    y[:26] += np.random.default_rng(0).normal(0, 0.0005, (26, 1))  # noisy up to the fill on row 25
    y[26:] += 0.004                                                # huge move the day after
    parts = one_trade(y, 0.05, 1, B.Costs(0, 0.02, 0, 0))[1][1]
    v = np.std(np.diff(y[5:26, 0]) * 1e4, ddof=1)                  # last 20 changes through row 25
    assert parts[0, 8] == pytest.approx(-0.02 * v * 10_000 * 2.1, rel=1e-6)


def script(z, spread=None, sd=1.0, **kw):
    """Run the entry/exit rules on a hand-written z path and belly spread."""
    z = np.asarray(z, float)
    n = len(z)
    y = np.zeros((n, 3))
    y[:, 1] = 0 if spread is None else spread
    sig = {"z": z, "sd": np.full(n, sd), "b": np.tile([0.0, 1.0, 0.0], (n, 1)), "first": 0}
    return F.find_trades(y, sig, B.with_(F.Rules(), **{"stop_sd": 2.0, **kw}))


def test_fill_is_next_day_in_and_out():
    t = script([0, 2.5, 2.2, 1.0, 0.4, 0, 0, 0])[0]
    assert (t.signal, t.fill, t.exit_signal, t.exit_fill, t.side, t.reason) == (1, 2, 4, 5, 1, "converged")


def test_short_side_and_overshoot_converge():
    t = script([0, -2.5, -2.2, 1.5, 0, 0, 0])[0]
    assert (t.side, t.exit_signal, t.reason) == (-1, 3, "converged")


def test_stop_measured_from_fill_and_rearm_blocks_reentry():
    z = [0, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 1.9, 2.5, 0, 0, 0]
    tr = script(z, spread=[0, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8])
    assert (tr[0].fill, tr[0].exit_signal, tr[0].reason) == (2, 4, "stop")  # 8 - 6 = 2 sd
    assert tr[1].signal == 8                                                # waits for |z| <= 2 on row 7


def test_time_exit():
    t = script([0] + [2.5] * 20, max_hold=5)[0]
    assert (t.fill, t.exit_signal, t.exit_fill, t.reason) == (2, 7, 8, "time")
    assert len(script([0] + [2.5] * 20, max_hold=5)) == 1                   # never re-armed
