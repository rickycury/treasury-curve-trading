import numpy as np
import pytest

import rates as R


@pytest.mark.parametrize("m,expected", [(2, 0.019039), (5, 0.044913), (10, 0.081757)])
def test_guide_reference_numbers(m, expected):
    assert R.price(0.04, 0.04, m) * 100 == pytest.approx(100, abs=1e-10)
    assert R.dv01(0.04, 0.04, m) * 100 == pytest.approx(expected, abs=5e-7)


def test_hand_worked_one_year_bond():
    # 4% coupon at 4%: PVs are .02/1.02 and 1.02/1.02^2
    pv1, pv2 = 0.02 / 1.02, 1.02 / 1.02**2
    assert R.modified_duration(0.04, 0.04, 1) == pytest.approx((0.5 * pv1 + 1.0 * pv2) / 1.02)
    assert R.convexity(0.04, 0.04, 1) == pytest.approx((0.5 * 1.0 * pv1 + 1.0 * 1.5 * pv2) / 1.02**2)


@pytest.mark.parametrize("c,y,m,age", [(0.04, 0.04, 5, 0), (0.03, 0.055, 10, 0.2), (0.07, 0.02, 2, 0.1)])
def test_duration_and_convexity_match_finite_differences(c, y, m, age):
    p, h = R.price(c, y, m, age), 1e-4
    up, dn = R.price(c, y + h, m, age), R.price(c, y - h, m, age)
    assert R.modified_duration(c, y, m, age) == pytest.approx((dn - up) / (2 * h) / p, rel=1e-5)
    assert R.convexity(c, y, m, age) == pytest.approx((up + dn - 2 * p) / h**2 / p, rel=1e-4)


@pytest.mark.parametrize("c,y,m", [(0.04, 0.04, 2), (0.025, 0.061, 5), (0.08, 0.015, 10)])
def test_against_quantlib(c, y, m):
    ql = pytest.importorskip("QuantLib")
    start = ql.Date(15, 5, 2020)
    ql.Settings.instance().evaluationDate = start
    sched = ql.Schedule(start, start + ql.Period(m, ql.Years), ql.Period(ql.Semiannual), ql.NullCalendar(),
                        ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False)
    dc = ql.ActualActual(ql.ActualActual.ISMA, sched)
    bond = ql.FixedRateBond(0, 100.0, sched, [c], dc)
    rate = ql.InterestRate(y, dc, ql.Compounded, ql.Semiannual)
    assert R.price(c, y, m) * 100 == pytest.approx(bond.dirtyPrice(y, dc, ql.Compounded, ql.Semiannual), abs=1e-8)
    assert R.modified_duration(c, y, m) == pytest.approx(ql.BondFunctions.duration(bond, rate, ql.Duration.Modified), abs=1e-8)
    assert R.convexity(c, y, m) == pytest.approx(ql.BondFunctions.convexity(bond, rate), abs=1e-7)


TEN = [0.5, 1, 2, 3, 5, 7, 10]
STEEP = np.array([0.01, 0.013, 0.02, 0.025, 0.033, 0.038, 0.042])


def test_flat_curve_gives_flat_zeros():
    c = R.Curves(TEN, np.full((1, 7), 0.05))
    t = np.array([0.5, 1.3, 4.0, 9.7])
    assert c.zero(0, t) == pytest.approx(2 * np.log(1.025), abs=1e-10)


def test_par_bonds_reprice_to_par_and_curve_is_sane():
    c = R.Curves(TEN, STEEP[None])
    for m, y in zip(TEN[2:], STEEP[2:]):
        assert R.curve_values(c, 0, y, m, 0.0)[0] == pytest.approx(1, abs=1e-12)
    d = c.discount(0, np.linspace(0, 10, 2001))
    assert d[0] == 1 and (np.diff(d) < 0).all()  # positive forwards everywhere


def test_yield_round_trip():
    ages = np.array([0.0, 0.1, 0.24])
    y = np.array([0.03, 0.045, 0.06])
    v = R.values_at_yield(y, 0.04, 5, ages)
    assert v[1] == pytest.approx(R.price(0.04, 0.045, 5, 0.1))
    assert R.yield_from_value(v, 0.04, 5, ages) == pytest.approx(y, abs=1e-12)


def test_pca_recovers_planted_factors_and_hedge_cancels_them():
    rng = np.random.default_rng(0)
    level, slope = np.array([1, 1.1, 1.0]), np.array([-1, 0.05, 1.0])
    x = rng.normal(size=(5000, 1)) * 6 * level + rng.normal(size=(5000, 1)) * 2 * slope + rng.normal(size=(5000, 3)) * 0.05
    pcs, share = R.pca(x)
    assert (pcs[0] > 0).all() and pcs[1][0] < 0 < pcs[1][2]
    w = R.hedge_weights(pcs)
    fly = np.array([-w[0], 1, -w[1]])
    assert pcs[:2] @ fly == pytest.approx(0, abs=1e-12)
    assert abs(level @ fly) < 0.01 and abs(slope @ fly) < 0.01


def test_guide_notional_example():
    face = lambda m, d: d / R.dv01(0.04, 0.04, m) / 1e6
    assert face(5, 10_000) == pytest.approx(22, abs=0.5)
    assert face(2, 5_300) == pytest.approx(28, abs=0.5)
    assert face(10, 5_900) == pytest.approx(7, abs=0.5)
