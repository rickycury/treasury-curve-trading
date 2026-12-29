"""Curve, bond math, PCA and hedge weights. Every formula here should be derivable by hand."""
import numpy as np
from scipy.interpolate import PchipInterpolator

GRID = np.arange(1, 21) / 2  # 0.5, 1.0, ..., 10.0 years
BP = 1e-4


# ---------- bonds priced from a yield ----------
def cash_flow_times(maturity, age=0.0):
    """Years until each remaining semiannual payment."""
    t = np.arange(1, int(round(maturity * 2)) + 1) / 2 - age
    return t[t > 1e-9]


def price(coupon, ytm, maturity, age=0.0):
    """Dirty value per $1 face. A payment t years away is discounted by (1 + y/2)^(-2t)."""
    t = cash_flow_times(maturity, age)
    cf = np.full(len(t), coupon / 2)
    cf[-1] += 1
    return float(cf @ (1 + ytm / 2) ** (-2 * t))


def dv01(coupon, ytm, maturity, age=0.0):
    """Dollar change per $1 face for a 1bp fall in yield (half a bp each side)."""
    return price(coupon, ytm - BP / 2, maturity, age) - price(coupon, ytm + BP / 2, maturity, age)


def modified_duration(coupon, ytm, maturity, age=0.0):
    """-(1/P) dP/dy = sum(t * PV of payment) / (1 + y/2) / P."""
    t = cash_flow_times(maturity, age)
    cf = np.full(len(t), coupon / 2)
    cf[-1] += 1
    pv = cf * (1 + ytm / 2) ** (-2 * t)
    return float((t @ pv) / (1 + ytm / 2) / pv.sum())


def convexity(coupon, ytm, maturity, age=0.0):
    """(1/P) d2P/dy2 = sum(t * (t + 1/2) * PV) / (1 + y/2)^2 / P."""
    t = cash_flow_times(maturity, age)
    cf = np.full(len(t), coupon / 2)
    cf[-1] += 1
    pv = cf * (1 + ytm / 2) ** (-2 * t)
    return float(((t * (t + 0.5)) @ pv) / (1 + ytm / 2) ** 2 / pv.sum())


# ---------- curve ----------
def bootstrap(par):
    """Par yields on GRID (last axis) -> discount factors, one maturity at a time."""
    par = np.asarray(par, float)
    d = np.zeros_like(par)
    annuity = np.zeros(par.shape[:-1])
    for n in range(par.shape[-1]):
        c = par[..., n] / 2
        d[..., n] = (1 - c * annuity) / (1 + c)
        annuity = annuity + d[..., n]
    return d


class Curves:
    """Discount curves for many dates at once. `yields` is dates x tenors, in decimals."""

    def __init__(self, tenors, yields):
        yields = np.atleast_2d(np.asarray(yields, float))
        self.par = PchipInterpolator(np.asarray(tenors, float), yields, axis=1)(GRID)
        self.nodes = bootstrap(self.par)
        x = np.concatenate([[0.0], GRID])
        nld = np.concatenate([np.zeros((len(yields), 1)), -np.log(self.nodes)], axis=1)
        self.coef = PchipInterpolator(x, nld, axis=1).c  # (4, 20 intervals, dates)

    def discount(self, day, t):
        """Discount factors for row numbers `day` and times `t` (broadcast together)."""
        day, t = np.broadcast_arrays(np.asarray(day), np.asarray(t, float))
        k = np.clip((t * 2 + 1e-12).astype(int), 0, 19)
        u = t - k / 2
        c = self.coef[:, k, day]
        return np.exp(-(((c[0] * u + c[1]) * u + c[2]) * u + c[3]))

    def zero(self, day, t):
        """Continuously compounded zero rate."""
        return -np.log(self.discount(day, t)) / np.asarray(t, float)


def curve_values(curves, day, coupon, maturity, age):
    """Dirty value per $1 face for matching arrays of days and ages. No coupon may have been paid."""
    day, age = np.atleast_1d(day), np.atleast_1d(np.asarray(age, float))
    assert (age < 0.5).all(), "a coupon would have been paid"
    t = np.arange(1, int(round(maturity * 2)) + 1) / 2
    cf = np.full(len(t), coupon / 2)
    cf[-1] += 1
    return np.einsum("ij,j->i", curves.discount(day[:, None], t[None, :] - age[:, None]), cf)


def yield_from_value(value, coupon, maturity, age):
    """Newton solve for the yield; arrays of values and ages."""
    value, age = np.atleast_1d(value), np.atleast_1d(np.asarray(age, float))
    t = np.arange(1, int(round(maturity * 2)) + 1)[None, :] / 2 - age[:, None]
    cf = np.full(t.shape[1], coupon / 2)
    cf[-1] += 1
    y = np.full(len(value), float(coupon))
    for _ in range(12):
        pv = cf * (1 + y[:, None] / 2) ** (-2 * t)
        step = (pv.sum(1) - value) / ((t * pv).sum(1) / (1 + y / 2))
        y = y + step
        if np.abs(step).max() < 1e-14:
            break
    return y


def values_at_yield(y, coupon, maturity, age):
    """Vectorised `price` for arrays of yields and ages."""
    y, age = np.atleast_1d(y), np.atleast_1d(np.asarray(age, float))
    t = np.arange(1, int(round(maturity * 2)) + 1)[None, :] / 2 - age[:, None]
    cf = np.full(t.shape[1], coupon / 2)
    cf[-1] += 1
    return np.einsum("ij,j->i", (1 + y[:, None] / 2) ** (-2 * t), cf)


# ---------- PCA and hedge ----------
def pca(changes):
    """Eigenvectors of the covariance (rows = PC1, PC2, ...) and share of variance.
    Signs: PC1 raises yields on average; later PCs raise the longest tenor."""
    val, vec = np.linalg.eigh(np.cov(np.asarray(changes).T))
    order = np.argsort(val)[::-1]
    pcs, share = vec[:, order].T, val[order] / val.sum()
    pcs[0] *= np.sign(pcs[0].sum())
    for k in range(1, len(pcs)):
        pcs[k] *= np.sign(pcs[k][-1]) or 1.0
    return pcs, share


def hedge_weights(pcs):
    """Wing DV01s per unit of belly DV01, so PC1 and PC2 moves cancel. Columns: wing, belly, wing."""
    return np.linalg.solve(pcs[:2][:, [0, 2]], pcs[:2][:, 1])
