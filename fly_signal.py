"""Rolling PCA hedge, z-score of the hedged spread, and the entry/exit rules."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rules:
    fly: tuple = (2.0, 5.0, 10.0)
    pca_window: int = 250
    z_window: int = 120
    entry: float = 2.0
    exit: float = 0.5
    max_hold: int = 60
    stop_sd: float = 1e9  # no price stop in the main rule; 2.0 is the reported variant
    lag: int = 1


@dataclass(frozen=True)
class Trade:
    signal: int  # row numbers into the yield table
    fill: int
    exit_signal: int
    exit_fill: int
    side: int    # +1 = long belly, short wings
    reason: str


def rolling_mean_cov(x, window):
    """Mean and sample covariance of the last `window` rows, for every row (NaN until full)."""
    n, k = x.shape
    x0 = x.mean(0)  # centring only protects precision; it cancels out of the result
    xc = x - x0
    c1 = np.vstack([np.zeros(k), xc.cumsum(0)])
    c2 = np.concatenate([np.zeros((1, k, k)), np.einsum("ni,nj->nij", xc, xc).cumsum(0)])
    mean, cov = np.full((n, k), np.nan), np.full((n, k, k), np.nan)
    m = (c1[window:] - c1[:-window]) / window
    s2 = c2[window:] - c2[:-window]
    mean[window - 1:] = m + x0
    cov[window - 1:] = (s2 - window * np.einsum("ni,nj->nij", m, m)) / (window - 1)
    return mean, cov


def compute(yields_bp, rules):
    """yields_bp: days x 3 (wing, belly, wing). Everything on row t uses rows <= t only."""
    y = np.asarray(yields_bp, float)
    n = len(y)
    first = max(rules.pca_window, rules.z_window - 1)
    _, dcov = rolling_mean_cov(np.diff(y, axis=0), rules.pca_window)
    dcov = np.concatenate([np.full((1, 3, 3), np.nan), dcov])  # row t = changes ending on day t
    pcs = np.full((n, 3, 3), np.nan)
    _, vec = np.linalg.eigh(dcov[first:])
    v = np.swapaxes(vec[:, :, ::-1], 1, 2).copy()              # rows = PC1, PC2, PC3
    v[:, 0] *= np.sign(v[:, 0].sum(1))[:, None]
    v[:, 1:] *= np.sign(v[:, 1:, 2:])
    pcs[first:] = v
    w = np.full((n, 2), np.nan)
    w[first:] = np.linalg.solve(v[:, :2][:, :, [0, 2]], v[:, :2, 1][:, :, None])[:, :, 0]
    b = np.column_stack([-w[:, 0], np.ones(n), -w[:, 1]])
    mean, cov = rolling_mean_cov(y, rules.z_window)
    sd = np.sqrt(np.einsum("ni,nij,nj->n", b, cov, b))
    z = (np.einsum("ni,ni->n", b, y - mean)) / sd
    return {"w": w, "pcs": pcs, "sd": sd, "z": z, "b": b, "first": first}


def find_trades(yields_bp, sig, rules, start=None, stop=None):
    """Walk forward one day at a time. start/stop bound the ENTRY signal rows."""
    y, z, sd, b = np.asarray(yields_bp, float), sig["z"], sig["sd"], sig["b"]
    n, last = len(y), len(y) - 1
    t = max(sig["first"], start or 0)
    stop = n if stop is None else stop
    armed, out = True, []
    while t < stop and t + rules.lag < last:
        if abs(z[t]) <= rules.entry:
            armed = True
            t += 1
            continue
        if not armed:
            t += 1
            continue
        side, fill = int(np.sign(z[t])), t + rules.lag
        spread = np.einsum("ij,j->i", y[fill:], b[t])
        x, reason = fill, "end"
        while x <= last:
            if side * z[x] < rules.exit:
                reason = "converged"
            elif side * (spread[x - fill] - spread[0]) >= rules.stop_sd * sd[t]:
                reason = "stop"
            elif x - fill >= rules.max_hold:
                reason = "time"
            if reason != "end":
                break
            x += 1
        x_fill = x + rules.lag
        if x_fill > last:
            x, x_fill, reason = min(x, last), last, "end"
        out.append(Trade(t, fill, x, x_fill, side, reason))
        if reason in ("stop", "time"):
            armed = bool((np.abs(z[x:x_fill]) <= rules.entry).any())
        if x_fill == last:
            break
        t = max(x_fill, t + 1)
    return out
