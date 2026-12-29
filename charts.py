"""In-sample charts for the note. Writes to results/."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap

import backtest as B
import robustness as Q
import vol

BLUE, ORANGE, INK, MUTED, GRIDC, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.titlelocation": "left", "axes.titlesize": 12, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(Q.OUT / name)
    plt.close(fig)


def main():
    m = Q.market()
    yields = pd.DataFrame(m.y, m.dates, m.tenors)
    tr, daily = B.run(m)
    res = json.loads((Q.OUT / "insample.json").read_text())
    sig = m._cache[((2.0, 5.0, 10.0), 250, 120)]

    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(m.dates, sig["z"], color=BLUE, lw=0.8)
    for k in (-2, 2):
        ax.axhline(k, color=MUTED, lw=1, ls="--")
    ax.set(title="2s5s10s z-score: above +2 the 5-year is cheap, below -2 it is rich", ylabel="standard deviations")
    save(fig, "zscore.png")

    costs = daily[["bidask", "slippage", "fees"]].sum(axis=1)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for s, c, lab in (((daily.sum(axis=1) - costs), BLUE, "before trading costs"), (daily.sum(axis=1), ORANGE, "after trading costs")):
        line = s.cumsum() / 1e6
        ax.plot(line, color=c, lw=1.6, label=lab)
    ax.axhline(0, color=AXIS, lw=1)
    ax.legend(frameon=False, loc="lower left")
    ax.set(title="Trading costs turn a small gain into a loss (1990-2014)", ylabel="cumulative P&L, $ million")
    save(fig, "equity.png")

    parts = tr[B.PARTS].mean() / 1e4
    fig, ax = plt.subplots(figsize=(8, 3.8))
    order = list(parts.index)[::-1]
    ax.barh(order, parts[order], color=[BLUE if parts[k] >= 0 else ORANGE for k in order], height=0.62)
    for i, k in enumerate(order):
        ax.text(parts[k] + (0.03 if parts[k] >= 0 else -0.03), i, f"{parts[k]:+.2f}", va="center", ha="left" if parts[k] >= 0 else "right", color=INK, fontsize=9)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_xlim(-1.4, 1.2)
    ax.grid(axis="y", visible=False)
    ax.set(title=f"Where the average trade's {parts.sum():+.2f}bp comes from", xlabel="bp of belly DV01 per trade")
    save(fig, "pnl_parts.png")

    grid = pd.read_csv(Q.OUT / "grid.csv")
    g = grid[(grid["exit"] == 0.5) & (grid["pca_window"] == 250)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    lim = g["per_trade_bp"].abs().max()
    for ax, (st, lab) in zip(axes, ((2.0, "stop at 2 sd"), (3.0, "stop at 3 sd"), (Q.NO_STOP, "no stop"))):
        s = g[g["stop_sd"] == st]
        pv, n = s.pivot(index="entry", columns="z_window", values="per_trade_bp"), s.pivot(index="entry", columns="z_window", values="trades")
        ax.imshow(pv, cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]):
                ax.text(j, i, f"{pv.iloc[i, j]:+.1f}\n({int(n.iloc[i, j])})", ha="center", va="center", color=INK, fontsize=8)
        ax.set_xticks(range(3), pv.columns)
        ax.set_yticks(range(4), pv.index)
        ax.grid(False)
        ax.set(title=lab, xlabel="z-score window, days")
    axes[0].set_ylabel("entry threshold")
    fig.suptitle("Net bp per trade (number of trades): gains show up only in scattered, low-count cells", x=0.01, ha="left", fontsize=12)
    save(fig, "nudges.png")

    draws, boot = np.load(Q.OUT / "luck_draws.npy"), np.load(Q.OUT / "bootstrap.npy")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, x, act, t, xl in ((axes[0], draws[:, 1], res["luck"]["actual_before_costs_bp"], "Random entries, before costs", "average bp per trade"),
                              (axes[1], boot[:, 1] / 1e6, res["drawdown"]["actual"] / 1e6, "Reshuffled history: worst drawdown", "$ million")):
        ax.hist(x, bins=50, color="#84b9f3", edgecolor="white", linewidth=0.4)
        ax.axvline(act, color=ORANGE, lw=2)
        ax.text(act, ax.get_ylim()[1] * 0.97, " actual", color=INK, va="top")
        ax.set(title=t, xlabel=xl, yticks=[])
        ax.grid(False)
    save(fig, "monte_carlo.png")

    s = vol.surface(yields).dropna().iloc[::21]
    X, Y = np.meshgrid(s.columns, s.index.year + s.index.dayofyear / 365.25)
    fig = plt.figure(figsize=(9, 5.6))
    ax = fig.add_subplot(projection="3d")
    sf = ax.plot_surface(Y, X, s.values, cmap=SEQ, rstride=1, cstride=1, linewidth=0, antialiased=True)
    ax.view_init(32, -58)
    ax.set(xlabel="year", ylabel="tenor, years", zlabel="bp per year", title="Realized yield volatility, 60-day window")
    fig.colorbar(sf, shrink=0.55, pad=0.1, label="bp per year")
    fig.savefig(Q.OUT / "vol_surface.png", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    f = go.Figure(go.Surface(x=[str(d.date()) for d in s.index], y=[f"{t:g}Y" for t in s.columns], z=s.values.T,
                             colorscale=[[0, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]], colorbar_title="bp/yr",
                             hovertemplate="%{x}<br>%{y}: %{z:.0f} bp/yr<extra></extra>"))
    f.update_layout(title="Realized yield volatility by tenor (60-day window)", scene=dict(xaxis_title="", yaxis_title="tenor", zaxis_title="bp per year"), height=720)
    f.write_html(Q.OUT / "vol_surface.html", include_plotlyjs=True)
    reg = vol.pnl_by_regime(tr, yields)
    reg.to_csv(Q.OUT / "vol_regimes.csv")
    print(reg.round(2))


if __name__ == "__main__":
    main()
