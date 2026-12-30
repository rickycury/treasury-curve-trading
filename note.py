"""Builds note.pdf. Every number in the text is computed here from saved results or the yield table."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import backtest as B
import charts as C  # shared chart style
import data
import fed
import fly_signal as F
import rates as R

OUT, D = data.ROOT / "results", ["signal", "fill", "exit"]
LEGS = [2.0, 5.0, 10.0]
COST = ["bidask", "slippage", "fees"]


def split_yield_pnl(t, bp):
    """After-the-fact split of yield-only P&L (bp of belly DV01): average rate move x net DV01, and the rest."""
    d = (bp.reindex(t["exit"]).values - bp.reindex(t["fill"]).values)
    net = t["side"].values * (1 - t["w1"].values - t["w2"].values)  # + = net long duration
    total = -t["side"].values * (d[:, 1] - t["w1"].values * d[:, 0] - t["w2"].values * d[:, 2])
    parallel = -net * d.mean(axis=1)
    return pd.DataFrame({"net": net, "avg_move": d.mean(axis=1), "total": total, "parallel": parallel, "shape": total - parallel}, index=t.index)


def numbers():
    y, r = data.load(holdout=True)
    bp = y[LEGS] * 1e4
    a = pd.read_csv(OUT / "baseline_trades.csv", parse_dates=D)
    h = pd.read_csv(OUT / "holdout_trades_guide_rule.csv", parse_dates=D)
    n = {"in": json.loads((OUT / "insample.json").read_text()), "ho": json.loads((OUT / "holdout.json").read_text())["results"]}
    sp = split_yield_pnl(h, bp)
    n["parallel_share"] = sp["parallel"].sum() / sp["total"].sum()
    w = h["pnl"].idxmin()
    n["worst"] = {**h.loc[w].to_dict(), **{f"s_{k}": v for k, v in sp.loc[w].items()}}
    n["parallel_share_rest"] = sp["parallel"].drop(w).sum() / sp["total"].drop(w).sum()
    si = split_yield_pnl(a, bp)
    n["in_parallel"], n["in_yield"] = si["parallel"].mean(), si["total"].mean()
    k = bp.index.get_loc(h.loc[w, "signal"])
    n["worst"]["vol2"], n["worst"]["vol5"] = (np.diff(bp.values[k - 250:k + 1], axis=0).std(axis=0, ddof=1)[:2])
    f, _, _, n["fed_asof"] = fed.table()
    n["fed_sep"] = f.loc[f["meeting"].astype(str) == "2027-09-15", "cumulative_bp"].iloc[0]
    late = h["signal"] >= "2021-12-06"
    gross = (h["pnl"] - h[COST].sum(axis=1)) / 1e4
    n["early_gross"], n["late_gross"], n["late_n"] = gross[~late].mean(), gross[late].mean(), int(late.sum())
    n["early_net"], n["late_net"] = h.loc[~late, "pnl"].mean() / 1e4, h.loc[late, "pnl"].mean() / 1e4
    n["ho_time"] = h.loc[h["reason"] == "time", "pnl"].agg(["size", "mean"]).tolist()
    n["ho_conv"] = h.loc[h["reason"] == "converged", "pnl"].agg(["size", "mean"]).tolist()
    # live signal = the last trade, still open when the data ends
    t = h.iloc[-1]
    assert t["reason"] == "end"
    s = F.compute(bp.values, F.Rules())
    i, f = bp.index.get_loc(t["signal"]), bp.index.get_loc(t["fill"])
    b = s["b"][i]
    lv = lambda k: float(np.einsum("i,i->", bp.values[k], b))
    mean = lv(i) - s["z"][i] * s["sd"][i]
    n["z"] = pd.Series(s["z"], bp.index)
    n["live"] = {**t.to_dict(), "z_now": s["z"][-1], "last": bp.index[-1], "fill_spread": lv(f), "now_spread": lv(len(bp) - 1),
                 "target": mean + 0.5 * t["side"] * s["sd"][i], "stop": lv(f) + t["side"] * 2 * s["sd"][i], "cost": -t[COST].sum(),
                 "yields": bp.values[f] / 100, "yields_now": bp.values[-1] / 100}
    c = R.Curves(list(y.columns), y.values)
    stat = 0.0
    for m, d, sg in zip(LEGS, (t["w1"], 1.0, t["w2"]), (-1, 1, -1)):
        k = y[m].iloc[-1]
        face = t["side"] * sg * d * 1e4 / R.dv01(k, k, m)
        stat += face * (R.curve_values(c, [len(y) - 1], k, m, 30 / 365.25)[0] - 1 - (r.iloc[-1] + np.sign(face) * 5e-4) * 30 / 360)
    n["live"]["static30"] = stat
    return n, a, h, bp


def figures(n, a, h, bp):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    z = n["z"].iloc[-250:]
    fig, ax = plt.subplots(figsize=(7.2, 1.55))
    ax.plot(z, color=C.BLUE, lw=1.6)
    for k in (-2, 2):
        ax.axhline(k, color=C.MUTED, lw=1, ls="--")
    ax.plot([n["live"]["signal"]], [n["live"]["z"]], "o", ms=7, color=C.ORANGE, mec="white", mew=1.5)
    ax.annotate("this signal", (n["live"]["signal"], n["live"]["z"]), xytext=(-8, -4), textcoords="offset points", ha="right", va="top", fontsize=8, color=C.INK)
    ax.set_ylim(min(z.min(), -2) - 1.6, max(z.max(), 2) + 0.5)
    ax.set(title="Figure 1. 2s5s10s z-score, past year: above +2 the 5-year is cheap, below –2 it is rich", ylabel="std. deviations")
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(interval=2))
    fig.tight_layout()
    fig.savefig(OUT / "note_fig1.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 2.05))
    t = pd.concat([a, h]).sort_values("exit")
    for s, c, lab in ((t["pnl"] - t[COST].sum(axis=1), C.BLUE, "before trading costs"), (t["pnl"], C.ORANGE, "after trading costs")):
        ax.step(t["exit"], s.cumsum() / 1e6, where="post", color=c, lw=1.7, label=lab)
    ax.axvline(data.HOLDOUT, color=C.MUTED, lw=1, ls="--")
    ax.axhline(0, color=C.AXIS, lw=0.8)
    ax.set_ylim(top=1.85)
    ax.text(data.HOLDOUT, ax.get_ylim()[1], "  sealed test starts", color=C.MUTED, va="top", fontsize=8)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.set(title="Figure 2. The gain before costs stopped growing, then reversed", ylabel="closed P&L, $ million")
    fig.tight_layout()
    fig.savefig(OUT / "note_fig2.png", dpi=220)
    plt.close(fig)

    w = n["worst"]
    p = bp.loc[w["fill"]:w["exit"]]
    d = p.values - p.values[0]
    par = -w["s_net"] * d.mean(axis=1)
    tot = -w["side"] * (d[:, 1] - w["w1"] * d[:, 0] - w["w2"] * d[:, 2])
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    for s, c, lab in ((par, C.ORANGE, "rates rising (net long DV01)"), (tot - par, C.BLUE, "the belly bet itself")):
        ax.plot(p.index, s, color=c, lw=1.8, label=lab)
    ax.axhline(0, color=C.AXIS, lw=0.8)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.set(title="Figure 3. The worst trade lost mostly on the level of rates, not on the 5-year", ylabel="bp of belly DV01")
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator())
    fig.tight_layout()
    fig.savefig(OUT / "note_fig3.png", dpi=220)
    plt.close(fig)


def sg(x, d=2):
    return f"{'+' if x > 0 else '–' if round(x, d) < 0 else ''}{abs(x):.{d}f}"


def build():
    n, a, h, bp = numbers()
    figures(n, a, h, bp)
    I, H, L, W = n["in"], n["ho"], n["live"], n["worst"]
    g = H["guide_rule"]["0.25"]
    ink, mut = colors.HexColor(C.INK), colors.HexColor(C.MUTED)
    P = ParagraphStyle("p", fontName="Helvetica", fontSize=9, leading=11.5, textColor=ink, spaceAfter=3.5)
    BL = ParagraphStyle("b", parent=P, leftIndent=11, bulletIndent=1, spaceAfter=2)
    H1 = ParagraphStyle("h1", parent=P, fontName="Helvetica-Bold", fontSize=15.5, leading=18, spaceAfter=2)
    H2 = ParagraphStyle("h2", parent=P, fontName="Helvetica-Bold", fontSize=10.8, leading=13, spaceBefore=5, spaceAfter=2)
    SM = ParagraphStyle("s", parent=P, fontSize=7.6, leading=9.6, textColor=mut)
    para, bul = lambda x, s=P: Paragraph(x, s), lambda x: Paragraph(x, BL, bulletText="•")

    def table(rows, widths, bold_row=None):
        st = [("FONT", (0, 0), (-1, -1), "Helvetica", 8.4), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.4), ("TEXTCOLOR", (0, 0), (-1, -1), ink),
              ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("LINEBELOW", (0, 0), (-1, 0), 0.7, mut), ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(C.GRIDC)),
              ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6)]
        if bold_row:
            st.append(("FONT", (0, bold_row), (-1, bold_row), "Helvetica-Bold", 8.4))
        return Table(rows, colWidths=[x * inch for x in widths], style=TableStyle(st), hAlign="LEFT", spaceBefore=2, spaceAfter=6)

    act = lambda f: f"{'Buy' if f > 0 else 'Sell'} ${abs(f) / 1e6:.1f}m"
    gain = L["side"] * (L["fill_spread"] - L["target"])
    dv = [L["w1"] * 1e4, 1e4, L["w2"] * 1e4]
    ins = {"guide_rule": I["cost_levels"]["0.25"], "with_2sd_stop": I["with_2sd_stop"]["0.25"]}
    z3 = I["one_at_a_time"]["entry"]["3.0"]
    row = lambda name, k, i_bp: [name, sg(i_bp), sg(H[k]["0.25"]["per_trade_bp"]), sg(H[k]["0.25"]["before_costs_bp"]), f"{H[k]['0.25']['trades']:.0f}", f"{H[k]['0.25']['hit']:.0%}"]
    tr = I["by_reason"]
    S = [
        para("The 5-year looks rich, but I would not sell it", H1),
        para(f"Ricardo Cury, {L['last']:%B %Y}<br/>US Treasury 2s5s10s butterfly. Data to {L['last']:%d %B %Y}. Backtest research on public data; not investment advice.", SM),
        para("1. The call", H2),
        para(f"<b>No trade over the next three months.</b> The model says to sell the 5-year against the 2-year and 10-year. I would pass. The same rule lost "
             f"{abs(g['per_trade_bp']):.1f}bp per trade in a sealed 2015–2026 test, and it lost money even before trading costs."),
        para("2. Why it looks mispriced", H2),
        para(f"Hedged against level and slope moves, the 5-year yield was {abs(L['z']):.1f} standard deviations below its 120-day average on {L['signal']:%d %B}, which made the 5-year look expensive. "
             f"It has not come back: the gap is still {abs(L['z_now']):.1f} standard deviations. Since entry the 2-year is up {(L['yields_now'][0] - L['yields'][0]) * 100:.0f}bp, "
             f"the 5-year {(L['yields_now'][1] - L['yields'][1]) * 100:.0f}bp and the 10-year {(L['yields_now'][2] - L['yields'][2]) * 100:.0f}bp. "
             f"Fed funds futures price about {n['fed_sep']:.0f}bp of rate rises by September. "
             "I think a 120-day average is a poor guide to fair value while the market is repricing the Fed, because the 5-year moves to a new level and the average only catches up later."),
        Image(str(OUT / "note_fig1.png"), 6.9 * inch, 6.9 * inch * 1.55 / 7.2),
        para("3. The trade I am passing on", H2),
        table([["Leg", "Position", "DV01", "Entry yield", "Yield now"]] +
              [[f"{m:.0f}-year", act(L[f"face{k + 1}"]), f"${dv[k]:,.0f}", f"{L['yields'][k]:.2f}%", f"{L['yields_now'][k]:.2f}%"] for k, m in enumerate(LEGS)],
              [1.0, 1.4, 1.1, 1.2, 1.2]),
        bul(f"<b>Target:</b> hedged spread from {sg(L['fill_spread'], 1)}bp at entry to {sg(L['target'], 1)}bp, a gain of {gain:.1f}bp or about ${round(gain * 1e4, -2):,.0f}. It is now {sg(L['now_spread'], 1)}bp."),
        bul(f"<b>Cost:</b> about ${round(L['cost'], -2):,.0f} in and out for bid-ask, slippage and fees. <b>That is {L['cost'] / (gain * 1e4):.0%} of the target.</b>"),
        bul(f"<b>Carry:</b> about ${round(L['static30'], -2):,.0f} over 30 days if the curve does not move, after funding."),
        bul(f"<b>Exit:</b> the rule has no price stop, so a trade that never comes back closes after 60 trading days. A stop two standard deviations away would sit at {sg(L['stop'], 1)}bp. The evidence on stops is mixed, though: adding one made the rule worse in 1990–2014 and slightly less bad in 2015–2026."),
        para("4. The evidence", H2),
        para("I tuned and stress-tested the rule on 1990–2014 only, committed it along with a written prediction, and then ran 2015–2026 once. Costs are 0.25bp of bid-ask per leg each way, plus fees, funding, and slippage that rises with volatility."),
        table([["Net bp per trade", "1990–2014", "2015–2026", "before costs*", "trades", "winners"],
               row("Main rule", "guide_rule", ins["guide_rule"]["per_trade_bp"]), row("With a stop-loss", "with_2sd_stop", ins["with_2sd_stop"]["per_trade_bp"]),
               row("Extreme signals only", "extreme_entry", z3)], [1.7, 1.0, 1.0, 1.1, 0.8, 0.8], bold_row=1),
        para(f"*2015–2026, after funding but before bid-ask, slippage and fees. The main rule lost ${abs(g['total']) / 1e6:.2f}m in the test on $10,000 of 5-year DV01. "
             "I had predicted a loss after costs, but not before them.", SM),
        Image(str(OUT / "note_fig2.png"), 6.9 * inch, 6.9 * inch * 2.05 / 7.2),
        para("Why it fails", H2),
        para(f"The edge was thinner than the costs. In 1990–2014 the rule broke even at {I['breakeven_bp_per_leg_per_side']['main_no_stop']:.2f}bp per leg each way, and I assumed about 0.37bp all in. "
             f"Part of it could not be traded: waiting one day to trade cut the 1990–2014 gain before costs from {I['delay']['0']['before_costs_bp']:.1f}bp to {I['delay']['1']['before_costs_bp']:.1f}bp. "
            "These yields are points on a fitted curve, so some of the snap-back is probably fitting noise."),
        para(f"Coming back was not enough either. In the test, the {n['ho_conv'][0]:.0f} trades that reached the exit level still averaged {sg(n['ho_conv'][1] / 1e4, 1)}bp, "
            f"and the {n['ho_time'][0]:.0f} that ran out of time averaged {sg(n['ho_time'][1] / 1e4, 1)}bp."),
        para(f"The hedge also broke when rates moved. The worst trade ({W['fill']:%B %Y} to {W['exit']:%B %Y}) lost {abs(W['pnl']) / 1e4:.0f}bp, a quarter of the total. Its wing weights summed to {W['w1'] + W['w2']:.2f}, "
            f"because they were fitted to a year when the 2-year moved only {W['vol2']:.1f}bp a day against {W['vol5']:.1f}bp for the 5-year. That left the trade net long about ${round(W['s_net'] * 1e4, -2):,.0f} of DV01 while yields rose {W['s_avg_move']:.0f}bp on average."),
        Image(str(OUT / "note_fig3.png"), 6.9 * inch, 6.9 * inch * 1.9 / 7.2),
        para(f"Yield moves only, split after the fact. They cost {abs(W['s_total']):.0f}bp; carry, roll-down and convexity gave some back, for a net loss of {abs(W['pnl']) / 1e4:.0f}bp after costs.", SM),
        para(f"It was not just that trade. Net DV01 exposure explains {n['parallel_share']:.0%} of the test's losses from yield moves, or {n['parallel_share_rest']:.0%} without the worst trade. "
             f"In 1990–2014 the same exposure helped: it supplied {n['in_parallel']:.1f}bp of the {n['in_yield']:.1f}bp average gain from yield moves. So part of what looked like an edge in the 5-year was a bet on rates."),
        para(f"Most of the damage is recent. Before costs, the rule averaged {sg(n['early_gross'])}bp per trade from 2015 to early December 2021 and {sg(n['late_gross'])}bp on the {n['late_n']} trades since. "
             "Treasury changed its curve-fitting method that month, a few months before the Fed began raising rates, and I cannot separate the two with this data."),
        para("What would have warned me", H2),
        para(f"Three signs were there before 2015: the break-even cost, the one-day delay test, and the trades that ran out of time ({tr['time']['n']} of {I['baseline']['trades']:.0f}, averaging {sg(tr['time']['bp'], 1)}bp). "
             f"A fourth was there on the day of the worst trade: its wing weights added up to well over 1. The luck test did <i>not</i> warn me. Random entries beat the rule's 1990–2014 result before costs only {I['luck']['p_random_beats_before_costs']:.1%} of the time, "
             "but passing that test was no protection against a change in regime. I only found the hedge problem after seeing the results, so capping net DV01 is an idea to test on new data, not a fix I can claim."),
        para("5. What would prove me wrong", H2),
        para(f"On this trade, I am wrong if the spread reaches {sg(L['target'], 1)}bp within the 60-day limit and the gain beats about ${round(L['cost'], -2):,.0f} of costs. "
             f"On the rule, new signals after {L['last']:%B %Y} would have to average more than their costs. At about four trades a year that would take years, so I would test it across several butterflies. "
             "On the data, prices of actual bonds or futures would have to show that the snap-back can be captured on the day, at all-in costs near 0.1bp per leg."),
    ]
    SimpleDocTemplate(str(data.ROOT / "note.pdf"), pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch, topMargin=0.5 * inch, bottomMargin=0.45 * inch,
                      title="2s5s10s butterfly: why I would not sell the 5-year", author="Ricardo Cury").build(S)
    return n


if __name__ == "__main__":
    n = build()
    print({k: v for k, v in n.items() if k not in ("in", "ho")})
