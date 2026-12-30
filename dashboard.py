"""Builds dashboard.html: one self-contained page, no server and no network.

The backtest is replayed with the locked rules to get daily P&L. The replay must match the
saved trade files exactly, so this can never show results that differ from the recorded ones.
"""
import base64
import json

import numpy as np
import pandas as pd

import backtest as B
import data
import fly_signal as F

ROOT, OUT = data.ROOT, data.ROOT / "results"
DATES = ["signal", "fill", "exit"]


def replay():
    """Main rule on both periods: trades, daily P&L parts, z-score, yields."""
    spec = json.loads((ROOT / "rules.json").read_text())
    kw = spec["variants"][spec["primary"]]
    rules, costs = F.Rules(**{**kw, "fly": tuple(kw["fly"])}), B.Costs(**spec["costs"])
    y_in, r_in = data.load()
    y, r = data.load(holdout=True)
    m = B.Market(y, r)
    t0, d0 = B.run(B.Market(y_in, r_in), rules, costs)
    t1, d1 = B.run(m, rules, costs, start=m.dates.searchsorted(data.HOLDOUT))
    for t, name in ((t0, "baseline_trades.csv"), (t1, "holdout_trades_guide_rule.csv")):
        saved = pd.read_csv(OUT / name, parse_dates=DATES)
        assert len(saved) == len(t) and (saved[DATES] == t[DATES]).all().all(), f"{name}: trades differ from the record"
        assert np.allclose(saved[["w1", "w2", "pnl"] + B.PARTS], t[["w1", "w2", "pnl"] + B.PARTS], atol=0.01), f"{name}: P&L differs"
    daily = d0.reindex(y.index, fill_value=0.0) + d1
    z = F.compute(m.fly_bp(rules.fly), rules)["z"]
    return pd.concat([t0.assign(test=0), t1.assign(test=1)], ignore_index=True), daily, z, y


def payload():
    t, daily, z, y = replay()
    row = {k: y.index.get_indexer(t[k]) for k in DATES}
    bp = np.rint(y.values * 1e4).astype(int)
    assert np.abs(bp - y.values * 1e4).max() < 1e-6  # FRED quotes whole basis points
    trades = [{"s": int(row["signal"][i]), "f": int(row["fill"][i]), "x": int(row["exit"][i]), "side": int(q.side), "z": round(q.z, 3),
               "why": q.reason, "w": [round(q.w1, 4), round(q.w2, 4)], "face": [round(q.face1), round(q.face2), round(q.face3)],
               "p": [round(getattr(q, k), 2) for k in B.PARTS], "test": int(q.test)} for i, q in enumerate(t.itertuples())]
    saved = json.loads((OUT / "holdout.json").read_text())
    ins = json.loads((OUT / "insample.json").read_text())
    variants = [["Main rule: no stop", ins["baseline"], saved["results"]["guide_rule"]["0.25"]],
                ["With a stop-loss", ins["with_2sd_stop"]["0.25"], saved["results"]["with_2sd_stop"]["0.25"]]]
    grid = pd.read_csv(OUT / "grid.csv")
    g = grid[(grid["entry"] == 3) & (grid["exit"] == 0.5) & (grid["pca_window"] == 250) & (grid["z_window"] == 120) & (grid["stop_sd"] > 100)]
    assert len(g) == 1
    variants.append(["Extreme signals only", g.iloc[0].to_dict(), saved["results"]["extreme_entry"]["0.25"]])
    c = ["bidask", "slippage", "fees"]
    return {"dates": [d.strftime("%Y%m%d") for d in y.index], "tenors": list(y.columns),
            "y0": bp[0].tolist(), "dy": np.diff(bp, axis=0).ravel().tolist(), "z": [None if np.isnan(v) else round(v, 2) for v in z],
            "gross": daily.drop(columns=c).sum(axis=1).round(1).tolist(), "bidask": daily["bidask"].round(1).tolist(),
            "other": daily[["slippage", "fees"]].sum(axis=1).round(1).tolist(), "parts": B.PARTS, "trades": trades,
            "split": int(y.index.searchsorted(data.HOLDOUT)), "commit": saved["commit"][:7],
            "variants": [[n, round(a["per_trade_bp"], 2), int(a["trades"]), round(b["per_trade_bp"], 2), int(b["trades"])] for n, a, b in variants]}


def main():
    b64 = lambda f: base64.b64encode((ROOT / "fonts" / f).read_bytes()).decode()
    page = (ROOT / "dashboard_template.html").read_text()
    blob = json.dumps(payload(), separators=(",", ":"), allow_nan=False)
    for k, v in (("%%SANS%%", b64("geist-latin.woff2")), ("%%MONO%%", b64("geist-mono-latin.woff2")), ("%%DATA%%", blob)):
        assert page.count(k) == 1, k
        page = page.replace(k, v)
    (ROOT / "dashboard.html").write_text(page)
    print(f"dashboard.html {len(page) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
