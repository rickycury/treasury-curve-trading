# Treasury 2s5s10s butterfly: a backtest that fails its own test

When the 5-year Treasury looks cheap or rich against the 2-year and 10-year, does the gap close fast enough to pay for funding, fees and slippage?

No. I set the rules on 1990–2014 data, committed them along with a written prediction, and then ran 2015–2026 once. The strategy lost 3.27bp per trade in that test. It lost money even before trading costs.

![Dashboard, Performance page](results/dashboard_performance.png)

## Start here

| If you have | Open |
|---|---|
| 2 minutes | [`dashboard.html`](dashboard.html): download it and open it in a browser. It needs no install and no internet. |
| 5 minutes | [`note.pdf`](note.pdf): a two-page trade note on the current signal, and why I would not take it. |
| Longer | [`SPEC.md`](SPEC.md): every formula and rule. [`HOLDOUT.md`](HOLDOUT.md): the record of the one-time test. |

## Results

Average net result per trade in basis points (bp) of the 5-year yield, where 1bp is $10,000. Bid-ask is 0.25bp per leg each way.

| Rule | 1990–2014 | 2015–2026 | 2015–2026 before trading costs | Trades in the test |
|---|---:|---:|---:|---:|
| **Main rule, no stop** | −0.38 | **−3.27** | −1.76 | 49 |
| With a stop-loss | −1.00 | −2.71 | −1.20 | 57 |
| Extreme signals only | +2.48 | −3.48 | −1.97 | 14 |

The main rule lost $1.60 million in the test. I had predicted a loss after costs, but not before them.

### Why it fails

The edge was thinner than the costs. In 1990–2014 the rule broke even at 0.28bp per leg each way, and I assumed about 0.37bp for bid-ask and slippage together. Part of it couldn't be traded: waiting one day to trade cut the 1990–2014 gain before costs from 2.5bp to 1.2bp.

The hedge also broke when rates moved. The worst trade lost 40.7bp. Its hedge was fitted to a year when the 2-year moved much less than the 5-year, which left the trade betting on falling rates just before yields rose 112bp on average.

Most of the damage is recent. Before trading costs, the rule made 0.04bp per trade from 2015 to early December 2021, then lost an average of 4.37bp on the 20 trades after that. Treasury changed how it fits the curve that same month, and the Fed started raising rates soon after. I can't separate the two with this data.

### What the 1990–2014 stress tests said

Of 324 parameter settings, 95 made money. Walk-forward testing made 0.62bp per trade, but it lost money once 2008–2009 was taken out. The rule did beat random entries, which turned out to be no protection against what came next.

## How it works

1. Load daily Treasury par yields from FRED, 6-month to 10-year, starting in 1990.
2. Interpolate the par yields and bootstrap a discount curve.
3. Run PCA on the last 250 days of yield changes, then size the 2-year and 10-year legs to cancel level and slope moves.
4. Enter when the hedged 5-year is more than 2 standard deviations from its 120-day average. Exit when it is back within 0.5, or after 60 trading days.
5. Fill at the next day's yields, freeze the bonds, and reprice them every day.
6. Charge bid-ask, fees, slippage that rises with volatility, and funding with a repo spread.

![Dashboard, Volatility page](results/dashboard_volatility.png)

## Run it

You need Python 3.9 to 3.12. If `python3 --version` shows something newer, use `python3.12` in the first command instead. I tested these steps from a clean copy on macOS with Python 3.9. The data is included, so you only download the Python packages.

From the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To check it, run the tests and then rebuild the dashboard. The dashboard build replays the main rule on both periods and stops if any trade or P&L figure differs from the saved record.

```bash
python -m pytest -q
python dashboard.py
```

To rebuild everything else, run these in order. The charts need files that the first step makes.

```bash
python robustness.py
python charts.py
python note.py
```

Each step takes seconds on a recent laptop, and the tests take about 15. The saved tables should come back unchanged. Git will list two files as changed even though their content is the same: `results/vol_surface.html` gets a new random ID each time, and `note.pdf` gets a new date stamp.

The one-time test won't run again. `python holdout.py` stops and points you to the saved result. I did that on purpose: once you change a rule after seeing 2015–2026, you can't test it fairly on those years.

You can download the latest yields from FRED with `python data.py`, but `dashboard.py` will refuse to build once there are new days in the data. The last trade was still open on 28 December 2026, so new data changes how it ends. To get the included files back, run `git checkout data`.

## Files

| File | What it does |
|---|---|
| `rates.py` | Bond prices, DV01, the curve, PCA and hedge weights |
| `fly_signal.py` | The z-score, and the entry and exit rules |
| `backtest.py` | Daily repricing, funding, costs and the P&L breakdown |
| `robustness.py` | Walk-forward, parameter nudges and Monte Carlo, on 1990–2014 only |
| `holdout.py`, `rules.json` | The one-time 2015–2026 test and the rules it was locked to |
| `vol.py` | Realized volatility by maturity and date |
| `fed.py` | The rate path implied by fed funds futures, used in the note |
| `data.py`, `data/` | The FRED download, and the saved copy used here |
| `charts.py`, `note.py`, `dashboard.py` | Build the charts, the note and the dashboard |
| `test_*.py` | 35 tests, including bond prices checked against QuantLib and a check that signals never use future data |
| `results/` | Every saved trade, table and chart |

## What this cannot tell you

- The yields are points on Treasury's fitted curve, not traded prices. Real bonds have their own prices, funding rates and gaps.
- The bid-ask, slippage, fee and repo figures are my estimates, not quotes. The dashboard lets you compare three bid-ask levels.
- I've used up 2015–2026 as a test. Any improvement needs new data or a different market.
- This is one trade idea. It shows that this rule loses on this butterfly, not that every curve trade does.

## Sources

Yields and funding rates: FRED, Federal Reserve Bank of St. Louis (`DGS6MO` to `DGS10`, `DGS3MO`, `DFF`, `SOFR`). Fed funds futures: Yahoo Finance's unofficial feed. Fed meeting dates: federalreserve.gov. Dashboard fonts: Geist and Geist Mono, under the [SIL Open Font License](fonts/OFL.txt).

Research on public data. Not investment advice.
