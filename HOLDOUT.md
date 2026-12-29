# Holdout result: 2015-01-01 to 2026-12-28

Run once on 2026-12-29, after the rules were committed in `28a2980`. Nothing was changed afterwards.

| Net bp per trade, 0.25bp bid-ask | 1990-2014 | 2015-2026 | Holdout trades | Holdout before trading costs |
|---|---|---|---|---|
| **Main: guide's rule, no stop** | -0.38 | **-3.27** | 49 | -1.76 |
| With a 2 sd stop | -1.00 | -2.71 | 57 | -1.20 |
| Extreme entry, z above 3 | +2.48 | -3.48 | 14 | -1.97 |

Main rule: total -$1,604,454 on $10,000 belly DV01, hit rate 29%, worst drawdown $1.63M, 95% range -5.2 to -1.3bp per trade.

**Prediction.** `rules.json` said the main rule would lose after costs. Right on direction, far too mild on size: the small in-sample gain before costs (+1.24bp) did not survive either.

**When it lost.**
- 2015 to December 2021: about zero before costs (+0.04bp), -1.40bp after.
- From 2021-12-06: -4.37bp before costs, -6.00bp after, on 20 trades. Treasury's method change and the start of the Fed hiking cycle came almost together, so this data cannot separate them.
- The two worst trades (entered December 2021 and October 2022, both short the 5-year) made up 39% of the loss. Without them the average is still about -2.1bp.

**Checks.** P&L parts add up to the total; a separate yield-only calculation correlates 0.998 with the curve P&L; no missing days. The last trade was still open and was closed at the final date, as the spec says.

**Consequence.** 2015-2026 is now used. A rule changed because of this result cannot be called out-of-sample on the same years.
