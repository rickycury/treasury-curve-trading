# Treasury butterfly tool: specification

**Question.** When the 5-year looks cheap or rich against the 2-year and 10-year, does it come back fast enough to pay for funding, fees and slippage?

This file defines every calculation. Someone should be able to rebuild the results from it without reading the code.

## 1. Data
- FRED daily constant-maturity par yields: 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y (`DGS6MO`...`DGS10`), from 1990-01-02. Drop any day with a missing value in these seven. Convert to decimals once, at load.
- Overnight funding: `SOFR` from 2018-04-03, `DFF` (effective fed funds) before that. Take the latest value on or before each curve date. `DGS3MO` is kept only as a stress alternative.
- **Holdout:** 2015-01-01 onward. The loader cuts it off unless the rules file is locked (section 9).
- These are points on Treasury's fitted curve, not prices of real bonds.

## 2. Curve
1. PCHIP through the seven par yields; read par yields c[n] at 0.5, 1.0, ..., 10.0 years.
2. Bootstrap: `d[n] = (1 - c[n]/2 * sum(d[1..n-1])) / (1 + c[n]/2)`.
3. Between nodes, PCHIP on `-ln d(t)` with `d(0) = 1`.

## 3. Bonds
- Semiannual coupons, par at entry, coupon = the entry-day par yield at that maturity, face fixed at entry.
- Age = calendar days since entry / 365.25. Dirty value = remaining cash flows discounted on that day's curve. No position is held long enough to reach its first coupon (enforced).
- DV01 = value(y - 0.5bp) - value(y + 0.5bp) at the bond's own yield.

## 4. Hedge
- PCA on the covariance of the last 250 daily changes in the three yields, ending on the signal day.
- Solve `w1*PCk[wing1] + w2*PCk[wing2] = PCk[belly]` for k = 1, 2. Weights are DV01 ratios.

## 5. Signal, on day t using data through t
- Spread over the last 120 days (t included), all with day t's weights: `belly - w1*wing1 - w2*wing2`, in bp.
- `z = (last - mean) / sd` (sample sd).
- **Enter** when `|z| > 2`. Direction `s = sign(z)`: +1 buys the belly and sells the wings.
- **Exit signal** on day t, checked in this order:
  1. converged: `s*z < 0.5`
  2. stop (variant only; the main rule has no price stop): the spread at the *entry signal's* weights has moved against the trade by at least 2 entry-signal sds, measured from the fill-day spread
  3. time: 60 trading days (rows of the yield table) since the fill
- **Re-arm:** after a stop or a time exit, no new entry until a day with `|z| <= 2`, counting from the exit signal day.
- One position at a time. **Main rule:** as above with no price stop. **Reported beside it:** the same with the 2 sd stop, and the same with entry at `|z| > 3` and no stop. Exit signals are checked from the fill day onward, using that day's z. A new entry signal may come on the day the old trade's exit fills, or later.

## 6. Execution
- A signal on day t fills at day t+1's yields, both in and out.
- Belly DV01 $10,000 at the fill; wing DV01s are `w * 10,000`. Faces are then frozen.
- A trade still open on the last day of the sample is closed that day and flagged.

## 7. Funding, fees and slippage
- **Funding** per calendar day, on the previous curve day's dirty value: longs pay `r + b`, shorts receive `r - b`, ACT/360, `b` = 5bp. `r` is the previous curve day's rate.
- **Bid-ask** per leg, per side: `h` bp x that leg's DV01. Reported at h = 0.10, 0.25 and 0.50; base 0.25.
- **Slippage** per leg, per side: `0.02 x` the leg tenor's 20-day realized daily vol in bp x its DV01. Exit costs use the exit day's DV01. Costs therefore rise in volatile markets. Vol is the sample sd of the last 20 daily changes through the fill day.
- **Fees** per leg, per side: $2 per $1 million face.
- The 5bp, 0.02 and $2 figures are assumptions, not quotes. All are stress-tested.

## 8. P&L breakdown
For each leg and day, with V(curve, age):
- time = V(yesterday's curve, today's age) - V(yesterday's curve, yesterday's age), split into **carry** (same, at the bond's unchanged own yield) and **roll-down** (the rest)
- curve = V(today's curve, today's age) - V(yesterday's curve, today's age), split into **level**, **slope**, **curvature** (entry-signal PCs x that day's yield changes x -DV01) and **other** (convexity and ageing)
- plus **funding**, **bid-ask**, **slippage**, **fees**. The pieces must sum to the total, which is computed separately from start and end values.
- **Caution:** level and slope mean the entry-day PCA factors, which the hedge cancels by design. If the 2-year, 5-year and 10-year stop moving in those proportions, a plain rise in rates shows up under **curvature**. `note.py` therefore also splits yield P&L into net DV01 x the average yield move, and the rest.

## 9. Testing order
1. Everything below uses 1990-2014 only.
2. Walk-forward: choose parameters on the past, trade the next two years, roll on.
3. Parameter nudges: one at a time, then the full grid. Count every configuration and use that count in the deflated Sharpe ratio.
4. Monte Carlo: random-entry luck test; block bootstrap of daily P&L for drawdown.
5. Entry delay of 0, 1, 2, 3 and 5 days (0 is cheating; it only measures noise).
6. Lock `rules.json` in git. Then `holdout.py` runs 2015 onward **once**, with the variants and costs written in that file, and refuses to run again. The result is also split at 2021-12-06, when Treasury changed its curve-fitting method; that split is descriptive only.

## 10. Realized volatility surface
Annualised standard deviation of daily yield changes (60-day window) by tenor and date. A diagnostic for explaining losses. It does not size or filter trades. It is *realized* volatility: implied volatility needs swaption or futures-option data that is not free.

## 11. Fed pricing (separate from the strategy)
Each fed funds contract implies its month's average rate, 100 - price. All 12 months are solved together for the rate after each meeting, by least squares, with today's effective rate as the starting point.
