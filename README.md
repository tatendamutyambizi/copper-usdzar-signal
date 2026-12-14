# Copper and the rand: does a copper rally predict a stronger USD/ZAR?

An event study and backtest of a simple cross-asset idea, built for a university quantitative research programme. **Result: not enough evidence of an edge.**

## Hypothesis

If copper futures rise more than 5% over 4 weeks, then USD/ZAR will fall over the next 4 weeks, because higher export prices improve South Africa's terms of trade and a thin emerging-market currency adjusts with a lag.

**Null hypothesis:** the average 4-week change in USD/ZAR after a copper rally above 5% is no different from the average over any normal 4-week window.

| Setting | Value |
|---|---|
| Trigger | Copper futures (`HG=F`) |
| Trade | USD/ZAR (`ZAR=X`), short USD/ZAR (long the rand) |
| Frequency | Weekly (Friday close) |
| Signal | Copper up 5% or more over 4 weeks |
| Hold | 4 weeks |
| Costs | 5 bps per trade |
| Data | Yahoo Finance, 2005 to December 2026 (1,144 weeks) |

The settings were frozen before testing and not tuned afterwards.

## Result

The rule fired 266 times, which is about 70 independent episodes because the events overlap heavily.

| Test | Result |
|---|---|
| Average 4-week return after an event (for the short) | +0.18% |
| Average over all 4-week windows | -0.46% |
| Hit rate after an event | 59% |
| t-stat against zero | 0.75 |
| Net Sharpe after 5 bps costs | -0.03 |
| Buy and hold USD/ZAR Sharpe | 0.38 |
| Net Sharpe, first half / second half | -0.08 / 0.02 |
| Alpha against SPY | -1.96% a year (p = 0.36) |
| SPY beta / R-squared | 0.14 / 6.0% |

After copper rallies the rand held up better than in a typical 4-week window, but the gap is small, the events overlap, and the strategy earned roughly nothing after costs. The result is **not enough evidence**, not proof the idea is wrong.

![Strategy, benchmark-explained return and what is left over](figures/stepA_chart.png)

## Making it tradeable

Each trade is sized so that a typical bad trade (worst 5%) loses 2% of capital. That gives a size of 23% of capital per trade. If drawdown reaches 10%, the strategy stands aside for 12 weeks and then restarts.

| Version | Sharpe | Max drawdown | Total return |
|---|---|---|---|
| Unsized | -0.03 | -40.7% | -16.7% |
| Sized | -0.03 | -10.4% | -2.2% |
| Sized + pause rule | -0.09 | -13.0% | -5.1% |

The pause fired once, in April 2020, and made things slightly worse. The worst past trade lost 16.8% unsized, which is 3.9% of capital at this size, not 2%.

![Drawdown of the strategy against buy and hold USD/ZAR](figures/stepB_drawdown.png)

## Method

1. Turn the hypothesis into named settings (trigger, threshold, hold, costs).
2. Download and clean the prices.
3. Flag the weeks when copper is up 5% or more over 4 weeks.
4. Test the null: is the average return after an event different from zero and from a normal week?
5. Build the strategy and measure Sharpe, information coefficient, turnover and costs.
6. Try to break it: one-week timing shift, cost ladder, two halves, event clusters.
7. Regress strategy returns on SPY to separate benchmark exposure from alpha.
8. Size the trades and add a drawdown stop.

## Data cleaning

- Yahoo Finance returned three wrong USD/ZAR closes (15 Nov 2024, 15 Jan 2025, 17 Jan 2025: about 15 to 16.5 against about 18 to 19 on neighbouring days, reversing the next day). I removed these rows.
- The unfinished final week was dropped.
- Large real moves were kept, for example copper in October 2008 and July 2025 (US tariff news) and USD/ZAR in October 2008.
- The two series were joined on dates where both traded (5,499 daily rows).

## Limitations

- Only about 70 independent episodes, clustered in 2008 to 2009 and 2020.
- Costs of 5 bps are assumed. Rand spreads are wider than for major currencies.
- Spot returns ignore carry, which is large for the rand.
- Copper in 2025 was distorted by US tariffs, which affected US prices more than global ones.
- `HG=F` is a stitched futures contract, so roll gaps are not adjusted.
- Yahoo FX data can contain errors, so some may remain undetected.
- Past results come from one history, and this is not investment advice.

## What I'd test next

Non-overlapping events, and a comparison against the rand's long-term drift, since part of the apparent gap comes from USD/ZAR rising over the period.

## How to run it

```
pip install yfinance pandas numpy matplotlib statsmodels
python week4_signal.py
```

The data files are not included, because Yahoo Finance's terms restrict redistribution. To reproduce the cleaned data, download `HG=F` and `ZAR=X` daily from 2005-01-01, remove the three bad USD/ZAR dates above, and join the series on common dates.
