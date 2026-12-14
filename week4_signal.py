### SETTINGS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

TRIGGER = "HG=F"
TRADE = "ZAR=X"
FREQ = "W-FRI"
LOOKBACK = 4
THRESHOLD = 0.05
DIRECTION = -1
HOLD = 4
COST_BPS = 5
START = "2005-01-01"
PER_YEAR = {"D": 252, "W-FRI": 52, "ME": 12}[FREQ]
print("Settings loaded")

### DATA
px = pd.read_csv("HGF_ZARX_daily_merged.csv", index_col="Date", parse_dates=True)
px = px.rename(columns={"HGF_Adj_Close": "HG=F", "ZARX_Adj_Close": "ZAR=X"})
px = px[px.index >= START].dropna()
if FREQ != "D":
    px = px.resample(FREQ).last().dropna().iloc[:-1]
print(len(px), "periods from", px.index[0].date(),
      "to", px.index[-1].date())
print(px.tail(3))

### SIGNAL
move = px[TRIGGER].pct_change(LOOKBACK)
if THRESHOLD < 0:
    event = move <= THRESHOLD
else:
    event = move >= THRESHOLD
ret = px[TRADE].pct_change()
fwd = px[TRADE].shift(-HOLD) / px[TRADE] - 1
print("Events:", event.sum())

### NULL TEST
after = (fwd[event] * DIRECTION).dropna()
normal = (fwd * DIRECTION).dropna()
t_stat = after.mean() / after.std() * np.sqrt(len(after))
print("--- After the event ---")
print(f"Average return after event: {after.mean():.2%}")
print(f"Average return, all periods: {normal.mean():.2%}")
print(f"Hit rate: {(after > 0).mean():.0%}")
print(f"t-stat vs zero: {t_stat:.2f}")

### STRATEGY
def backtest(lag=1, cost_bps=COST_BPS):
    position = ((DIRECTION * event).rolling(HOLD).sum()
                .clip(-1, 1).shift(lag).fillna(0))
    trades = position.diff().abs().fillna(0)
    gross = position * ret
    net = gross - trades * cost_bps / 10_000
    return position, trades, gross, net

def sharpe(r):
    return r.mean() / r.std() * np.sqrt(PER_YEAR)

position, trades, gross, net = backtest()

### Does a bigger signal give a bigger result?
sign = -1 if THRESHOLD < 0 else 1
strength = move * DIRECTION * sign
ic = strength.corr(fwd, method="spearman")

turnover = trades.sum() / (len(px) / PER_YEAR)
print("--- Strategy ---")
print(f"Sharpe (gross): {sharpe(gross):.2f}")
print(f"Sharpe (net of costs): {sharpe(net):.2f}")
print(f"Sharpe buy & hold: {sharpe(ret):.2f}")
print(f"IC: {ic:.3f}")
print(f"Turnover: {turnover:.0f}x capital per year")
print(f"Time in market: {(position != 0).mean():.0%}")

### TIMING AND COSTS
right = sharpe(backtest(lag=1)[2])
wrong = sharpe(backtest(lag=0)[2])
print("--- Timing check ---")
print(f"Gross Sharpe, correct lag=1: {right:.2f}")
print(f"Gross Sharpe, wrong lag=0: {wrong:.2f}")
print("--- Costs ---")
for c in [0, 2, 5, 10, 20]:
    net_c = backtest(cost_bps=c)[3]
    print(f"{c:>2} bps per trade -> net Sharpe {sharpe(net_c):.2f}")

### HALVES AND EVENTS
half = px.index[len(px) // 2]
print("--- Both halves ---")
print(f"First half net Sharpe: {sharpe(net[:half]):.2f}")
print(f"Second half net Sharpe: {sharpe(net[half:]):.2f}")
print("--- Events per year ---")
print(event.groupby(event.index.year).sum().to_string())
best = (after.sort_values().tail(3) * 100).round(2)
worst = (after.sort_values().head(3) * 100).round(2)
print("Best 3 events (%):")
print(best.to_string())
print("Worst 3 events (%):")
print(worst.to_string())

### CHART
(1 + net).cumprod().plot(
    label="Strategy (net)", figsize=(10, 4))
(1 + ret.fillna(0)).cumprod().plot(
    label="Buy & hold", alpha=0.6)
plt.title("Growth of 1")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ---------- TASK A ----------
import statsmodels.api as sm

BENCHMARKS = ["SPY"]
bm_px = yf.download(BENCHMARKS, start=START, auto_adjust=True,
                    progress=False)["Close"]
if isinstance(bm_px, pd.Series):
    bm_px = bm_px.to_frame(BENCHMARKS[0])
if FREQ != "D":
    bm_px = bm_px.resample(FREQ).last()
bm = bm_px.pct_change()

df = pd.concat([net.rename("strategy"), bm[BENCHMARKS]], axis=1).dropna()
in_pos = int((position.reindex(df.index).fillna(0) != 0).sum())

def run_ols(d):
    X = sm.add_constant(d[BENCHMARKS])
    return sm.OLS(d["strategy"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

fit = run_ols(df)
alpha_pa = fit.params["const"] * PER_YEAR
print("\n=== STEP A: OLS ===")
print(f"Periods in regression: {len(df)} of which holding a position: {in_pos}")
if in_pos < 30:
    print("WARNING: under 30 periods in a position. Say so in your note: this is thin evidence.")
for b in BENCHMARKS:
    print(f"Beta to {b}: {fit.params[b]:.3f} (t = {fit.tvalues[b]:.2f})")
print(f"R-squared: {fit.rsquared:.1%} <- share of your swings the benchmark explains")
print(f"Alpha: {alpha_pa:.2%} a year t = {fit.tvalues['const']:.2f} p = {fit.pvalues['const']:.3f}")
if fit.pvalues["const"] < 0.05 and alpha_pa > 0:
    verdict = "POSSIBLE EDGE: alpha is positive and significant. Now try to break it (Stress tests below)."
elif fit.rsquared > 0.30:
    verdict = "MOSTLY THE BENCHMARK: your return is largely explained by it."
else:
    verdict = "NOT ENOUGH EVIDENCE: no significant alpha, and the benchmark does not explain it either."
print("Starting verdict:", verdict, "\n(A starting point only: you must justify your own verdict in the note.)")

print("\n--- Stress test 1: do the two halves agree? ---")
for name, part in [("First half ", df.iloc[: len(df) // 2]), ("Second half", df.iloc[len(df) // 2:])]:
    f = run_ols(part)
    print(f"{name}: alpha {f.params['const'] * PER_YEAR:.2%} a year, t = {f.tvalues['const']:.2f}, R-squared {f.rsquared:.1%}")
print("--- Stress test 2: already printed above by Week 4: the lag=0 check and the cost ladder. ---")

explained = (df[BENCHMARKS] * fit.params[BENCHMARKS]).sum(axis=1)
leftover = df["strategy"] - explained
plt.figure(figsize=(10, 4))
(1 + df["strategy"]).cumprod().plot(label="Strategy (net)", color="#0B1F3A")
(1 + explained).cumprod().plot(label="Explained by benchmark", color="#A9821E")
(1 + leftover).cumprod().plot(label="Left over (alpha + noise)", color="#44546A", linestyle="--")
plt.title("Growth of 1: strategy, explained, left over"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("stepA_chart.png", dpi=150); plt.show()

# ---------- TASK B ----------
RISK_PER_TRADE = 0.02
DD_LIMIT = -0.10
PAUSE = {"D": 60, "W-FRI": 12, "ME": 3}[FREQ]
YOUR_NAME = "tatenda"
ASSET = "usdzar"

def drawdown(r):
    w = (1 + r).cumprod()
    return w / w.cummax() - 1

inpos = (position != 0)
start = inpos & ~inpos.shift(1, fill_value=False)
tid = start.cumsum()
window = inpos | inpos.shift(1, fill_value=False)
trade_ret = (1 + net[window]).groupby(tid[window]).prod() - 1

print("\n=== STEP B: RISK ===")
print(f"Trades: {len(trade_ret)} Time in market: {inpos.mean():.0%}")
print(f"Average trade: {trade_ret.mean():.2%} Hit rate: {(trade_ret > 0).mean():.0%}")
print(f"Best trade: {trade_ret.max():.2%} WORST trade: {trade_ret.min():.2%} TYPICAL BAD trade (worst 5%): {trade_ret.quantile(0.05):.2%}")
print("Several events in a row (a crash) form ONE long trade, so the worst trade can be far bigger than a normal bad one.")
print(f"Annual volatility: {net.std() * np.sqrt(PER_YEAR):.1%} <- averages in the days you were flat, so it hides trade risk")

worst = trade_ret.min()
bad = trade_ret.quantile(0.05)
size = min(1.0, RISK_PER_TRADE / abs(bad)) if bad < 0 else 1.0
sized = net * size
print(f"\nSize = {RISK_PER_TRADE:.0%} / {abs(bad):.2%} = {size:.2f} of capital per trade (never above 1.0, so no leverage)")
print(f"At this size your single worst past trade would have lost {abs(worst) * size:.2%} of capital, not {RISK_PER_TRADE:.0%}.")
print("The worst trade in the past is not the worst possible trade. Say that in your note.")

def kill_switch(r, limit, pause):
    out, wealth, peak, wait, fired = [], 1.0, 1.0, 0, []
    for date, x in r.items():
        if wait > 0:
            out.append(0.0)
            wait -= 1
            if wait == 0:
                peak = wealth
            continue
        out.append(x)
        wealth *= 1 + x
        peak = max(peak, wealth)
        if wealth / peak - 1 <= limit:
            fired.append(date)
            wait = pause
    return pd.Series(out, index=r.index), fired

limited, fired = kill_switch(sized.fillna(0), DD_LIMIT, PAUSE)
if fired:
    print(f"Kill switch fired {len(fired)} time(s), first on {fired[0].date()}; each time it sat in cash for {PAUSE} periods.")
else:
    print("Kill switch never fired. Say so in your note: the limit was not tested by this history.")

def summary(name, r):
    r = r.fillna(0)
    print(f"{name:<28} Sharpe {sharpe(r):>5.2f} vol {r.std() * np.sqrt(PER_YEAR):>6.1%} "
          f"max drawdown {drawdown(r).min():>7.1%} total {((1 + r).prod() - 1):>8.1%}")

print()
summary("Unsized (Week 4)", net)
summary("Sized", sized)
summary(f"Sized + {DD_LIMIT:.0%} pause rule", limited)
print("Buy and hold (same asset):", f"max drawdown {drawdown(ret.fillna(0)).min():.1%}")
print("Limits cost something: compare the three Sharpe and total-return numbers, and write down what the limit cost.")

print("\n=== TRADE PLAN (copy into your note) ===")
print(f"Entry: at the close, after {TRIGGER} moves {'<=' if THRESHOLD < 0 else '>='} {THRESHOLD:.1%} "
      f"over {LOOKBACK} {FREQ} period(s); go {'long' if DIRECTION == 1 else 'short'} {TRADE}.")
print(f"Exit: after {HOLD} {FREQ} period(s).")
print(f"Size: {size:.0%} of capital per trade (typical bad trade {bad:.2%} -> {RISK_PER_TRADE:.0%} of capital; worst past trade {worst:.2%}).")
print(f"Stop: if drawdown reaches {DD_LIMIT:.0%}, stand aside for {PAUSE} periods, then restart.")
print(f"Worst drawdown in the backtest (sized, with the pause rule): {drawdown(limited.fillna(0)).min():.1%}.")

plt.figure(figsize=(10, 3.5))
drawdown(ret.fillna(0)).plot(label="Buy and hold", alpha=0.6)
drawdown(limited.fillna(0)).plot(label="Strategy (sized + pause rule)", color="#0B1F3A")
plt.title("Drawdown (underwater chart)"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("stepB_drawdown.png", dpi=150); plt.show()

out = limited.rename("strategy_return")
out.index.name = "date"
out.to_csv(f"week6_{YOUR_NAME}_{ASSET}.csv")
print(f"\nSaved week6_{YOUR_NAME}_{ASSET}.csv: SIZED, with the pause rule, net of costs, as decimals (0.01 = 1%).")