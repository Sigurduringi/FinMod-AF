"""
Core engine for the volatility-managed equity strategy.

This file is shared by the Jupyter notebook and the Streamlit app, so both
produce identical numbers. Keep all calculations here; the notebook and the
app should only call these functions and format the output.

Strategy
--------
At the close of the last trading day of each month t we measure the
realised volatility of daily equity returns over the previous `lookback_days`
trading days. The equity weight held during month t+1 is

    w(t+1) = clip(target_vol / realised_vol(t), min_weight, max_weight)

and the remainder (1 - w) is held in 3-month T-bills. Weights are therefore
set using only information available at the time of the decision. Within the
month the portfolio is not rebalanced (holdings drift with prices).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

TRADING_DAYS = 252
MONTHS_PER_YEAR = 12

DEFAULT_PARAMS = dict(
    target_vol=0.10,     # annualised volatility target for the equity signal
    lookback_days=21,    # trading days used to estimate realised volatility
    max_weight=1.0,      # 1.0 = no leverage
    min_weight=0.0,      # 0.0 = no short positions
    cost_bps=5.0,        # one-way cost per unit of equity notional traded
)

PORTFOLIO_NAMES = {
    "strategy": "Vol-managed",
    "buy_hold": "Buy & hold equity",
    "matched": "Exposure-matched",
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _month_end(obj):
    """Resample to calendar month-end (works on old and new pandas)."""
    try:
        return obj.resample("ME")
    except ValueError:  # pandas < 2.2
        return obj.resample("M")


def load_equity_prices(ticker: str, start: str, end: str, retries: int = 3) -> pd.Series:
    """Daily total-return prices (dividends and splits adjusted) from Yahoo Finance.

    `end` is inclusive. Data are requested from a year before `start` so the
    volatility signal is available from the first month of the sample.
    """
    import yfinance as yf

    fetch_start = (pd.Timestamp(start) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
    fetch_end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # yfinance end is exclusive
    last_error = None
    for attempt in range(retries):
        try:
            df = yf.download(ticker, start=fetch_start, end=fetch_end,
                             auto_adjust=True, progress=False, threads=False)
            if df is None or df.empty:  # second route through the same API
                df = yf.Ticker(ticker).history(start=fetch_start, end=fetch_end, auto_adjust=True)
            px = df["Close"]
            if isinstance(px, pd.DataFrame):  # newer yfinance returns MultiIndex columns
                px = px.iloc[:, 0]
            px = px.dropna().astype(float)
            if px.empty:
                raise ValueError(f"No price data returned for {ticker}")
            px.index = pd.to_datetime(px.index).tz_localize(None)
            px.name = ticker
            return px
        except Exception as exc:  # network hiccups and Yahoo rate limits
            last_error = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Could not download {ticker} from Yahoo Finance: {last_error}")


def _rf_from_fred(start: str, end: str) -> pd.Series:
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=TB3MS"
    df = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".")
    y = df.iloc[:, 0].astype(float) / 100.0          # annualised yield, decimal
    y.index = y.index + pd.offsets.MonthEnd(0)        # label each month by its month-end
    return y


def _rf_from_yahoo(start: str, end: str) -> pd.Series:
    """Fallback: 13-week T-bill yield (^IRX), averaged per month."""
    px = load_equity_prices("^IRX", start, end)
    y = _month_end(px / 100.0).mean()
    return y


def load_risk_free(start: str, end: str) -> tuple[pd.Series, str]:
    """Monthly risk-free return earned during each month.

    Source: FRED series TB3MS (3-month T-bill, secondary market, monthly
    average, annualised %). The rate earned in month t is the previous
    month's average yield, converted to a monthly rate, so it is known when
    the position is opened. Falls back to Yahoo ^IRX if FRED is unreachable.
    """
    try:
        y, source = _rf_from_fred(start, end), "FRED TB3MS"
    except Exception:
        y, source = _rf_from_yahoo(start, end), "Yahoo ^IRX (fallback)"
    rf = (1.0 + y) ** (1.0 / MONTHS_PER_YEAR) - 1.0
    rf = rf.shift(1)                                  # yield known at the start of the month
    rf.name = "rf"
    return rf.dropna(), source


def load_data(ticker: str, start: str, end: str) -> dict:
    prices = load_equity_prices(ticker, start, end)
    rf, rf_source = load_risk_free(start, end)
    return {"prices": prices, "rf": rf, "ticker": ticker,
            "rf_source": rf_source, "start": start, "end": end}


# ---------------------------------------------------------------------------
# Signal and weights
# ---------------------------------------------------------------------------

def monthly_returns(prices: pd.Series) -> pd.Series:
    px_m = _month_end(prices).last()
    r = px_m.pct_change()
    r.name = "r_eq"
    return r


def realised_vol(prices: pd.Series, lookback_days: int) -> pd.Series:
    """Annualised volatility of daily returns over the last `lookback_days`
    trading days, observed at each month-end close."""
    r = prices.pct_change().dropna()
    vol_daily = r.rolling(lookback_days, min_periods=lookback_days).std(ddof=1) * np.sqrt(TRADING_DAYS)
    vol = _month_end(vol_daily).last()
    vol.name = "realised_vol"
    return vol


def target_weights(vol: pd.Series, target_vol: float, min_weight: float, max_weight: float) -> pd.Series:
    """Equity weight decided at each month-end (to be held the following month)."""
    w = (target_vol / vol).clip(lower=min_weight, upper=max_weight)
    w.name = "w_target"
    return w


# ---------------------------------------------------------------------------
# Portfolio simulation
# ---------------------------------------------------------------------------

def simulate(w: pd.Series, r_eq: pd.Series, rf: pd.Series, cost_bps: float) -> pd.DataFrame:
    """Monthly returns of a portfolio holding weight `w` in equity and 1 - w in T-bills.

    The weight is set at the start of each month and drifts with prices
    during the month (no intra-month rebalancing), which makes the monthly
    return exactly w * r_eq + (1 - w) * rf.

    Transaction costs: at each rebalance the equity position moves from its
    drifted weight to the new target. Cost = cost_bps x |change in equity
    weight|, deducted from that month's return. T-bill trades are assumed
    costless. The initial allocation is not charged, for any portfolio.
    """
    gross = w * r_eq + (1.0 - w) * rf
    drifted = w * (1.0 + r_eq) / (1.0 + gross)        # equity weight at month-end, before trading
    trade = (w - drifted.shift(1)).abs()
    trade.iloc[0] = 0.0
    cost = trade * cost_bps / 1e4
    return pd.DataFrame({"w": w, "gross": gross, "trade": trade, "cost": cost, "net": gross - cost})

def matched_weights(w_target: pd.Series, min_periods: int = 3) -> pd.Series:
    """Real-time equity weight of the exposure-matched benchmark.

    At each month-end it is the average of all strategy weights decided up to
    and including that month-end, so it uses only past information and the
    benchmark could have been run in real time. (The alternative, one constant
    weight equal to the full-sample average, is available in run_backtest via
    matched_method="full_sample" and is reported only as a check.)
    """
    w = w_target.expanding(min_periods=min_periods).mean()
    w.name = "w_matched_target"
    return w

def run_backtest(data: dict, target_vol: float = 0.10, lookback_days: int = 21,
                 max_weight: float = 1.0, min_weight: float = 0.0, cost_bps: float = 5.0,
                 start: str | None = None, end: str | None = None, matched_method: str = "expanding") -> dict:
    """Run the strategy and both benchmarks over [start, end] (month-ends inclusive)."""
    start = start or data["start"]
    end = end or data["end"]
    prices = data["prices"]

    r_eq = monthly_returns(prices)
    vol = realised_vol(prices, lookback_days)
    w_target = target_weights(vol, target_vol, min_weight, max_weight)
    w_matched_target = matched_weights(w_target)   # real-time; replaced below if full_sample is asked

    panel = pd.concat({
        "r_eq": r_eq,
        "rf": data["rf"],
        "vol_signal": vol.shift(1),      # volatility measured at the previous month-end
        "w": w_target.shift(1),          # weight decided at previous month-end, held this month
        "w_matched": w_matched_target.shift(1), # benchmark weight decided at previous month-end
    }, axis=1)
    # Keep only complete calendar months inside the sample window.
    panel = panel.loc[pd.Timestamp(start):pd.Timestamp(end)].dropna()
    if panel.empty:
        raise ValueError("No months left in the sample: check START/END and the lookback window.")

    w_bar = float(panel["w"].mean())
    if matched_method == "full_sample":
        panel["w_matched"] = w_bar              # look-ahead in the benchmark only (disclosed)
        w_matched_target = pd.Series(w_bar, index=w_target.index, name="w_matched_target")
    elif matched_method != "expanding":
        raise ValueError("matched_method must be 'expanding' or 'full_sample'")

    strategy = simulate(panel["w"], panel["r_eq"], panel["rf"], cost_bps)
    ones = pd.Series(1.0, index=panel.index)
    buy_hold = simulate(ones, panel["r_eq"], panel["rf"], cost_bps)
    matched = simulate(panel["w_matched"], panel["r_eq"], panel["rf"], cost_bps)

    returns = pd.DataFrame({
        PORTFOLIO_NAMES["strategy"]: strategy["net"],
        PORTFOLIO_NAMES["buy_hold"]: buy_hold["net"],
        PORTFOLIO_NAMES["matched"]: matched["net"],
    })
    gross_returns = pd.DataFrame({
        PORTFOLIO_NAMES["strategy"]: strategy["gross"],
        PORTFOLIO_NAMES["buy_hold"]: buy_hold["gross"],
        PORTFOLIO_NAMES["matched"]: matched["gross"],
    })
    return {
        "returns": returns,
        "gross_returns": gross_returns,
        "rf": panel["rf"],
        "panel": panel,
        "w_target": w_target,
        "w_matched_target": w_matched_target,
        "strategy": strategy,
        "buy_hold": buy_hold,
        "matched": matched,
        "w_bar": w_bar,
        "params": dict(target_vol=target_vol, lookback_days=lookback_days, max_weight=max_weight,
                       min_weight=min_weight, cost_bps=cost_bps, matched_method=matched_method,
                       start=str(panel.index[0].date()), end=str(panel.index[-1].date())),
    }


# ---------------------------------------------------------------------------
# Performance measures
# ---------------------------------------------------------------------------

def cumulative(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Growth of 1, with a starting value of 1 at the month-end before the first return."""
    wealth = (1.0 + returns).cumprod()
    start_label = returns.index[0] - pd.offsets.MonthEnd(1)
    if isinstance(wealth, pd.Series):
        first = pd.Series([1.0], index=[start_label], name=wealth.name)
    else:
        first = pd.DataFrame([[1.0] * wealth.shape[1]], index=[start_label], columns=wealth.columns)
    return pd.concat([first, wealth])


def drawdowns(returns: pd.DataFrame | pd.Series):
    wealth = cumulative(returns)
    return wealth / wealth.cummax() - 1.0


def regression_stats(r: pd.Series, rb: pd.Series, rf: pd.Series, nw_lags: int = 6) -> dict:
    """OLS of monthly excess returns on benchmark excess returns, Newey-West t-stats."""
    import statsmodels.api as sm

    y = (r - rf).values
    X = sm.add_constant((rb - rf).values)
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
    resid_sd = float(np.std(fit.resid, ddof=2))
    alpha_m, beta = float(fit.params[0]), float(fit.params[1])
    return {
        "alpha_m": alpha_m,
        "beta": beta,
        "alpha_t": float(fit.tvalues[0]),
        "beta_t": float(fit.tvalues[1]),
        "resid_sd_m": resid_sd,
        "r2": float(fit.rsquared),
    }


def perf_stats(r: pd.Series, rf: pd.Series, rb: pd.Series, nw_lags: int = 6) -> dict:
    """All measures for one portfolio, relative to benchmark `rb`.

    Conventions (monthly data, 12 periods per year):
      - Annualised average return: arithmetic mean x 12
      - Annualised volatility: standard deviation x sqrt(12)
      - Sharpe ratio: mean excess return x 12 / (sd of excess return x sqrt(12))
      - Alpha (annualised) and beta from OLS of excess returns on benchmark
        excess returns; alpha = monthly intercept x 12; beta is NOT annualised
      - Information ratio: annualised mean active return (r - rb) divided by
        annualised tracking error (sd of r - rb x sqrt(12))
      - Appraisal ratio (alternative IR definition): annualised alpha divided
        by annualised residual volatility from the regression
    """
    ex = r - rf
    active = r - rb
    reg = regression_stats(r, rb, rf, nw_lags)
    te = float(active.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR))
    resid_vol = reg["resid_sd_m"] * np.sqrt(MONTHS_PER_YEAR)
    n_years = len(r) / MONTHS_PER_YEAR
    wealth = (1.0 + r).prod()
    is_benchmark = np.allclose(r.values, rb.values)
    return {
        "Annualised average return": float(r.mean() * MONTHS_PER_YEAR),
        "Annualised volatility": float(r.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR)),
        "Sharpe ratio": float(ex.mean() * MONTHS_PER_YEAR / (ex.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR))),
        "Alpha (annualised)": 0.0 if is_benchmark else reg["alpha_m"] * MONTHS_PER_YEAR,
        "Alpha t-stat (Newey-West)": np.nan if is_benchmark else reg["alpha_t"],
        "Beta": 1.0 if is_benchmark else reg["beta"],
        "Tracking error": 0.0 if is_benchmark else te,
        "Information ratio": np.nan if is_benchmark else float(active.mean() * MONTHS_PER_YEAR / te),
        "Appraisal ratio": np.nan if is_benchmark else float(reg["alpha_m"] * MONTHS_PER_YEAR / resid_vol),
        "CAGR": float(wealth ** (1.0 / n_years) - 1.0),
        "Max drawdown": float(drawdowns(r).min()),
    }


def performance_table(returns: pd.DataFrame, rf: pd.Series, benchmark: str, nw_lags: int = 6) -> pd.DataFrame:
    """Rows = measures, columns = portfolios; relative measures are vs `benchmark`."""
    rb = returns[benchmark]
    table = {name: perf_stats(returns[name], rf, rb, nw_lags) for name in returns.columns}
    return pd.DataFrame(table)


ABSOLUTE_ROWS = ["Annualised average return", "Annualised volatility", "Sharpe ratio",
                 "CAGR", "Max drawdown"]
RELATIVE_ROWS = ["Alpha (annualised)", "Alpha t-stat (Newey-West)", "Beta", "Tracking error",
                 "Information ratio", "Appraisal ratio"]


def absolute_table(returns: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Stand-alone measures for every portfolio."""
    any_bench = returns.columns[0]
    return performance_table(returns, rf, any_bench).loc[ABSOLUTE_ROWS]


def relative_table(returns: pd.DataFrame, rf: pd.Series, portfolio: str,
                   benchmarks: list[str], nw_lags: int = 6) -> pd.DataFrame:
    """Alpha, beta and information ratio of `portfolio` against each benchmark."""
    cols = {f"vs {b}": perf_stats(returns[portfolio], rf, returns[b], nw_lags) for b in benchmarks}
    return pd.DataFrame(cols).loc[RELATIVE_ROWS]


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    """Percentages for return-type rows, two decimals for ratios."""
    pct_rows = {"Annualised average return", "Annualised volatility", "Alpha (annualised)",
                "Tracking error", "CAGR", "Max drawdown"}
    out = table.copy().astype(object)
    for row in table.index:
        for col in table.columns:
            v = table.loc[row, col]
            if pd.isna(v):
                out.loc[row, col] = "–"
            elif row in pct_rows:
                out.loc[row, col] = f"{v:.2%}"
            else:
                out.loc[row, col] = f"{v:.2f}"
    return out


def turnover_stats(bt: dict) -> pd.DataFrame:
    rows = {}
    for key in ("strategy", "buy_hold", "matched"):
        sim = bt[key]
        rows[PORTFOLIO_NAMES[key]] = {
            "Average equity weight": float(sim["w"].mean()),
            "Annual turnover (one-way, equity)": float(sim["trade"].mean() * MONTHS_PER_YEAR),
            "Annual cost drag": float(sim["cost"].mean() * MONTHS_PER_YEAR),
        }
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Robustness and checks
# ---------------------------------------------------------------------------

def subperiod_table(bt: dict, periods: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Sharpe ratio and annualised return of each portfolio within each subperiod."""
    rows = []
    for label, (s, e) in periods.items():
        r = bt["returns"].loc[s:e]
        rf = bt["rf"].loc[s:e]
        if len(r) < 12:
            continue
        for name in r.columns:
            ex = r[name] - rf
            rows.append({
                "Period": label, "Portfolio": name,
                "Ann. return": r[name].mean() * MONTHS_PER_YEAR,
                "Ann. volatility": r[name].std(ddof=1) * np.sqrt(MONTHS_PER_YEAR),
                "Sharpe": ex.mean() / ex.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR),
                "Max drawdown": float(drawdowns(r[name]).min()),
            })
    return pd.DataFrame(rows)


def parameter_grid(data: dict, target_vols, lookbacks, base: dict) -> pd.DataFrame:
    """Re-run the backtest for each (target vol, lookback) pair."""
    rows = []
    for tv in target_vols:
        for lb in lookbacks:
            params = {**base, "target_vol": tv, "lookback_days": lb}
            bt = run_backtest(data, **params)
            s = bt["returns"][PORTFOLIO_NAMES["strategy"]]
            m = bt["returns"][PORTFOLIO_NAMES["matched"]]
            stats_bh = perf_stats(s, bt["rf"], bt["returns"][PORTFOLIO_NAMES["buy_hold"]])
            stats_m = perf_stats(s, bt["rf"], m)
            rows.append({
                "Target vol": tv, "Lookback (days)": lb,
                "Avg equity weight": bt["w_bar"],
                "Sharpe": stats_bh["Sharpe ratio"],
                "Sharpe (matched)": perf_stats(m, bt["rf"], m)["Sharpe ratio"],
                "Alpha vs matched": stats_m["Alpha (annualised)"],
                "Alpha t-stat": stats_m["Alpha t-stat (Newey-West)"],
                "IR vs matched": stats_m["Information ratio"],
                "Turnover": float(bt["strategy"]["trade"].mean() * MONTHS_PER_YEAR),
            })
    return pd.DataFrame(rows)


def cost_sensitivity(data: dict, costs_bps, base: dict) -> pd.DataFrame:
    rows = []
    for c in costs_bps:
        bt = run_backtest(data, **{**base, "cost_bps": c})
        s = bt["returns"][PORTFOLIO_NAMES["strategy"]]
        m = bt["returns"][PORTFOLIO_NAMES["matched"]]
        st = perf_stats(s, bt["rf"], m)
        rows.append({"Cost (bps)": c, "Sharpe": st["Sharpe ratio"],
                     "Alpha vs matched": st["Alpha (annualised)"],
                     "IR vs matched": st["Information ratio"]})
    return pd.DataFrame(rows)


def lookahead_test(data: dict, cutoff: str, params: dict, seed: int = 0) -> dict:
    """Scramble every price after `cutoff` and confirm that no weight decided
    on or before `cutoff` changes, for the strategy and for the exposure-matched
    benchmark. If either peeked at future data, those weights would move.
    (With matched_method="full_sample" the benchmark check is expected to fail:
    that is exactly the look-ahead the real-time version removes.)"""
    rng = np.random.default_rng(seed)
    px = data["prices"]
    r = px.pct_change()
    future = r.index > pd.Timestamp(cutoff)
    fake_r = pd.Series(rng.normal(0.0, 0.03, future.sum()), index=r.index[future])  # nonsense future returns
    px_alt = px.copy()                                                # identical up to the cutoff
    px_alt[future] = px[~future].iloc[-1] * (1.0 + fake_r).cumprod()
    data_alt = {**data, "prices": px_alt}

    base = run_backtest(data, **params)
    alt = run_backtest(data_alt, **params)
    out = {"cutoff": cutoff}
    for key, label in (("w_target", "strategy"), ("w_matched_target", "benchmark")):
        w_base, w_alt = base[key], alt[key]
        past = w_base.index <= pd.Timestamp(cutoff)
        out[f"{label}: max change before cutoff"] = float((w_base[past] - w_alt[past]).abs().max())
        out[f"{label}: max change after cutoff"] = float((w_base[~past] - w_alt[~past]).abs().max())
    out["passed"] = (out["strategy: max change before cutoff"] < 1e-12
                     and out["benchmark: max change before cutoff"] < 1e-12)
    return out
