"""
Streamlit app: volatility-managed equity strategy.

All calculations come from backtest.py, the same engine as the notebook's
core-functions cell, so at the default settings this app reproduces the
notebook's tables exactly.

Run locally:  streamlit run app.py
"""

import altair as alt
import pandas as pd
import streamlit as st

import backtest as bt

# Same sample and asset as the notebook (Section 2, Configuration)
TICKER = "SPY"
NOTEBOOK_START = "1994-01-01"
NOTEBOOK_END = "2026-10-31"
DEFAULTS = bt.DEFAULT_PARAMS  # target vol 10%, 21-day lookback, max weight 100%, 5 bps

STRAT, BH, MATCHED = (bt.PORTFOLIO_NAMES[k] for k in ("strategy", "buy_hold", "matched"))
# Mid-tone colors that stay readable on both the light and the dark Streamlit theme.
COLORS = {STRAT: "#3b7dd8", BH: "#c0504d", MATCHED: "#7f7f7f"}
SIGNAL_COLOR = "#8c8c8c"     # realised-volatility line
SHADE_COLOR = "#9e9e9e"      # bear-market bands
BEAR_MARKETS = [("2000-03-31", "2002-10-31"), ("2007-10-31", "2009-03-31"),
                ("2020-02-29", "2020-03-31"), ("2022-01-31", "2022-10-31")]
MATCHED_OPTIONS = {
    "Real-time average (default)": "expanding",
    "Full-sample average (uses look-ahead)": "full_sample",
}

st.set_page_config(page_title="Vol-managed equity backtest", layout="wide")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

# No TTL: the sample is fixed, and re-downloading could pick up Yahoo's revised adjusted
# prices and move the numbers away from the prospectus. Failed downloads are not cached.
@st.cache_data(show_spinner="Downloading SPY prices and T-bill rates…")
def get_data() -> dict:
    return bt.load_data(TICKER, NOTEBOOK_START, NOTEBOOK_END)


@st.cache_data(show_spinner=False)
def backtest(_data: dict, target_vol: float, lookback_days: int, max_weight: float, min_weight: float,
             cost_bps: float, start: str, end: str, matched_method: str = "expanding"):
    """Backtest plus Tables 1 and 2, cached per setting so widget changes don't recompute
    everything. `_data` is not hashed (leading underscore): it is fixed by TICKER and the dates."""
    res = bt.run_backtest(_data, target_vol=target_vol, lookback_days=lookback_days,
                          max_weight=max_weight, min_weight=min_weight, cost_bps=cost_bps,
                          start=start, end=end, matched_method=matched_method)
    t1 = bt.absolute_table(res["returns"], res["rf"])
    t2 = bt.relative_table(res["returns"], res["rf"], STRAT, [BH, MATCHED])
    return res, t1, t2


try:
    data = get_data()
except Exception as exc:  # Yahoo rate limits or network problems
    st.error(f"Could not download the data right now ({exc}). Yahoo Finance sometimes limits "
             "requests; wait a minute and try again.")
    if st.button("Try again"):
        get_data.clear()
        st.rerun()
    st.stop()

# Months available for the sample window (same evaluation months as the notebook)
MONTHS = list(backtest(data, **DEFAULTS, start=NOTEBOOK_START, end=NOTEBOOK_END)[0]["returns"].index)


# ---------------------------------------------------------------------------
# Sidebar: assumptions the user can change
# ---------------------------------------------------------------------------

# Widgets start at the notebook's settings. "Reset" bumps a counter in the widget keys,
# which recreates every widget at its default value.
if "reset_n" not in st.session_state:
    st.session_state.reset_n = 0


def reset_defaults():
    st.session_state.reset_n += 1


k = st.session_state.reset_n
with st.sidebar:
    st.header("Strategy settings")
    target_vol = st.slider(
        "Target volatility (% per year)", 4, 20, value=int(round(DEFAULTS["target_vol"] * 100)), step=1,
        key=f"target_vol_{k}",
        help="Next month's equity weight = target volatility ÷ last month's realised volatility.")
    lookback = st.select_slider(
        "Volatility lookback (trading days)", options=[10, 21, 42, 63, 126],
        value=DEFAULTS["lookback_days"], key=f"lookback_{k}",
        help="How many past trading days are used to measure realised volatility.")
    cost_bps = st.slider("Transaction cost (bps per unit of equity traded)", 0, 50,
                         value=int(DEFAULTS["cost_bps"]), step=1, key=f"cost_bps_{k}")

    st.header("Sample")
    labels = [m.strftime("%Y-%m") for m in MONTHS]          # plain strings keep the widget simple
    first, last = st.select_slider("Evaluation window", options=labels, value=(labels[0], labels[-1]),
                                   key=f"window_{k}",
                                   format_func=lambda s: pd.Timestamp(s + "-01").strftime("%b %Y"))
    start, end = MONTHS[labels.index(first)], MONTHS[labels.index(last)]

    with st.expander("Advanced"):
        max_weight = st.slider(
            "Maximum equity weight (%)", 100, 200, value=int(round(DEFAULTS["max_weight"] * 100)), step=10,
            key=f"max_weight_{k}",
            help="100% means no leverage. Above 100% the strategy borrows at the T-bill rate.")
        matched_label = st.radio(
            "Exposure-matched benchmark", list(MATCHED_OPTIONS), index=0, key=f"matched_{k}",
            help="The real-time version uses only past strategy weights. The full-sample version "
                 "holds one constant weight known only with hindsight.")

    st.button("Reset to notebook settings", on_click=reset_defaults, width="stretch")

params = dict(
    target_vol=target_vol / 100,
    lookback_days=int(lookback),
    max_weight=max_weight / 100,
    min_weight=DEFAULTS["min_weight"],
    cost_bps=float(cost_bps),
)
matched_method = MATCHED_OPTIONS[matched_label]
window = dict(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))

if len([m for m in MONTHS if start <= m <= end]) < 36:
    st.warning("Please choose an evaluation window of at least 36 months.")
    st.stop()


# ---------------------------------------------------------------------------
# Backtest (identical function calls to the notebook)
# ---------------------------------------------------------------------------

res, t1, t2 = backtest(data, **params, **window, matched_method=matched_method)
base, t1_base, t2_base = backtest(data, **DEFAULTS, **window)  # notebook settings, same window
returns, rf = res["returns"], res["rf"]
is_default = (params == DEFAULTS and matched_method == "expanding")
is_notebook_run = is_default and start == MONTHS[0] and end == MONTHS[-1]


# ---------------------------------------------------------------------------
# Header and headline numbers
# ---------------------------------------------------------------------------

st.title("Volatility-managed equity: interactive backtest")
st.caption(
    f"Moodle group AF · 2270 Financial Modeling, Nova SBE · {TICKER} and 3-month T-bills, "
    f"monthly rebalancing · {start:%b %Y} to {end:%b %Y} ({len(returns)} months) · "
    "Educational backtest, not investment advice."
)
st.markdown(
    "Each month-end the strategy measures how volatile the stock market has been recently and sets "
    "next month's equity weight to **target volatility ÷ realised volatility**. The rest is held in T-bills. "
    "Change the settings on the left to see how the results respond."
)
if is_notebook_run:
    st.success("These are the notebook's settings and sample: every number matches the prospectus.")
else:
    st.info("Settings differ from the notebook. The small figures under each number show the change "
            "against the notebook's settings over the same window.")


def kpi(col, label, value, base_value, fmt, dfmt, help_text=None, inverse=False):
    """Headline number; the delta is the change against the notebook settings."""
    delta, color = None, "inverse" if inverse else "normal"
    if not is_default:
        delta = dfmt(value - base_value)
        if delta.lstrip("+-").rstrip("%").strip("0.") == "":   # rounds to zero: show it neutrally
            delta, color = delta.lstrip("+-"), "off"
    col.metric(label, fmt(value), delta=delta, delta_color=color, help=help_text, border=True)


pct, dpct = (lambda v: f"{v:.2%}"), (lambda d: f"{d:+.2%}")
num, dnum = (lambda v: f"{v:.2f}"), (lambda d: f"{d:+.2f}")
whole, dwhole = (lambda v: f"{v:.0%}"), (lambda d: f"{d:+.0%}")

c = st.columns(4)
kpi(c[0], "Sharpe ratio", t1.loc["Sharpe ratio", STRAT], t1_base.loc["Sharpe ratio", STRAT], num, dnum,
    f"Buy & hold: {t1.loc['Sharpe ratio', BH]:.2f}")
kpi(c[1], "Annualised return", t1.loc["Annualised average return", STRAT],
    t1_base.loc["Annualised average return", STRAT], pct, dpct,
    f"Buy & hold: {pct(t1.loc['Annualised average return', BH])}")
kpi(c[2], "Annualised volatility", t1.loc["Annualised volatility", STRAT],
    t1_base.loc["Annualised volatility", STRAT], pct, dpct,
    f"Buy & hold: {pct(t1.loc['Annualised volatility', BH])}", inverse=True)
kpi(c[3], "Maximum drawdown", t1.loc["Max drawdown", STRAT], t1_base.loc["Max drawdown", STRAT], pct, dpct,
    f"Buy & hold: {pct(t1.loc['Max drawdown', BH])}")

c = st.columns(4)
vs_bh = f"vs {BH}"
kpi(c[0], "Alpha vs buy & hold (per year)", t2.loc["Alpha (annualised)", vs_bh],
    t2_base.loc["Alpha (annualised)", vs_bh], pct, dpct,
    f"Newey-West t-stat: {t2.loc['Alpha t-stat (Newey-West)', vs_bh]:.2f}")
kpi(c[1], "Beta vs buy & hold", t2.loc["Beta", vs_bh], t2_base.loc["Beta", vs_bh], num, dnum,
    "Monthly regression, not annualised.")
kpi(c[2], "Average equity weight", res["w_bar"], base["w_bar"], whole, dwhole)
turn = res["strategy"]["trade"].mean() * 12
turn_base = base["strategy"]["trade"].mean() * 12
kpi(c[3], "Annual turnover", turn, turn_base, whole, dwhole,
    f"Cost drag: {res['strategy']['cost'].mean() * 12:.2%} per year", inverse=True)


# ---------------------------------------------------------------------------
# Charts and tables
# ---------------------------------------------------------------------------

def to_long(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    out = df.copy()
    out.index.name = "Date"
    return out.reset_index().melt("Date", var_name="Portfolio", value_name=value_name)


color_scale = alt.Scale(domain=list(COLORS), range=list(COLORS.values()))
bears = pd.DataFrame(BEAR_MARKETS, columns=["from", "to"]).apply(pd.to_datetime)
bears = bears[(bears["to"] >= start) & (bears["from"] <= end)]
bears["from"] = bears["from"].clip(lower=start)
bears["to"] = bears["to"].clip(upper=end)
shade = alt.Chart(bears).mark_rect(color=SHADE_COLOR, opacity=0.2).encode(x="from:T", x2="to:T")

tab_perf, tab_alloc, tab_dd, tab_about = st.tabs(
    ["Performance", "Allocation", "Drawdowns", "Method and assumptions"])

with tab_perf:
    wealth = bt.cumulative(returns)
    line = alt.Chart(to_long(wealth, "Growth of 1")).mark_line().encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Growth of 1:Q", title="Growth of 1 (log scale)",
                scale=alt.Scale(type="log", nice=False,
                                domain=[wealth.min().min() * 0.9, wealth.max().max() * 1.1])),
        color=alt.Color("Portfolio:N", scale=color_scale, legend=alt.Legend(orient="top", title=None)),
        strokeWidth=alt.condition(alt.datum.Portfolio == STRAT, alt.value(2.5), alt.value(1.4)),
        tooltip=[alt.Tooltip("Date:T", format="%b %Y"), "Portfolio:N",
                 alt.Tooltip("Growth of 1:Q", format=".2f")],
    )
    st.subheader("Cumulative net returns (all series start at 1)")
    st.altair_chart((shade + line).properties(height=420), width="stretch")
    st.caption("Shaded: equity bear markets. Returns are after transaction costs.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Table 1: stand-alone performance**")
        st.table(bt.format_table(t1))
    with right:
        st.markdown("**Table 2: strategy relative to each benchmark**")
        st.table(bt.format_table(t2))
    st.caption(
        "Information ratio = annualised active return ÷ tracking error. Appraisal ratio = alpha ÷ "
        "residual volatility. A strategy that holds less equity can have positive alpha but a "
        "negative information ratio, because its raw return is lower than the benchmark's."
    )

with tab_alloc:
    panel = res["panel"]
    weights = pd.DataFrame({"Strategy": panel["w"], "Exposure-matched benchmark": panel["w_matched"]})
    weights.index.name = "Date"
    w_long = weights.reset_index().melt("Date", var_name="Series", value_name="Equity weight")
    w_chart = alt.Chart(w_long).mark_line(interpolate="step-after").encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Equity weight:Q", axis=alt.Axis(format="%")),
        color=alt.Color("Series:N", scale=alt.Scale(domain=["Strategy", "Exposure-matched benchmark"],
                                                    range=[COLORS[STRAT], COLORS[MATCHED]]),
                        legend=alt.Legend(orient="top", title=None, labelLimit=400)),
        strokeDash=alt.condition(alt.datum.Series == "Strategy", alt.value([1, 0]), alt.value([5, 3])),
        tooltip=[alt.Tooltip("Date:T", format="%b %Y"), "Series:N",
                 alt.Tooltip("Equity weight:Q", format=".0%")],
    )
    vol = panel["vol_signal"].rename("Realised volatility").to_frame()
    vol.index.name = "Date"
    v_chart = alt.Chart(vol.reset_index()).mark_line(color=SIGNAL_COLOR).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Realised volatility:Q", axis=alt.Axis(format="%"), title="Realised vol (annualised)"),
        tooltip=[alt.Tooltip("Date:T", format="%b %Y"), alt.Tooltip("Realised volatility:Q", format=".1%")],
    )
    target = alt.Chart(pd.DataFrame({"y": [params["target_vol"]]})).mark_rule(
        strokeDash=[4, 4], color=COLORS[STRAT]).encode(y="y:Q")
    st.subheader("Signal: realised volatility at each month-end")
    st.altair_chart((v_chart + target).properties(height=220), width="stretch")
    st.subheader("Equity weight held the following month")
    st.altair_chart(w_chart.properties(height=260), width="stretch")
    st.caption(f"Months fully invested: {(panel['w'] >= params['max_weight'] - 1e-12).mean():.0%} · "
               f"lowest weight {panel['w'].min():.0%} ({panel['w'].idxmin():%B %Y}).")

with tab_dd:
    dd = bt.drawdowns(returns)
    dd_chart = alt.Chart(to_long(dd, "Drawdown")).mark_line().encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Drawdown:Q", axis=alt.Axis(format="%"), title="Drawdown from previous peak"),
        color=alt.Color("Portfolio:N", scale=color_scale, legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("Date:T", format="%b %Y"), "Portfolio:N", alt.Tooltip("Drawdown:Q", format=".1%")],
    )
    st.subheader("Drawdowns")
    st.altair_chart((shade + dd_chart).properties(height=380), width="stretch")
    worst = returns[BH].nsmallest(10).index.sort_values()
    st.markdown("**Ten worst months for buy & hold, and what the strategy did**")
    st.dataframe(pd.DataFrame({
        "Month": worst.strftime("%b %Y"),
        "Buy & hold": returns.loc[worst, BH].map("{:.1%}".format).values,
        "Vol-managed": returns.loc[worst, STRAT].map("{:.1%}".format).values,
        "Strategy equity weight": res["panel"].loc[worst, "w"].map("{:.0%}".format).values,
    }), hide_index=True, width="stretch")

with tab_about:
    st.markdown(f"""
**Data.** {TICKER} daily prices from Yahoo Finance (`yfinance`, adjusted for dividends and splits,
so returns are total returns). Risk-free rate: {data['rf_source']}, converted to a monthly return;
the rate earned in each month is the previous month's yield, known when the position is opened.

**Allocation rule.** At each month-end close: realised volatility of the last *N* daily returns
(annualised with √252). Next month's equity weight = target ÷ realised volatility, kept between
0% and the maximum weight; the rest is in T-bills. No trading within the month.

**Benchmarks.** *Buy & hold equity*: 100% {TICKER}. *Exposure-matched*: holds the average equity
weight the strategy has chosen so far (real-time), so it takes similar average equity risk but
never times volatility.

**Measures.** Monthly net returns, 12 periods per year. Average return = mean × 12; volatility =
standard deviation × √12; Sharpe = mean excess return ÷ its volatility (annualised). Alpha and beta
from OLS of excess returns on the benchmark's excess returns: alpha = intercept × 12, beta is not
annualised, t-statistics use Newey-West standard errors (6 lags).

**Costs.** The chosen cost in bps is charged on each change in the equity weight (one-way); T-bill
trades and the first purchase are not charged.

**Consistency with the notebook.** All numbers come from `backtest.py`, which is identical to the
core-functions cell of our notebook. With the notebook settings (use *Reset to notebook settings*)
the tables match the prospectus exactly.

*Educational backtest of past data. Past performance does not predict future returns.*
""")
    st.markdown(f"Current settings: `{params}`, benchmark `{matched_method}`, "
                f"window {start:%b %Y} to {end:%b %Y}.")
