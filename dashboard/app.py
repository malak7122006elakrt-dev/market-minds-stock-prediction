"""
Market Minds — Stock Price Prediction Dashboard (Phase 1 skeleton)

Run from the project root:
    streamlit run dashboard/app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------------
# Config — change DATA_PATH when the cleaned data from Stage 2 is ready
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "market_minds_stocks_raw.csv"
TRADING_DAYS_PER_YEAR = 252

st.set_page_config(page_title="Market Minds", page_icon="📈", layout="wide")


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    # Daily return based on Adj Close (adjusted for splits and dividends)
    df["Daily Return"] = df.groupby("Ticker")["Adj Close"].pct_change()
    # Dollar volume: value traded in USD (fair comparison across share prices)
    df["Dollar Volume"] = df["Close"] * df["Volume"]
    return df


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📈 Market Minds — Stock Price Prediction")
st.markdown(
    "Exploring and predicting daily stock prices for five major tech companies "
    "using **Apache Spark** for data processing and machine learning. "
    "Use the filters on the left to explore the data."
)

if not DATA_PATH.exists():
    st.error(f"Data file not found: `{DATA_PATH}`")
    st.stop()

df = load_data(DATA_PATH)

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")

all_tickers = sorted(df["Ticker"].unique())
# Compact stock selector: checkboxes in two columns
st.sidebar.markdown("**Stocks**")
ticker_cols = st.sidebar.columns(2)
tickers = [
    t for i, t in enumerate(all_tickers)
    if ticker_cols[i % 2].checkbox(t, value=True, key=f"ticker_{t}")
]

min_date, max_date = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.date_input(
    "Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date
)

price_col = st.sidebar.radio("Price type", ["Adj Close", "Close"], index=0)

st.sidebar.header("Chart options")
log_scale = st.sidebar.checkbox(
    "Log scale (price & performance)", value=False,
    help="Makes growth rates comparable when one stock rises much more than the others.",
)
volume_metric = st.sidebar.radio(
    "Volume measure", ["Dollar Volume", "Shares"], index=0,
    help="Dollar Volume = Close × Volume. It is fairer for comparing stocks with very different share prices.",
)

if not tickers:
    st.warning("Select at least one stock.")
    st.stop()
if not isinstance(date_range, (list, tuple)) or len(date_range) != 2:
    st.info("Select a start and an end date.")
    st.stop()

start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
filtered = df[df["Ticker"].isin(tickers) & df["Date"].between(start, end)].copy()

if filtered.empty:
    st.warning("No data for the selected filters.")
    st.stop()

# ---------------------------------------------------------------------------
# KPIs (per stock)
# ---------------------------------------------------------------------------
st.subheader("Key Metrics")


def stock_kpis(g: pd.DataFrame) -> pd.Series:
    first, last = g[price_col].iloc[0], g[price_col].iloc[-1]
    return pd.Series(
        {
            "Last Price ($)": last,
            "Period Change (%)": (last / first - 1) * 100,
            "Annual Volatility (%)": g["Daily Return"].std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100,
            "Avg Daily Volume (M shares)": g["Volume"].mean() / 1e6,
            "Avg Dollar Volume ($B)": g["Dollar Volume"].mean() / 1e9,
        }
    )


kpis = filtered.groupby("Ticker")[[price_col, "Daily Return", "Volume", "Dollar Volume"]].apply(stock_kpis)

best = kpis["Period Change (%)"].idxmax()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Stocks selected", len(tickers))
c2.metric("Trading days", filtered["Date"].nunique())
c3.metric("Best performer", best, f"{kpis.loc[best, 'Period Change (%)']:.1f}%")
c4.metric("Most volatile", kpis["Annual Volatility (%)"].idxmax())

st.dataframe(kpis.round(2), use_container_width=True)

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
tab_price, tab_perf, tab_volume = st.tabs(["Price", "Relative Performance", "Volume"])

with tab_price:
    fig = px.line(
        filtered, x="Date", y=price_col, color="Ticker",
        title=f"{price_col} over time", log_y=log_scale,
    )
    st.plotly_chart(fig, use_container_width=True)

with tab_perf:
    # Rebase each stock to 100 at the start of the selected period
    filtered["Rebased"] = filtered.groupby("Ticker")[price_col].transform(lambda s: s / s.iloc[0] * 100)
    fig = px.line(
        filtered, x="Date", y="Rebased", color="Ticker",
        title="Growth of $100 invested at the start of the period", log_y=log_scale,
    )
    st.plotly_chart(fig, use_container_width=True)
    if not log_scale:
        st.caption("Tip: turn on **Log scale** in the sidebar to compare growth rates when one stock dominates the chart.")

with tab_volume:
    vol_col = "Dollar Volume" if volume_metric == "Dollar Volume" else "Volume"
    monthly = (
        filtered.set_index("Date").groupby("Ticker")[vol_col].resample("ME").sum().reset_index()
    )
    fig = px.bar(
        monthly, x="Date", y=vol_col, color="Ticker",
        title=f"Monthly trading volume ({'USD' if vol_col == 'Dollar Volume' else 'shares'})",
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Placeholders for later stages
# ---------------------------------------------------------------------------
st.subheader("Key Findings")
st.info("EDA insights will be added here (Stage 4).")

st.subheader("Model Predictions")
st.info("Actual vs. predicted prices and model comparison will be added here (Stage 5 / Phase 2).")

st.caption("Data source: Yahoo Finance via yfinance · Educational project, not financial advice.")
