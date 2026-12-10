"""
Market Minds — Stock Price Prediction Dashboard 

Run from the project root:
    streamlit run dashboard/app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------------
# Config — cleaned data produced by Stage 2 (Spark preprocessing)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "clean" / "stocks_clean.csv"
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
# Key Findings (computed from the full dataset, not the sidebar filters)
# ---------------------------------------------------------------------------
st.subheader("Key Findings")
st.caption("Computed on the full dataset (2020-01-02 to 2026-10-30), independent of the sidebar filters. Returns use Adj Close.")


@st.cache_data
def key_findings(data: pd.DataFrame) -> dict:
    g = data.groupby("Ticker")
    total_ret = (g["Adj Close"].last() / g["Adj Close"].first() - 1) * 100
    daily_vol = g["Daily Return"].std() * 100
    yearly = data.assign(Year=data["Date"].dt.year)
    year_ret = (
        yearly.groupby(["Ticker", "Year"])["Adj Close"].agg(["first", "last"])
        .pipe(lambda t: (t["last"] / t["first"] - 1) * 100)
        .unstack()
    )
    month_vol = data.groupby(data["Date"].dt.to_period("M"))["Daily Return"].std()
    totals = yearly.groupby("Year")[["Dollar Volume", "Volume"]].sum()
    corr = data.pivot(index="Date", columns="Ticker", values="Daily Return").corr().values
    pairs = corr[np.triu_indices_from(corr, k=1)]
    return {
        "best": total_ret.idxmax(), "best_ret": total_ret.max(),
        "worst": total_ret.idxmin(), "worst_ret": total_ret.min(),
        "most_vol": daily_vol.idxmax(), "most_vol_val": daily_vol.max(),
        "least_vol": daily_vol.idxmin(), "least_vol_val": daily_vol.min(),
        "all_down_2022": bool((year_ret[2022] < 0).all()),
        "range_2022": (year_ret[2022].min(), year_ret[2022].max()),
        "peak_month": month_vol.idxmax().strftime("%B %Y"),
        "dv_2020": totals.loc[2020, "Dollar Volume"] / 1e12,
        "dv_2025": totals.loc[2025, "Dollar Volume"] / 1e12,
        "sh_2020": totals.loc[2020, "Volume"] / 1e9,
        "sh_2025": totals.loc[2025, "Volume"] / 1e9,
        "corr_min": pairs.min(), "corr_max": pairs.max(),
    }


kf = key_findings(df)
f1, f2, f3 = st.columns(3)
f1.metric("Top performer", kf["best"], f"+{kf['best_ret']:,.0f}% since Jan 2020")
f2.metric("Most volatile (daily)", f"{kf['most_vol']} · {kf['most_vol_val']:.2f}%")
f3.metric("Least volatile (daily)", f"{kf['least_vol']} · {kf['least_vol_val']:.2f}%")

down_2022 = "All five stocks fell together in **2022**" if kf["all_down_2022"] else "Most stocks fell in **2022**"
st.markdown(
    f"""
- **{kf['best']}** grew about **{kf['best_ret']:,.0f}%**, far ahead of the rest; the weakest was **{kf['worst']}** at about {kf['worst_ret']:,.0f}%.
- **{kf['most_vol']}** is the most volatile stock (daily return standard deviation {kf['most_vol_val']:.2f}%) and **{kf['least_vol']}** the calmest ({kf['least_vol_val']:.2f}%).
- {down_2022} (from {kf['range_2022'][0]:.0f}% to {kf['range_2022'][1]:.0f}%), the clearest market-wide downturn in the period.
- Volatility peaked in **{kf['peak_month']}**, during the COVID-19 crash.
- Dollar volume traded rose from **\\${kf['dv_2020']:.1f}T** (2020) to **\\${kf['dv_2025']:.1f}T** (2025), even though the number of shares traded fell from {kf['sh_2020']:.0f}B to {kf['sh_2025']:.0f}B, because share prices rose.
- Daily returns move together: pairwise correlation ranges from **{kf['corr_min']:.2f}** to **{kf['corr_max']:.2f}**, so these stocks offer limited diversification against each other.
"""
)

# ---------------------------------------------------------------------------
# Spark SQL Insights — tables produced by notebooks/06_spark_sql_joins.ipynb
# ---------------------------------------------------------------------------
st.subheader("Spark SQL Insights")
st.caption(
    "Produced with Spark SQL in `06_spark_sql_joins.ipynb`: prices joined with company metadata "
    "(`LEFT JOIN` on Ticker), window functions (`ROW_NUMBER`, `LAG`), `WHERE` filters and `GROUP BY` aggregations. "
    "Follows the stock filter in the sidebar."
)

SQL_DIR = PROJECT_ROOT / "data" / "sql"
TICKERS_INFO = PROJECT_ROOT / "data" / "raw" / "tickers_info.csv"


@st.cache_data
def load_sql_tables(sql_dir: Path, tickers_path: Path) -> dict:
    files = {
        "annual": sql_dir / "annual_returns_by_ticker.csv",
        "moves": sql_dir / "high_move_days_over_5pct.csv",
        "sector": sql_dir / "ticker_sector_summary.csv",
        "info": tickers_path,
    }
    return {k: pd.read_csv(f) for k, f in files.items() if f.exists()}


sql = load_sql_tables(SQL_DIR, TICKERS_INFO)
if len(sql) < 4:
    st.info("Spark SQL output files not found in `data/sql/`.")
else:
    last_year = int(df["Date"].dt.year.max())
    last_day = df["Date"].max().strftime("%B %d")
    tab_annual, tab_moves, tab_sector = st.tabs(["Annual returns", "Big-move days (>5%)", "Sector summary"])

    with tab_annual:
        annual = sql["annual"][sql["annual"]["Ticker"].isin(tickers)]
        heat = annual.pivot(index="Ticker", columns="Year", values="annual_return_pct").sort_index()
        heat.columns = [f"{y}*" if y == last_year else str(y) for y in heat.columns]
        fig = px.imshow(
            heat.values, x=list(heat.columns), y=list(heat.index),
            text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn",
            range_color=[-100, 100], labels={"color": "Return (%)", "x": "Year", "y": ""},
            title="Annual return by stock (%), based on year-end Adj Close",
        )
        fig.update_xaxes(type="category", side="bottom")
        fig.update_yaxes(type="category")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            f"*{last_year} is year-to-date (up to {last_day}). 2020 is not shown because it has no previous "
            "year-end price to compare with. Colors are capped at ±100% so smaller moves stay visible; "
            "the numbers show the actual return."
        )

    with tab_moves:
        years = sorted(sql["annual"]["Year"].unique().tolist() + [int(df["Date"].dt.year.min())])
        grid = pd.MultiIndex.from_product([tickers, sorted(set(years))], names=["Ticker", "Year"])
        moves = (
            sql["moves"].set_index(["Ticker", "Year"])["days_over_5pct_move"]
            .reindex(grid, fill_value=0).reset_index()
        )
        moves["Year"] = moves["Year"].astype(str)
        fig = px.bar(
            moves, x="Year", y="days_over_5pct_move", color="Ticker", barmode="group",
            labels={"days_over_5pct_move": "Days with |daily move| > 5%"},
            title="Number of trading days with a daily move above 5%",
        )
        st.plotly_chart(fig, use_container_width=True)
        biggest = (
            sql["moves"][sql["moves"]["Ticker"].isin(tickers)]
            .sort_values("max_daily_move_pct", ascending=False)
            .head(5)[["Ticker", "Year", "days_over_5pct_move", "max_daily_move_pct"]]
            .rename(columns={"days_over_5pct_move": "Days > 5%", "max_daily_move_pct": "Largest move (%)"})
        )
        st.markdown("**Largest single-day moves**")
        st.dataframe(biggest, hide_index=True, use_container_width=True)

    with tab_sector:
        info = sql["info"]
        sector = sql["sector"].merge(
            info.groupby("Sector")["Ticker"].apply(", ".join).rename("Stocks").reset_index(), on="Sector", how="left"
        )
        c1, c2 = st.columns(2)
        # Horizontal bars so long sector names are never cut off
        for col, metric, fmt, title in [
            (c1, "avg_daily_return_pct", ".3f", "Average daily return (%)"),
            (c2, "daily_volatility_pct", ".2f", "Daily volatility (std, %)"),
        ]:
            fig = px.bar(sector.sort_values(metric), x=metric, y="Sector", orientation="h",
                         text_auto=fmt, title=title, labels={metric: "%", "Sector": ""})
            fig.update_layout(height=320)
            col.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            sector[["Sector", "Stocks", "num_tickers", "avg_daily_return_pct", "daily_volatility_pct"]].rename(columns={
                "num_tickers": "Stocks (n)", "avg_daily_return_pct": "Avg daily return (%)",
                "daily_volatility_pct": "Daily volatility (%)",
            }),
            hide_index=True, use_container_width=True,
        )
        st.caption("Sector summary covers all five stocks (not affected by the sidebar filter). "
                   "Information Technology includes AAPL, MSFT and NVDA.")
        with st.expander("Company metadata (data/raw/tickers_info.csv)"):
            st.dataframe(info, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# Model Predictions — reads every data/predictions/<model>_predictions.csv
# (columns: Date, Ticker, Close, Actual, Predicted)
# ---------------------------------------------------------------------------
st.subheader("Model Predictions")

PRED_DIR = PROJECT_ROOT / "data" / "predictions"
PRED_COLS = {"Date", "Ticker", "Close", "Actual", "Predicted"}
MODEL_NAMES = {
    "baseline": "Linear Regression (baseline)",
    "rf": "Random Forest",
    "gbt": "Gradient-Boosted Trees",
}


@st.cache_data
def load_predictions(pred_dir: Path) -> dict:
    models = {}
    for path in sorted(pred_dir.glob("*_predictions.csv")):
        p = pd.read_csv(path, parse_dates=["Date"])
        if not PRED_COLS.issubset(p.columns):
            continue  # e.g. direction (classification) files use other columns
        key = path.stem.removesuffix("_predictions")
        models[MODEL_NAMES.get(key, key.replace("_", " ").title())] = p
    return models


def evaluate(actual: pd.Series, predicted: pd.Series, close: pd.Series) -> dict:
    err = actual - predicted
    return {
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAE": float(err.abs().mean()),
        "R²": float(1 - (err ** 2).sum() / ((actual - actual.mean()) ** 2).sum()),
        "Directional Accuracy (%)": float(((predicted > close) == (actual > close)).mean() * 100),
    }


models = load_predictions(PRED_DIR)
if not models:
    st.info("No prediction files found in `data/predictions/`.")
else:
    test_start = min(p["Date"].min() for p in models.values()).date()
    st.caption(
        f"Test period: {test_start} onwards (time-based split, trained on data before 2025-01-01). "
        "Every model is compared with the **Naive** benchmark: tomorrow's close = today's close."
    )

    model_name = st.selectbox("Model", list(models), index=0)
    pred = models[model_name]
    pred = pred[pred["Ticker"].isin(tickers)]
    if pred.empty:
        st.warning("No predictions for the selected stocks.")
    else:
        # Comparison table (selected stocks, full test period)
        rows = {"Naive (today's close)": evaluate(pred["Actual"], pred["Close"], pred["Close"])}
        for name, p in models.items():
            p = p[p["Ticker"].isin(tickers)]
            rows[name] = evaluate(p["Actual"], p["Predicted"], p["Close"])
        comparison = pd.DataFrame(rows).T
        comparison.loc["Naive (today's close)", "Directional Accuracy (%)"] = np.nan  # naive never predicts a move

        m = rows[model_name]
        n = rows["Naive (today's close)"]
        always_up = (pred["Actual"] > pred["Close"]).mean() * 100
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("RMSE (USD)", f"{m['RMSE']:.2f}", f"{m['RMSE'] - n['RMSE']:+.2f} vs Naive", delta_color="inverse")
        k2.metric("MAE (USD)", f"{m['MAE']:.2f}", f"{m['MAE'] - n['MAE']:+.2f} vs Naive", delta_color="inverse")
        k3.metric("R²", f"{m['R²']:.3f}")
        k4.metric(
            "Directional accuracy", f"{m['Directional Accuracy (%)']:.1f}%",
            f"{m['Directional Accuracy (%)'] - always_up:+.1f} pts vs always 'up'",
        )

        st.dataframe(
            comparison.round(3).astype(object).fillna("—"),
            use_container_width=True,
        )
        st.caption("Naive has no directional accuracy: it always predicts no change.")

        chart_ticker = st.selectbox("Stock to plot", sorted(pred["Ticker"].unique()))
        one = pred[pred["Ticker"] == chart_ticker].sort_values("Date")
        long = one.melt(id_vars="Date", value_vars=["Actual", "Predicted"], var_name="Series", value_name="Price")
        fig = px.line(
            long, x="Date", y="Price", color="Series", line_dash="Series",
            color_discrete_map={"Actual": "#1f2937", "Predicted": "#f97316"},
            line_dash_map={"Actual": "solid", "Predicted": "dot"},
            title=f"{chart_ticker} — actual vs predicted next-day close · {model_name}",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            f"""
**How to read this:** next-day prices barely move from today's price, so even the Naive benchmark reaches a very high R².
A useful model has to beat Naive on RMSE/MAE, or predict the direction better than always guessing "up" ({always_up:.1f}% on these stocks).
"""
        )

# ---------------------------------------------------------------------------
# Direction Classification — data/predictions/direction_predictions.csv
# produced by notebooks/08_classification.ipynb
# (columns: Date, Ticker, Close, Actual_Direction, Predicted_Direction, Probability)
# ---------------------------------------------------------------------------
st.subheader("Direction Classification (Up / Not up)")

DIRECTION_PATH = PRED_DIR / "direction_predictions.csv"
DIRECTION_COLS = {"Date", "Ticker", "Close", "Actual_Direction", "Predicted_Direction", "Probability"}


@st.cache_data
def load_direction(path: Path):
    if not path.exists():
        return None
    d = pd.read_csv(path, parse_dates=["Date"])
    return d if DIRECTION_COLS.issubset(d.columns) else None


def roc_auc(actual: pd.Series, prob: pd.Series) -> float:
    """ROC-AUC from ranks (Mann-Whitney U), so no extra library is needed."""
    n_up = int(actual.sum())
    n_down = len(actual) - n_up
    if n_up == 0 or n_down == 0:
        return float("nan")
    ranks = prob.rank()
    return float((ranks[actual == 1].sum() - n_up * (n_up + 1) / 2) / (n_up * n_down))


def class_metrics(g: pd.DataFrame) -> dict:
    actual, predicted = g["Actual_Direction"], g["Predicted_Direction"]
    down = actual == 0
    return {
        "Accuracy (%)": (actual == predicted).mean() * 100,
        "Always 'up' (%)": actual.mean() * 100,
        "Predicted 'up' (%)": predicted.mean() * 100,
        "Down days caught (%)": (predicted[down] == 0).mean() * 100 if down.any() else np.nan,
        "ROC-AUC": roc_auc(actual, g["Probability"]),
    }


direction = load_direction(DIRECTION_PATH)
if direction is None:
    st.info("Classification results not found (`data/predictions/direction_predictions.csv`).")
else:
    st.caption(
        "Logistic Regression (Spark MLlib) from `08_classification.ipynb`: predicts whether tomorrow's close will be "
        "higher than today's, using 24 relative technical features. Same time-based split and test period as the "
        "price models. Follows the stock filter in the sidebar."
    )
    dsel = direction[direction["Ticker"].isin(tickers)]
    if dsel.empty:
        st.warning("No classification results for the selected stocks.")
    else:
        cm = class_metrics(dsel)
        acc, auc = cm["Accuracy (%)"], cm["ROC-AUC"]
        up_rate, pred_up = cm["Always 'up' (%)"], cm["Predicted 'up' (%)"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy", f"{acc:.1f}%", f"{acc - up_rate:+.1f} pts vs always 'up'")
        k2.metric("ROC-AUC", f"{auc:.3f}", help="0.5 = no better than random ordering; 1.0 = perfect.")
        k3.metric("Days predicted 'up'", f"{pred_up:.0f}%")
        k4.metric("Down days caught", f"{cm['Down days caught (%)']:.0f}%",
                  help="Share of actual down/flat days that the model predicted as 'not up'.")

        c1, c2 = st.columns(2)
        matrix = pd.crosstab(dsel["Actual_Direction"], dsel["Predicted_Direction"]).reindex(
            index=[0, 1], columns=[0, 1], fill_value=0
        )
        fig = px.imshow(
            matrix.values, x=["Not up", "Up"], y=["Not up", "Up"], text_auto=True,
            color_continuous_scale="Blues", aspect="auto",
            labels={"x": "Predicted", "y": "Actual", "color": "Days"},
            title="Confusion matrix (test period)",
        )
        fig.update_xaxes(side="bottom")
        fig.update_layout(height=360)
        c1.plotly_chart(fig, use_container_width=True)

        per_stock = (
            dsel.groupby("Ticker")[["Actual_Direction", "Predicted_Direction"]]
            .apply(lambda g: pd.Series({
                "Logistic Regression": (g["Actual_Direction"] == g["Predicted_Direction"]).mean() * 100,
                "Always 'up'": g["Actual_Direction"].mean() * 100,
            }))
            .reset_index()
            .melt(id_vars="Ticker", var_name="Rule", value_name="Accuracy (%)")
        )
        fig = px.bar(
            per_stock, x="Ticker", y="Accuracy (%)", color="Rule", barmode="group", text_auto=".1f",
            color_discrete_map={"Logistic Regression": "#f97316", "Always 'up'": "#9ca3af"},
            title="Accuracy by stock vs always guessing 'up'",
        )
        fig.update_traces(textposition="outside", textangle=0, cliponaxis=False)
        fig.update_yaxes(range=[40, 60])
        fig.update_layout(height=360, legend_title_text="",
                          legend=dict(orientation="h", y=-0.25, x=0.5, xanchor="center"))
        c2.plotly_chart(fig, use_container_width=True)

        # Two step lines (share of each group's days per probability bin) so both
        # distributions stay visible even where they overlap.
        edges = np.linspace(dsel["Probability"].min(), dsel["Probability"].max(), 31)
        centers = (edges[:-1] + edges[1:]) / 2
        dist = pd.concat([
            pd.DataFrame({
                "Probability": centers,
                "Share of days (%)": np.histogram(g["Probability"], bins=edges)[0] / len(g) * 100,
                "Actual": label,
            })
            for label, g in [("Up", dsel[dsel["Actual_Direction"] == 1]),
                             ("Not up", dsel[dsel["Actual_Direction"] == 0])]
            if len(g)
        ])
        fig = px.line(
            dist, x="Probability", y="Share of days (%)", color="Actual", line_shape="hvh",
            color_discrete_map={"Up": "#16a34a", "Not up": "#dc2626"},
            labels={"Probability": "Predicted probability of 'up'", "Actual": "What actually happened"},
            title="Predicted probability of 'up': actual up days vs actual down days",
        )
        fig.update_traces(line_width=2.5)
        fig.add_vline(x=0.5, line_dash="dash", line_color="gray",
                      annotation_text="0.5 threshold", annotation_position="top left")
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Each line shows how that group's days are spread across predicted probabilities "
                   "(each line adds up to 100%). If the model were useful, the red line would sit to the left of the green one.")

        with st.expander("Metrics by stock"):
            table = dsel.groupby("Ticker")[["Actual_Direction", "Predicted_Direction", "Probability"]].apply(
                lambda g: pd.Series(class_metrics(g))
            )
            st.dataframe(table.round(3), use_container_width=True)

        st.markdown(
            f"""
**How to read this:** the model says "up" on **{pred_up:.0f}%** of days, so it behaves almost like
always guessing "up" ({up_rate:.1f}% on these stocks). The two probability distributions overlap almost
completely and ROC-AUC is about **{auc:.2f}**, so the model cannot tell up days from down days.
This agrees with the price models above: next-day direction is very hard to predict from past prices and indicators alone.
"""
        )

# ---------------------------------------------------------------------------
# Final Model Comparison — produced by notebooks/09_model_evaluation.ipynb
# data/predictions/model_comparison.csv (Model, RMSE, MAE, R2, Directional_Accuracy)
# data/predictions/feature_importance.csv (Feature, Random Forest, GBT)
# ---------------------------------------------------------------------------
st.subheader("Final Model Comparison")

COMPARISON_PATH = PRED_DIR / "model_comparison.csv"
IMPORTANCE_PATH = PRED_DIR / "feature_importance.csv"


@st.cache_data
def load_stage9(comparison_path: Path, importance_path: Path):
    if not (comparison_path.exists() and importance_path.exists()):
        return None, None
    return pd.read_csv(comparison_path), pd.read_csv(importance_path)


final, importance = load_stage9(COMPARISON_PATH, IMPORTANCE_PATH)
if final is None:
    st.info("Stage 9 results not found (`model_comparison.csv` / `feature_importance.csv`).")
else:
    st.caption(
        "From `09_model_evaluation.ipynb`: every model scored on the same 2,290 test rows (all five stocks, "
        "not affected by the sidebar filter)."
    )
    # Always 'up' on the full test set, from the same prediction files
    first_model = next(iter(models.values()), None) if models else None
    full_always_up = (
        (first_model["Actual"] > first_model["Close"]).mean() * 100 if first_model is not None else np.nan
    )

    c1, c2 = st.columns(2)

    acc = final.dropna(subset=["Directional_Accuracy"]).copy()
    acc["Model"] = acc["Model"].replace({"Classification (Logistic Regression)": "Logistic Regression (classifier)"})
    acc = acc.sort_values("Directional_Accuracy")
    acc["Result"] = np.where(acc["Directional_Accuracy"] > full_always_up, "Above always 'up'", "Below always 'up'")
    fig = px.bar(
        acc, x="Directional_Accuracy", y="Model", orientation="h", color="Result", text_auto=".1f",
        color_discrete_map={"Above always 'up'": "#16a34a", "Below always 'up'": "#9ca3af"},
        labels={"Directional_Accuracy": "Directional accuracy (%)", "Model": ""},
        category_orders={"Model": acc["Model"].tolist()[::-1]},  # best model on top
        title="Directional accuracy: all models vs always guessing 'up'",
    )
    if not np.isnan(full_always_up):
        fig.add_vline(x=full_always_up, line_dash="dash", line_color="#dc2626",
                      annotation_text=f"Always 'up' {full_always_up:.1f}%", annotation_position="top")
    fig.update_xaxes(range=[45, 55])
    fig.update_layout(height=380, legend_title_text="",
                      legend=dict(orientation="h", y=-0.25, x=0.5, xanchor="center"))
    c1.plotly_chart(fig, use_container_width=True)

    top = importance.sort_values("Random Forest", ascending=False).head(10)
    top_long = top.melt(id_vars="Feature", var_name="Model", value_name="Importance")
    fig = px.bar(
        top_long, x="Importance", y="Feature", color="Model", barmode="group", orientation="h",
        color_discrete_map={"Random Forest": "#2563eb", "GBT": "#f97316"},
        category_orders={"Feature": top["Feature"].tolist()},
        labels={"Feature": ""},
        title="Top 10 features (ranked by Random Forest importance)",
    )
    fig.update_layout(height=380, legend_title_text="",
                      legend=dict(orientation="h", y=-0.25, x=0.5, xanchor="center"))
    c2.plotly_chart(fig, use_container_width=True)

    with st.expander("Full comparison table (model_comparison.csv)"):
        st.dataframe(
            final.rename(columns={"R2": "R²", "Directional_Accuracy": "Directional accuracy (%)"})
            .round(3).astype(object).fillna("—"),
            hide_index=True, use_container_width=True,
        )
        st.caption("Naive has no directional accuracy (it never predicts a move); the classifier has no price "
                   "metrics (it predicts direction only).")

    rf_max = importance["Random Forest"].max() * 100
    gbt_top = importance.loc[importance["GBT"].idxmax()]
    reg = final[final["RMSE"].notna()]
    naive_rmse = reg.loc[reg["Model"] == "Naive", "RMSE"].iloc[0]
    n_beat = int((reg.loc[reg["Model"] != "Naive", "RMSE"] < naive_rmse).sum())
    above = acc[acc["Directional_Accuracy"] > full_always_up]
    best_gap = (above["Directional_Accuracy"].max() - full_always_up) if len(above) else 0
    rmse_text = ("no model beat Naive on RMSE" if n_beat == 0
                 else f"{n_beat} {'model' if n_beat == 1 else 'models'} beat Naive on RMSE")
    n_above = len(above)
    dir_text = (f"only **{n_above}** {'model' if n_above == 1 else 'models'} beat always guessing \"up\", "
                f"by at most {best_gap:.1f} points"
                if len(above) else "no model beat always guessing \"up\"")
    st.markdown(
        f"""
**How to read this:** {rmse_text}, and {dir_text}. In Random Forest no feature has more than about **{rf_max:.0f}%** of the importance, so no single
indicator carries a clear signal; GBT leans most on **{gbt_top['Feature']}** ({gbt_top['GBT']:.3f}).
Overall, next-day prices could not be predicted better than "tomorrow = today" from past prices and indicators alone.
"""
    )

st.caption("Data source: Yahoo Finance via yfinance · Educational project, not financial advice.")
