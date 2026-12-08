# Market Minds — Stock Price Prediction

Predicting daily stock prices for five major tech companies (AAPL, MSFT, GOOGL, AMZN, NVDA) using **Apache Spark (PySpark)** for data processing and machine learning, with an interactive **Streamlit** dashboard to explore the data and model results.

> ⚠️ This project is for educational purposes only and is not financial advice.

## Problem Definition

**Can we predict a stock's next-day closing price from its recent price history and technical indicators?**

Stock prices are noisy and influenced by many external factors, which makes short-term forecasting hard. This project builds an end-to-end big-data pipeline with Apache Spark that collects six years of daily prices for five large technology stocks, cleans and validates the data, engineers time-series features, explores market patterns, and trains and evaluates machine-learning models against a simple naive benchmark. The results are presented in an interactive dashboard.

---

## Project Status

| # | Stage | Owner | Status |
|---|-------|-------|--------|
| 1 | Data Collection | Malak Mahmoud | ✅ Done |
| 2 | Spark Preprocessing | Tasneem Amr | ✅ Done |
| 3 | Feature Engineering (Spark) | Sama Mohamed | ✅ Done |
| 4 | Exploratory Data Analysis | Malak Amr | ✅ Done |
| 5 | Baseline Model (Spark MLlib) | Malak Hossam | ✅ Done |
| 6 | Dashboard & Repo Setup | Yara Ragab | ✅ Done (Phase 1) |

## Team

| Name | Role |
|------|------|
| Malak Mahmoud | Data Collection |
| Tasneem Amr | Spark Preprocessing |
| Sama Mohamed | Feature Engineering |
| Malak Amr | EDA |
| Malak Hossam | Baseline Modeling |
| Yara Ragab | Dashboard & Integration |

---

## Repository Structure

```
market-minds-stock-prediction/
├── data/
│   ├── raw/            # Original data from Yahoo Finance (Stage 1)
│   ├── clean/          # Cleaned data (Stage 2) and engineered features (Stage 3)
│   └── predictions/    # Model predictions on the test set (Stage 5)
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_spark_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_eda.ipynb
│   └── 05_modeling.ipynb
├── dashboard/
│   └── app.py          # Streamlit dashboard
├── DATA.md             # Dataset source, attribution & data dictionary
├── requirements.txt
└── README.md
```

**Notebook naming:** `NN_short_name.ipynb` — the number shows the order they should be run in.

---

## Dataset

Historical daily prices from **Yahoo Finance** (via `yfinance`), 2020-01-02 → 2026-10-30, 8,585 rows.
Full details, attribution and data dictionary: **[DATA.md](DATA.md)**.

---

## Setup

**Requirements:** Python 3.9+ (3.12 recommended) and Java 8, 11 or 17 (needed by PySpark).

```bash
git clone https://github.com/malak7122006elakrt-dev/market-minds-stock-prediction.git
cd market-minds-stock-prediction
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> Running in Google Colab? Just run `!pip install -r requirements.txt` in the first cell — Java is already available.

> **Windows:** if `pip` or `streamlit` is "not recognized", prefix commands with `py -m`, e.g. `py -m pip install -r requirements.txt` and `py -m streamlit run dashboard/app.py`.

## How to Run

**Notebooks** — run them in order from the `notebooks/` folder:

```bash
jupyter notebook notebooks/
```

**Dashboard** — run from the project root:

```bash
streamlit run dashboard/app.py
```

The dashboard reads the cleaned data from `data/clean/stocks_clean.csv` (path set by `DATA_PATH` at the top of `dashboard/app.py`).

**Dashboard features (Phase 1):** stock and date-range filters, Adj Close / Close toggle, KPIs (last price, period change, annual volatility, average volume and dollar volume), price chart, growth-of-$100 chart, monthly volume (USD or shares), and an optional log scale.

---

## Methodology

### Stage 1 — Data Collection

Notebook: `notebooks/01_data_collection.ipynb`
Output: `data/raw/market_minds_stocks_raw.csv` (8,585 rows × 8 columns) and `data/raw/dataset_metadata.json`

Daily OHLCV prices for AAPL, AMZN, GOOGL, MSFT and NVDA were downloaded from Yahoo Finance with `yfinance` (2020-01-02 → 2026-10-30, 1,717 trading days per ticker). Source, attribution and the data dictionary are documented in [DATA.md](DATA.md).

### Stage 2 — Spark Preprocessing (PySpark)

Notebook: `notebooks/02_spark_preprocessing.ipynb`
Input: `data/raw/market_minds_stocks_raw.csv`
Output: `data/clean/stocks_clean.csv` (8,585 rows × 8 columns)

Steps: load with a Spark DataFrame, enforce data types (Date, doubles, long Volume), check missing values and duplicates, filter non-positive prices and OHLC inconsistencies (High below Open/Close/Low, Low above Open/Close), and sort by Ticker and Date. All checks returned zero problem rows, so the cleaned file keeps all 8,585 records.

> When reading files with `spark.read` in Colab after `%cd`, wrap the path in `os.path.abspath(...)` — Spark resolves relative paths from the folder it was started in.

### Stage 3 — Feature Engineering (PySpark)

Notebook: `notebooks/03_feature_engineering.ipynb`
Output: `data/clean/market_minds_features.csv` (8,335 rows × 37 columns)

All features are computed per ticker with `Window.partitionBy("Ticker").orderBy("Date")`, using only past data (no data leakage). Only the targets look forward.

| Group | Features |
|---|---|
| Lag prices | `Close_lag_1`, `Close_lag_2`, `Close_lag_3`, `Close_lag_5` |
| Returns | `Return_1d` |
| Moving averages | `MA_5`, `MA_10`, `MA_20`, `MA_50` |
| Volatility | `Volatility_10`, `Volatility_20` (rolling std of returns) |
| Volume | `Volume_MA_10`, `Volume_MA_20`, `Volume_Ratio` |
| Technical indicators | `RSI_14`, Bollinger Bands (`BB_Mid`, `BB_Std`, `BB_Upper`, `BB_Lower`, `BB_Width`), `EMA_12`, `EMA_26`, `MACD`, `MACD_Signal`, `MACD_Hist` |
| Calendar | `Day_of_Week`, `Month` |
| Targets | `Target_Close` (next-day close), `Target_Direction` (1 = up, 0 = down/flat) |

Notes: RSI uses a simple 14-day average of gains/losses. EMAs are approximated with exponential weights over a fixed window. Rows with nulls (first 49 days of each ticker and the last day) were dropped. Input: `data/clean/stocks_clean.csv`.

### Stage 4 — Exploratory Data Analysis

Notebook: `notebooks/04_eda.ipynb`
Inputs: `data/clean/stocks_clean.csv`, `data/clean/market_minds_features.csv`

Covers data-quality checks, price trends, normalized (log-scale) performance, return distributions, share vs. dollar trading volume, return correlations between stocks, rolling volatility, technical indicators and the target distribution.

**Key findings**

1. **Best performer:** NVDA rose about 3,312% over the period, far ahead of AAPL (+359%), GOOGL (+309%), MSFT (+225%) and AMZN (+153%).
2. **Volatility:** NVDA had the highest daily return standard deviation (3.25%); MSFT had the lowest (1.91%).
3. **Market downturn:** all five stocks fell together in 2022, from −28% (MSFT, AAPL) to −51% (AMZN, NVDA).
4. **Most volatile period:** March 2020 (COVID-19), when average 20-day volatility peaked at about 6.4% per day.
5. **Trading activity:** annual dollar volume rose from about $10.7T (2020) to $18.1T (2025) while shares traded fell from 206B to 95B.
6. **Correlation:** all stock pairs move together (daily-return correlation 0.53–0.63).
7. **Target balance:** 53.0% of days are "up" and 47.0% are "not up", so the direction target is nearly balanced.

### Stage 5 — Baseline Model (Spark MLlib)

Notebook: `notebooks/05_modeling.ipynb`
Input: `data/clean/market_minds_features.csv`
Output: `data/predictions/baseline_predictions.csv` (2,290 rows: `Date, Ticker, Close, Actual, Predicted`)

- **Target:** `Target_Close` (next-day closing price).
- **Split (time-based, no shuffling):** train = before 2025-01-01 (6,045 rows), test = from 2025-01-01 (2,290 rows).
- **Model:** Spark ML `Pipeline` → `VectorAssembler` (33 features) → `StandardScaler` → `LinearRegression`.
- **Benchmark:** naive forecast (tomorrow's close = today's close).

## Results

Test set: 2025-01-02 → 2026-10-29 (2,290 rows, 5 tickers).

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Naive (tomorrow = today) | **5.70** | **3.89** | 0.997 |
| Linear Regression (Spark MLlib) | 5.76 | 3.94 | 0.997 |

Linear Regression did **not** beat the naive benchmark. This is expected for next-day price forecasting: prices change little from one day to the next, so today's close is already a very strong predictor, and a high R² mainly reflects that rather than real predictive skill. Phase 2 will test non-linear Spark MLlib models (Random Forest, GBT) and add directional accuracy to the evaluation.
