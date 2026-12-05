# Market Minds — Stock Price Prediction

Predicting daily stock prices for five major tech companies (AAPL, MSFT, GOOGL, AMZN, NVDA) using **Apache Spark (PySpark)** for data processing and machine learning, with an interactive **Streamlit** dashboard to explore the data and model results.

> ⚠️ This project is for educational purposes only and is not financial advice.

---

## Project Status

| # | Stage | Owner | Status |
|---|-------|-------|--------|
| 1 | Data Collection | Malak Mahmoud | ✅ Done |
| 2 | Spark Preprocessing | Tasneem Amr | ✅ Done |
| 3 | Feature Engineering (Spark) | Sama Mohamed | ✅ Done |
| 4 | Exploratory Data Analysis | Malak Amr | 🔄 In progress |
| 5 | Baseline Model (Spark MLlib) | Malak Hossam | ⏳ Not started |
| 6 | Dashboard & Repo Setup | Yara Ragab | ✅ Done (Phase 1) |

## Team

| Name | Role |
|------|------|
| Malak Mahmoud | Data Collection |
| Tasneem Amr | Spark Preprocessing |
| Sama Mohamed | Feature Engineering |
| Malak Amr | EDA |
| Malak Hossam | Modeling |
| Yara Ragab | Dashboard & Integration |

---

## Repository Structure

```
market-minds-stock-prediction/
├── data/
│   ├── raw/            # Original data from Yahoo Finance (Stage 1)
│   └── clean/          # Cleaned data from Spark preprocessing (Stage 2)
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_spark_preprocessing.ipynb     # (to be added)
│   ├── 03_feature_engineering.ipynb     # (to be added)
│   ├── 04_eda.ipynb                     # (to be added)
│   └── 05_modeling.ipynb                # (to be added)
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

## Results

_To be completed after modeling._
