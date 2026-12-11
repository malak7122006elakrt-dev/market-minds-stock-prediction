# Market Minds — Stock Price Prediction

Predicting daily stock prices for five major tech companies (AAPL, MSFT, GOOGL, AMZN, NVDA) using **Apache Spark (PySpark)** for data processing and machine learning, with an interactive **Streamlit** dashboard to explore the data and model results.

> ⚠️ This project is for educational purposes only and is not financial advice.

**🔗 Live dashboard:** https://market-minds.streamlit.app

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
| 6 | Spark SQL & Joins | Malak Mahmoud | ✅ Done |
| 7 | Advanced Models: Random Forest & GBT (Spark MLlib) | Tasneem Amr | ✅ Done |
| 8 | Classification: next-day direction (Spark MLlib) | Malak Amr | ✅ Done |
| 9 | Model Evaluation & Comparison | Sama Mohamed | ✅ Done |
| — | Dashboard, Deployment & Integration | Yara Ragab | ✅ Deployed |
| — | Report & Slides | Malak Hossam | ✅ Done |

## Team

| Name | Phase 1 | Phase 2 |
|------|---------|---------|
| Malak Mahmoud | Data Collection | Spark SQL & Joins |
| Tasneem Amr | Spark Preprocessing | Random Forest & GBT |
| Sama Mohamed | Feature Engineering | Model Evaluation & Comparison |
| Malak Amr | EDA | Classification & Defense preparation |
| Malak Hossam | Baseline Modeling | Report & Slides |
| Yara Ragab | Dashboard & Repo Setup | Dashboard, Deployment, Integration & Demo |

---

## Repository Structure

```
market-minds-stock-prediction/
├── data/
│   ├── raw/            # Yahoo Finance data (Stage 1) + tickers_info.csv (company metadata)
│   ├── clean/          # Cleaned data (Stage 2) and engineered features (Stage 3)
│   ├── sql/            # Spark SQL outputs (Stage 6)
│   └── predictions/    # Model predictions on the test set (Stages 5, 7, 8) + comparison & feature importance (Stage 9)
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_spark_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_eda.ipynb
│   ├── 05_modeling.ipynb
│   ├── 06_spark_sql_joins.ipynb
│   ├── 07_advanced_models.ipynb
│   ├── 08_classification.ipynb
│   └── 09_model_evaluation.ipynb
├── dashboard/
│   ├── app.py              # Streamlit dashboard
│   └── requirements.txt    # Dashboard-only dependencies (used by Streamlit Cloud)
├── docs/
│   ├── Market_Minds_Report.pdf          # Final report
│   └── Market_Minds_Presentation.pptx   # Final slides (includes the recorded demo video)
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

> Run the notebooks in Google Colab: each one starts by cloning this repository and moving into `notebooks/`. Do **not** re-run `01_data_collection.ipynb`: Yahoo Finance revises adjusted prices, so a new download would not match the rest of the pipeline.

**Dashboard** — open the live version at **https://market-minds.streamlit.app**, or run it locally from the project root:

```bash
streamlit run dashboard/app.py
```

The dashboard reads `data/clean/stocks_clean.csv`, the Spark SQL tables in `data/sql/`, `data/raw/tickers_info.csv`, every `data/predictions/<model>_predictions.csv` price-prediction file (a new file with the same columns appears automatically), `data/predictions/direction_predictions.csv` for the classification section, and `data/predictions/model_comparison.csv` + `data/predictions/feature_importance.csv` for the final comparison.

**Dashboard sections:**
- **Filters:** stocks, date range, Adj Close / Close, log scale, dollar volume vs. shares
- **Key Metrics:** last price, period change, annual volatility, average volume and dollar volume
- **Charts:** price, growth of $100, monthly volume
- **Key Findings:** the main EDA insights, computed from the data
- **Spark SQL Insights:** annual returns heatmap, days with a daily move above 5%, sector summary
- **Model Predictions:** choose a model, compare RMSE / MAE / R² / directional accuracy against the Naive benchmark, and plot actual vs. predicted prices
- **Direction Classification:** accuracy vs. always guessing "up", ROC-AUC, confusion matrix, accuracy by stock and the distribution of predicted probabilities
- **Final Model Comparison:** directional accuracy of every model (including the classifier) against always guessing "up", and Random Forest vs. GBT feature importance (Stage 9)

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

1. **Best performer:** NVDA rose about 3,312% over the period (Close price; 3,335% using Adj Close, as shown in the dashboard), far ahead of AAPL (+359%), GOOGL (+309%), MSFT (+225%) and AMZN (+153%).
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

### Stage 6 — Spark SQL & Joins

Notebook: `notebooks/06_spark_sql_joins.ipynb`
Inputs: `data/clean/stocks_clean.csv`, `data/clean/market_minds_features.csv`, `data/raw/tickers_info.csv`
Outputs: `data/sql/` (`annual_returns_by_ticker.csv`, `high_move_days_over_5pct.csv`, `ticker_sector_summary.csv`, `stocks_with_tickers.csv`, `features_with_tickers.csv`)

- **Join:** prices and features are joined with company metadata (`Company`, `Sector`, `Industry`, `Exchange`) using `LEFT JOIN` on `Ticker`; no rows were lost and every row matched a ticker.
- **Annual returns:** window functions (`ROW_NUMBER` for the last trading day of each year, `LAG` for the previous year-end) on `Adj_Close`.
- **High-move days:** daily returns with `LAG`, then a `WHERE` filter for days with an absolute move above 5%, counted per ticker and year.
- **Sector summary:** `GROUP BY Sector` for average daily return and volatility.

Findings: 2022 was the only year in which all five stocks fell (−26% AAPL to −50% NVDA). NVDA had 177 days with a move above 5%, more than the other four stocks combined, including 58 in 2022 alone. The Information Technology sector (AAPL, MSFT, NVDA) had both the highest average daily return (0.153%) and the highest volatility (2.45%).

### Stage 7 — Advanced Models: Random Forest & GBT (Spark MLlib)

Notebook: `notebooks/07_advanced_models.ipynb`
Outputs: `data/predictions/rf_predictions.csv`, `data/predictions/gbt_predictions.csv` (same columns and test rows as the baseline)

- **Why not predict the price directly:** tree models cannot predict above the highest target seen in training, and every stock reached new highs in the test period. A Random Forest trained on the raw price had a test RMSE of about 24 (about 4× worse than Naive).
- **Approach:** predict the next-day **return** (`Target_Close / Close − 1`) from 24 relative features (gaps to moving averages, recent returns, MACD scaled by price, Bollinger Band position, volatility, RSI, volume ratio, calendar), then convert it back to a price.
- **Tuning:** grid search on a time-based validation set (train before 2024, validate on 2024); random k-fold is not used because it would leak future data. Best: Random Forest `numTrees=50, maxDepth=8`; GBT `maxIter=50, maxDepth=2`.

### Stage 8 — Classification: Next-Day Direction (Spark MLlib)

Notebook: `notebooks/08_classification.ipynb`
Input: `data/clean/market_minds_features.csv`
Output: `data/predictions/direction_predictions.csv` (2,290 rows: `Date, Ticker, Close, Actual_Direction, Predicted_Direction, Probability`)

- **Target:** `Target_Direction` (1 = next-day close is higher, 0 = not higher).
- **Features:** the same 24 relative features as Stage 7. `Target_Close` and `Target_Direction` are never used as inputs (no leakage).
- **Split:** the same time-based split as Stages 5 and 7 (train before 2025-01-01: 6,045 rows; test from 2025-01-01: 2,290 rows).
- **Model:** Spark ML `Pipeline` → `Imputer` (median) → `VectorAssembler` → `StandardScaler` → `LogisticRegression`.
- **Evaluation:** accuracy, weighted precision / recall / F1, ROC-AUC, confusion matrix, compared with an **Always-Up** rule. `Probability` is the predicted probability of "up".

### Stage 9 — Model Evaluation & Comparison

Notebook: `notebooks/09_model_evaluation.ipynb`
Inputs: the four prediction files from Stages 5, 7 and 8 (read only, never overwritten)
Outputs: `data/predictions/model_comparison.csv` (`Model, RMSE, MAE, R2, Directional_Accuracy`), `data/predictions/feature_importance.csv` (`Feature, Random Forest, GBT`)

- **Checks first:** all four files have the same 2,290 `Date`/`Ticker` test rows, so every model is scored on exactly the same days.
- **Metrics:** RMSE, MAE, R² and directional accuracy for Naive, Linear Regression, Random Forest and GBT; accuracy, weighted precision / recall / F1 and ROC-AUC for the classifier. Everything is compared with Naive (price) and always guessing "up" (direction).
- **Feature importance:** Random Forest and GBT are retrained in Spark with the same 24 features, split and best parameters as Stage 7. Their test RMSE matches the Stage 7 files exactly (5.7041 and 5.7401), which confirms they are the same models.

## Results

Test set: 2025-01-02 → 2026-10-29 (2,290 rows, 5 tickers). Directional accuracy = share of days where the predicted direction (up / not up) matches the actual one; always guessing "up" scores **51.8%**.

| Model | RMSE | MAE | R² | Directional accuracy |
|---|---|---|---|---|
| Naive (tomorrow = today) | **5.700** | **3.890** | 0.997 | — |
| Linear Regression (Spark MLlib) | 5.756 | 3.943 | 0.997 | 49.7% |
| Random Forest (Spark MLlib) | 5.704 | 3.892 | 0.997 | **52.2%** |
| GBT (Spark MLlib) | 5.740 | 3.916 | 0.997 | 50.6% |

**No model beat the naive benchmark.** Random Forest came closest (+0.004 RMSE) and had the best directional accuracy, but 52.2% is only 0.4 points above always guessing "up", so there is no meaningful predictive skill. This is expected for next-day stock prices: daily returns are close to random, so today's close already carries almost all the information about tomorrow's close, and the high R² mainly reflects that.

**Classification (Stage 8)**, same test set:

| Model | Accuracy | ROC-AUC | Weighted F1 | Days predicted "up" |
|---|---|---|---|---|
| Always "up" | **51.8%** | — | — | 100% |
| Logistic Regression (Spark MLlib) | 51.2% | 0.502 | 0.41 | 91% |

Logistic Regression is slightly **below** always guessing "up". It predicts "up" on 2,083 of 2,290 days and catches only 97 of the 1,104 down days, and a ROC-AUC of 0.50 means it cannot separate up days from down days. This agrees with the regression results: next-day direction is very hard to predict from past prices and technical indicators alone.

**Final comparison (Stage 9)**, all models on the same 2,290 test rows:

| Model | Directional accuracy | vs. always "up" (51.8%) |
|---|---|---|
| Random Forest | **52.2%** | +0.4 pts |
| Logistic Regression (classifier) | 51.2% | −0.6 pts |
| GBT | 50.6% | −1.2 pts |
| Linear Regression | 49.7% | −2.1 pts |

- **No model beat Naive on RMSE or MAE**, and only Random Forest beat always guessing "up", by 0.4 points, which is too small to be meaningful.
- **R² ≈ 0.997 is misleading here:** Naive also gets 0.997, because tomorrow's price is very close to today's price. R² does not show real skill for this problem.
- **Feature importance is spread out:** in Random Forest no feature has more than about 6% importance (top: `gap_lag_5`, `Return_1d`, `gap_lag_3`, `Volume_Ratio`), so no single indicator carries a clear signal. GBT relies most on `Return_1d` (0.255) and `Volume_Ratio` (0.109).

**Conclusion:** next-day prices of these five stocks could not be predicted better than "tomorrow = today" from past prices and technical indicators alone. This agrees with the weak form of the efficient market hypothesis: past prices already reflect the available information.

---

## Deliverables

| Deliverable | Where |
|---|---|
| Spark notebooks (Stages 1–9) | [`notebooks/`](notebooks/) |
| Live dashboard | https://market-minds.streamlit.app (source: [`dashboard/app.py`](dashboard/app.py)) |
| Report | [`docs/Market_Minds_Report.pdf`](docs/Market_Minds_Report.pdf) |
| Slides | [`docs/Market_Minds_Presentation.pptx`](docs/Market_Minds_Presentation.pptx): 11 slides; slide 9 holds a 2-minute recorded walkthrough of the dashboard as a backup for the live demo. GitHub can't preview `.pptx` files, so download it and open it in PowerPoint |
