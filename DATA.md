## Dataset

**Source:** Yahoo Finance, collected via the `yfinance` Python library (v0.2.66).
**Collected on:** 2026-11-29 (snapshot saved as `market_minds_stocks_raw.csv`).
**Tickers:** AAPL, MSFT, GOOGL, AMZN, NVDA
**Period:** 2020-01-02 → 2026-10-30 (1,717 trading days per ticker, 8,585 rows total)
**Usage:** Data is used for educational purposes only, in line with Yahoo Finance terms of use.

### Data Dictionary

| Column    | Type    | Description |
|-----------|---------|-------------|
| Date      | date    | Trading day (YYYY-MM-DD) |
| Ticker    | string  | Stock symbol |
| Open      | float   | Price at market open (USD) |
| High      | float   | Highest price during the day (USD) |
| Low       | float   | Lowest price during the day (USD) |
| Close     | float   | Price at market close, adjusted for stock splits only (USD) |
| Adj Close | float   | Close price adjusted for both splits and dividends (USD) — use this for returns |
| Volume    | integer | Number of shares traded during the day |

### Data Quality
- No missing values and no duplicate (Date, Ticker) rows.
- All tickers share the same set of trading dates.
- Stock splits (AMZN & GOOGL 2022, NVDA 2024) are already reflected in prices.

  ## Engineered Features (Stage 3)

File: `data/clean/market_minds_features.csv` — one row per ticker per trading day.

| Column | Description |
|---|---|
| `Close_lag_N` | Close price N trading days ago (N = 1, 2, 3, 5) |
| `Return_1d` | Daily return: Close / previous Close − 1 |
| `MA_N` | Simple moving average of Close over N days (5, 10, 20, 50) |
| `Volatility_N` | Rolling std of `Return_1d` over N days (10, 20) |
| `Volume_MA_N` | Moving average of Volume over N days (10, 20) |
| `Volume_Ratio` | Volume / `Volume_MA_20` |
| `RSI_14` | Relative Strength Index (14 days), 0–100 |
| `BB_Mid`, `BB_Std` | 20-day mean and std of Close |
| `BB_Upper`, `BB_Lower` | `BB_Mid` ± 2 × `BB_Std` |
| `BB_Width` | (`BB_Upper` − `BB_Lower`) / `BB_Mid` |
| `EMA_12`, `EMA_26` | Approximate exponential moving averages of Close |
| `MACD` | `EMA_12` − `EMA_26` |
| `MACD_Signal` | 9-day EMA of `MACD` |
| `MACD_Hist` | `MACD` − `MACD_Signal` |
| `Day_of_Week` | 1 = Sunday … 7 = Saturday |
| `Month` | 1–12 |
| `Target_Close` | Next trading day's Close (regression target) |
| `Target_Direction` | 1 if next Close > today's Close, else 0 (classification target) |
