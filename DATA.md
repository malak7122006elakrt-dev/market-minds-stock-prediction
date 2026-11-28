## Dataset

**Source:** Yahoo Finance, collected via the `yfinance` Python library (v0.2.66).
**Collected on:** 2026-11-27 (snapshot saved as `market_minds_stocks_raw.csv`).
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
