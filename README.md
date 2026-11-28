# Market Minds — Stock Price Prediction

Predicting daily stock prices for five major tech companies (AAPL, MSFT, GOOGL, AMZN, NVDA) using **Apache Spark (PySpark)** for data processing and machine learning, with an interactive **Streamlit** dashboard to explore the data and model results.

> ⚠️ This project is for educational purposes only and is not financial advice.

---

## Project Status

| # | Stage | Owner | Status |
|---|-------|-------|--------|
| 1 | Data Collection | Person 1 | ✅ Done |
| 2 | Spark Preprocessing | Person 2 | 🔄 In progress |
| 3 | Feature Engineering (Spark) | Person 3 | ⏳ Not started |
| 4 | Exploratory Data Analysis | Person 4 | ⏳ Not started |
| 5 | Baseline Model (Spark MLlib) | Person 5 | ⏳ Not started |
| 6 | Dashboard & Repo Setup | Person 6 | 🔄 In progress |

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

**Requirements:** Python 3.10+ and Java 8, 11 or 17 (needed by PySpark).

```bash
git clone https://github.com/malak7122006elakrt-dev/market-minds-stock-prediction.git
cd market-minds-stock-prediction
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> Running in Google Colab? Just run `!pip install -r requirements.txt` in the first cell — Java is already available.

## How to Run

**Notebooks** — run them in order from the `notebooks/` folder:

```bash
jupyter notebook notebooks/
```

**Dashboard** — run from the project root:

```bash
streamlit run dashboard/app.py
```

---

## Methodology

_To be completed as the project progresses: preprocessing steps, Spark usage, features, models, and evaluation._

## Results

_To be completed after modeling._
