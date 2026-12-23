# Equity & Revenue Analytics Pipeline: TSLA vs. GME

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE) [![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

## Business Context & Role

In this project, I take on the role of a **Data Scientist / Data Analyst at a startup investment firm** dedicated to helping retail and institutional clients make data-driven equity decisions.

**The Objective:** Build a reproducible, end-to-end Python pipeline that ingests multi-source financial data—historical share prices via market APIs and quarterly revenue via web scraping—validates and aligns the datasets without look-ahead bias, and surfaces actionable patterns in an interactive dashboard.

---

## Core Analytical Question

> **How do quarterly revenue growth regimes and surprises relate to equity return volatility and drawdown behavior in high-beta stocks (Tesla vs. GameStop)?**

Rather than stopping at descriptive line charts, this repository bridges raw data ingestion with quantitative diagnostics—separating fundamental revenue trajectories from market-driven price extremes (such as GameStop's 2021 short squeeze).

---

## Architecture & Repository Structure

The original ad-hoc notebook workflow has been refactored into a modular, testable Python package:

```text
equity-revenue-analytics/
├── README.md                  # Executive summary, architecture, and setup
├── environment.yml            # Pinned Conda environment (Python 3.12)
├── src/
│   ├── config.py              # Tickers, date bounds, and path configurations
│   ├── ingest.py              # yfinance API + resilient HTML table scraping
│   ├── features.py            # Log returns, realized volatility, drawdowns, YoY/QoQ growth
│   ├── models.py              # Newey-West OLS & TimeSeriesSplit Ridge/GBM baselines
│   └── dashboard.py           # Interactive Plotly multi-panel dashboard & PNG exports
├── tests/
│   └── test_features.py       # Unit tests for schema contracts, nulls, and leakage checks
├── notebooks/
│   └── 01_eda_and_insights.ipynb
└── reports/
    └── figures/               # Static charts rendered for stakeholder review
```

---

## Key Technical Highlights

* **Defensive Multi-Source Ingestion (`src/ingest.py`):** Combines `yfinance` for daily OHLCV market data with `requests`, `BeautifulSoup`, and `pandas.read_html` for quarterly revenue extraction, wrapped with schema checks, currency-string sanitization, and null filtering.
* **Point-in-Time Feature Engineering (`src/features.py`):**
  * Computes daily **log returns**, **rolling annualized volatility** (21-day & 63-day windows), and **maximum drawdown** profiles.
  * Aligns quarterly revenue to trading calendars using lagged reporting windows to prevent **look-ahead bias**.
  * Engineers QoQ/YoY revenue growth and rolling revenue-trend residuals.
* **Statistical & ML Diagnostics (`src/models.py`):** Evaluates whether fundamental growth signals explain subsequent return volatility using autocorrelation-robust OLS (`statsmodels`) and regularized baselines (`scikit-learn` with `TimeSeriesSplit`).
* **Interactive Dashboarding (`src/dashboard.py`):** Replaces static single-axis plots with synchronized multi-panel `Plotly` visuals comparing historical share price, drawdown shading, and quarterly revenue trends.

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/equity-revenue-analytics.git
cd equity-revenue-analytics
```

### 2. Set up the environment

```bash
conda env create -f environment.yml
conda activate equity-analytics
```

### 3. Run tests and generate the dashboard

```bash
# Run data validation and feature tests
pytest tests/

# Execute the end-to-end pipeline and export dashboard artifacts
python -m src.dashboard
```

---

## Empirical Results (Point-in-Time, Zero Look-Ahead)

Target: 21-day forward annualized realized volatility (`fwd_vol_21d_ann`), evaluated with Newey-West (HAC) OLS inference and expanding-window `TimeSeriesSplit` out-of-sample RMSE.

| Ticker | Observations | HAC $R^2$ | `rev_yoy` Coef (HAC) | `rev_yoy` $p$-value | CV RMSE: Mean Baseline | CV RMSE: Ridge | CV RMSE: HistGradientBoosting |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TSLA** | 4,029 | 0.201 | +0.0077 | 0.130 | 0.214 | **0.201** | 0.256 |
| **GME** | 5,204 | 0.351 | -0.1623 | 0.145 | 0.639 | **0.574** | 0.632 |

### Key Takeaways
- **No false-positive fundamental signal:** After accounting for serial correlation with HAC standard errors and filing-lag alignment, lagged `rev_yoy` does not show a statistically significant effect on 21-day forward volatility at the 5% level for either TSLA or GME.
- **Regularization beats tree complexity on noisy panels:** `Ridge` improves out-of-sample RMSE over the expanding-window mean baseline by ~6.1% on TSLA (`0.214` → `0.201`) and ~10.1% on GME (`0.639` → `0.574`), whereas `HistGradientBoostingRegressor` degrades on TSLA (`0.256`) due to overfitting.

### Visual Telemetry
![TSLA Telemetry](reports/figures/tsla_telemetry.png)
![GME Telemetry](reports/figures/gme_telemetry.png)

---

## Data Limitations & Caveats

* **Historical Snapshot Scope:** The scraped revenue tables rely on archived HTML snapshots rather than live SEC EDGAR XBRL filings; as a result, figures are subject to historical cutoffs and do not capture subsequent restatements.
* **Split & Dividend Adjustments:** Market prices pulled from `yfinance` reflect split-adjusted historical series, which should be paired with total-return benchmarks when evaluating long-horizon performance.
* **Not Financial Advice:** This repository is strictly for educational and portfolio demonstration purposes.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.