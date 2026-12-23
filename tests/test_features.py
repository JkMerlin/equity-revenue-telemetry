import numpy as np
import pandas as pd

from src.features import align_point_in_time_panel, clean_revenue_data, compute_price_features


def test_clean_revenue_data_parses_currency_and_sorts():
    raw = pd.DataFrame(
        {
            "Ticker": ["TSLA", "TSLA", "TSLA"],
            "Date": ["2022-09-30", "2022-03-31", "2022-06-30"],
            "Revenue": ["$21,454", "$18,756", ""],
        }
    )
    cleaned = clean_revenue_data(raw)
    assert list(cleaned["Date"].dt.strftime("%Y-%m-%d")) == ["2022-03-31", "2022-09-30"]
    assert cleaned["Revenue_M"].tolist() == [18756.0, 21454.0]
    assert np.isclose(cleaned.loc[1, "rev_qoq"], (21454.0 - 18756.0) / 18756.0)


def test_align_point_in_time_panel_enforces_filing_lag():
    dates = pd.date_range("2022-01-01", periods=100, freq="D")
    prices = pd.DataFrame({"Date": dates, "Close": np.linspace(100, 150, len(dates))})
    rev_clean = pd.DataFrame(
        {
            "Ticker": ["TEST", "TEST"],
            "Date": pd.to_datetime(["2022-01-10", "2022-02-15"]),
            "Revenue_M": [1000.0, 2000.0],
            "rev_qoq": [np.nan, 1.0],
            "rev_yoy": [np.nan, np.nan],
            "rev_surprise_pct": [np.nan, np.nan],
        }
    )

    panel = align_point_in_time_panel(prices, rev_clean, filing_lag_days=30)
    # 2022-01-10 + 30d = 2022-02-09 -> before that, Revenue_M must be NaN
    before_avail = panel.loc[panel["Date"] < "2022-02-09", "Revenue_M"]
    assert before_avail.isna().all()
    at_avail = panel.loc[panel["Date"] == "2022-02-09", "Revenue_M"].iloc[0]
    assert at_avail == 1000.0


def test_compute_price_features_drawdown_non_positive():
    dates = pd.date_range("2023-01-01", periods=30, freq="B")
    prices = pd.DataFrame({"Date": dates, "Close": np.linspace(50, 100, len(dates))})
    feat = compute_price_features(prices)
    assert (feat["drawdown"] <= 1e-12).all()
