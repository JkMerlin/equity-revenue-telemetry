from __future__ import annotations

import numpy as np
import pandas as pd


def clean_revenue_data(revenue_raw: pd.DataFrame) -> pd.DataFrame:
    """Parse quarterly revenue dates and numeric USD-millions values cleanly."""
    df = revenue_raw.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Revenue_M"] = (
        df["Revenue"]
        .astype(str)
        .str.replace(r"[$,]", "", regex=True)
        .str.strip()
        .replace({"": np.nan, "None": np.nan, "nan": np.nan})
    )
    df["Revenue_M"] = pd.to_numeric(df["Revenue_M"], errors="coerce")

    df = (
        df.dropna(subset=["Date", "Revenue_M"])
        .sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )

    df["rev_qoq"] = df["Revenue_M"].pct_change(1)
    df["rev_yoy"] = df["Revenue_M"].pct_change(4)
    df["rev_trend_4q"] = df["Revenue_M"].rolling(4, min_periods=2).mean()
    df["rev_surprise_pct"] = (df["Revenue_M"] - df["rev_trend_4q"]) / df["rev_trend_4q"].replace(0, np.nan)

    keep_cols = [c for c in ["Ticker", "Date", "Revenue_M", "rev_qoq", "rev_yoy", "rev_surprise_pct"] if c in df.columns]
    return df[keep_cols]


def compute_price_features(prices: pd.DataFrame, vol_windows: tuple[int, ...] = (21, 63)) -> pd.DataFrame:
    """Compute log returns, rolling realized volatility, and drawdowns."""
    df = prices.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

    df["close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df["fwd_ret_21d"] = np.log(df["close"].shift(-21) / df["close"])

    for w in vol_windows:
        df[f"vol_{w}d_ann"] = df["log_return"].rolling(w, min_periods=max(5, w // 2)).std() * np.sqrt(252)
        df[f"fwd_vol_{w}d_ann"] = df[f"vol_{w}d_ann"].shift(-w)

    running_max = df["close"].cummax()
    df["drawdown"] = (df["close"] / running_max) - 1.0
    df["max_drawdown_to_date"] = df["drawdown"].cummin()

    return df


def align_point_in_time_panel(
    prices: pd.DataFrame,
    revenue_clean: pd.DataFrame,
    filing_lag_days: int = 45,
    vol_windows: tuple[int, ...] = (21, 63),
) -> pd.DataFrame:
    """Merge daily prices with lagged quarterly revenue to prevent look-ahead leakage."""
    price_feat = compute_price_features(prices, vol_windows=vol_windows)
    price_feat["Date"] = pd.to_datetime(price_feat["Date"]).astype("datetime64[us]")

    rev = revenue_clean.copy()
    rev["available_date"] = (
        pd.to_datetime(rev["Date"]) + pd.to_timedelta(filing_lag_days, unit="D")
    ).astype("datetime64[us]")
    rev = rev.sort_values("available_date").reset_index(drop=True)

    panel = pd.merge_asof(
        price_feat.sort_values("Date"),
        rev.drop(columns=["Ticker"], errors="ignore"),
        left_on="Date",
        right_on="available_date",
        direction="backward",
        suffixes=("", "_quarter_end"),
    )
    return panel

