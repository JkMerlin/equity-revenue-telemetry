from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from src.config import DATA_RAW_DIR, TickerSpec


def fetch_html_with_retry(
    url: str,
    cache_path: Optional[Path] = None,
    retries: int = 3,
    backoff_sec: float = 1.5,
    timeout_sec: float = 20.0,
) -> str:
    """Download HTML with retries and optional local caching."""
    if cache_path is not None and cache_path.exists():
        return cache_path.read_text(encoding="utf-8")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout_sec)
            resp.raise_for_status()
            html = resp.text
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(html, encoding="utf-8")
            return html
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(backoff_sec * attempt)

    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts") from last_err


def parse_revenue_table_from_html(html: str) -> pd.DataFrame:
    """Extract quarterly revenue table (Date, Revenue in USD millions) cleanly."""
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("tbody")
    if len(tables) < 2:
        # Fallback to pandas.read_html if tbody layout differs
        parsed = pd.read_html(io.StringIO(html))
        if len(parsed) < 2:
            raise ValueError("Expected at least two tables in revenue HTML.")
        df = parsed[1].copy()
        df.columns = ["Date", "Revenue"]
        return df

    rows: list[dict[str, str]] = []
    for tr in tables[1].find_all("tr"):
        cols = [td.get_text(strip=True) for td in tr.find_all("td")]
        if len(cols) >= 2:
            rows.append({"Date": cols[0], "Revenue": cols[1]})

    return pd.DataFrame(rows, columns=["Date", "Revenue"])


def fetch_price_history(
    symbol: str,
    period: str = "max",
    cache_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Fetch OHLCV history from yfinance and normalize Date to UTC-naive timestamp."""
    if cache_path is not None and cache_path.exists():
        df = pd.read_csv(cache_path)
        df["Date"] = pd.to_datetime(df["Date"])
        return df

    ticker = yf.Ticker(symbol)
    hist = ticker.history(period=period)
    if hist.empty:
        raise ValueError(f"No price history returned for {symbol}.")

    df = hist.reset_index()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df["Date"] = pd.to_datetime(df["Date"], utc=True).dt.tz_localize(None)
    keep_cols = [c for c in ["Date", "Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep_cols].sort_values("Date").reset_index(drop=True)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)

    return df


def ingest_ticker(spec: TickerSpec, period: str = "max", raw_dir: Path = DATA_RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest both price history and quarterly revenue for a ticker."""
    price_cache = raw_dir / f"{spec.symbol.lower()}_prices.csv"
    html_cache = raw_dir / f"{spec.symbol.lower()}_revenue.html"

    prices = fetch_price_history(spec.symbol, period=period, cache_path=price_cache)
    html = fetch_html_with_retry(spec.revenue_url, cache_path=html_cache)
    revenue_raw = parse_revenue_table_from_html(html)
    revenue_raw["Ticker"] = spec.symbol
    prices["Ticker"] = spec.symbol
    return prices, revenue_raw
