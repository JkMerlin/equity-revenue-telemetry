from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.config import ARTIFACTS_DIR, FIGURES_DIR, TICKERS
from src.features import align_point_in_time_panel, clean_revenue_data
from src.ingest import ingest_ticker
from src.models import summarize_ticker_models
from src.plots import save_interactive_dashboard_html, save_static_telemetry_chart


def run_pipeline(
    tickers: list[str] | None = None,
    period: str = "max",
    artifacts_dir: Path = ARTIFACTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> list[dict]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    selected = tickers or list(TICKERS.keys())
    summaries: list[dict] = []

    for symbol in selected:
        sym = symbol.upper()
        if sym not in TICKERS:
            raise ValueError(f"Unsupported ticker '{symbol}'. Expected one of {list(TICKERS.keys())}.")

        spec = TICKERS[sym]
        prices, revenue_raw = ingest_ticker(spec, period=period)
        revenue_clean = clean_revenue_data(revenue_raw)
        panel = align_point_in_time_panel(
            prices=prices,
            revenue_clean=revenue_clean,
            filing_lag_days=spec.filing_lag_days,
        )

        panel_path = artifacts_dir / f"{sym.lower()}_panel.csv"
        rev_path = artifacts_dir / f"{sym.lower()}_revenue_clean.csv"
        panel.to_csv(panel_path, index=False)
        revenue_clean.to_csv(rev_path, index=False)

        save_static_telemetry_chart(panel, revenue_clean, spec.name, spec.symbol, output_dir=figures_dir)
        save_interactive_dashboard_html(panel, revenue_clean, spec.name, spec.symbol, output_dir=figures_dir)

        summary = summarize_ticker_models(ticker=spec.symbol, panel=panel)
        summaries.append(asdict(summary))

    metrics_path = artifacts_dir / "model_metrics.json"
    metrics_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run equity price & revenue telemetry pipeline.")
    parser.add_argument("--tickers", nargs="+", default=list(TICKERS.keys()), help="Ticker symbols (e.g. TSLA GME)")
    parser.add_argument("--period", default="max", help="yfinance history period (e.g. max, 5y)")
    args = parser.parse_args()

    results = run_pipeline(tickers=args.tickers, period=args.period)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
