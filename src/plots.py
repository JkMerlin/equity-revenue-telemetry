from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import FIGURES_DIR


def save_static_telemetry_chart(
    panel: pd.DataFrame,
    revenue_clean: pd.DataFrame,
    ticker_name: str,
    symbol: str,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Save a 3-panel static PNG (Price + Drawdown, Rolling Vol, Quarterly Revenue)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{symbol.lower()}_telemetry.png"

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=False)
    fig.suptitle(f"{ticker_name} ({symbol}) — Price, Risk & Revenue Telemetry", fontsize=14, fontweight="bold")

    # 1. Share Price & Drawdown
    ax_price = axes[0]
    ax_price.plot(panel["Date"], panel["close"], color="#1f77b4", linewidth=1.3, label="Close Price ($)")
    ax_price.set_ylabel("Price ($US)", color="#1f77b4")
    ax_price.grid(alpha=0.25)

    ax_dd = ax_price.twinx()
    ax_dd.fill_between(panel["Date"], panel["drawdown"] * 100, 0, color="#d62728", alpha=0.18, label="Drawdown (%)")
    ax_dd.set_ylabel("Drawdown (%)", color="#d62728")
    ax_dd.set_ylim(-100, 5)
    ax_price.set_title("Historical Share Price & Peak-to-Trough Drawdown", fontsize=11)

    # 2. Rolling Realized Volatility
    ax_vol = axes[1]
    if "vol_21d_ann" in panel.columns:
        ax_vol.plot(panel["Date"], panel["vol_21d_ann"] * 100, color="#ff7f0e", linewidth=1.0, alpha=0.85, label="21d Ann. Vol (%)")
    if "vol_63d_ann" in panel.columns:
        ax_vol.plot(panel["Date"], panel["vol_63d_ann"] * 100, color="#9467bd", linewidth=1.3, label="63d Ann. Vol (%)")
    ax_vol.set_ylabel("Ann. Volatility (%)")
    ax_vol.set_title("Rolling Realized Volatility Regimes", fontsize=11)
    ax_vol.legend(loc="upper left", frameon=False)
    ax_vol.grid(alpha=0.25)

    # 3. Quarterly Revenue Bars
    ax_rev = axes[2]
    ax_rev.bar(revenue_clean["Date"], revenue_clean["Revenue_M"], width=65, color="#2ca02c", alpha=0.85, label="Quarterly Revenue")
    ax_rev.set_ylabel("Revenue ($US Millions)")
    ax_rev.set_xlabel("Date")
    ax_rev.set_title("Quarterly Revenue (Point-in-Time Scraped History)", fontsize=11)
    ax_rev.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_rev.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_rev.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_interactive_dashboard_html(
    panel: pd.DataFrame,
    revenue_clean: pd.DataFrame,
    ticker_name: str,
    symbol: str,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Save an interactive 3-row Plotly HTML dashboard."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{symbol.lower()}_dashboard.html"

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            f"{ticker_name} ({symbol}) Share Price",
            "Rolling Annualized Volatility (%)",
            "Quarterly Revenue ($US Millions)",
        ),
        row_heights=[0.42, 0.28, 0.30],
    )

    fig.add_trace(
        go.Scatter(x=panel["Date"], y=panel["close"], name="Close ($)", line=dict(color="#1f77b4", width=1.6)),
        row=1,
        col=1,
    )

    if "vol_21d_ann" in panel.columns:
        fig.add_trace(
            go.Scatter(x=panel["Date"], y=panel["vol_21d_ann"] * 100, name="21d Vol (%)", line=dict(color="#ff7f0e", width=1.1)),
            row=2,
            col=1,
        )
    if "vol_63d_ann" in panel.columns:
        fig.add_trace(
            go.Scatter(x=panel["Date"], y=panel["vol_63d_ann"] * 100, name="63d Vol (%)", line=dict(color="#9467bd", width=1.4)),
            row=2,
            col=1,
        )

    fig.add_trace(
        go.Bar(x=revenue_clean["Date"], y=revenue_clean["Revenue_M"], name="Quarterly Revenue ($M)", marker_color="#2ca02c"),
        row=3,
        col=1,
    )

    fig.update_layout(
        title_text=f"{ticker_name} ({symbol}) — Interactive Equity & Revenue Telemetry",
        height=820,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path
