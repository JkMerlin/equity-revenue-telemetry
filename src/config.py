from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

@dataclass(frozen=True)
class TickerSpec:
    symbol: str
    name: str
    revenue_url: str
    filing_lag_days: int = 45

TICKERS: dict[str, TickerSpec] = {
    "TSLA": TickerSpec(
        symbol="TSLA",
        name="Tesla",
        revenue_url=(
            "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
            "IBMDeveloperSkillsNetwork-PY0220EN-SkillsNetwork/labs/project/revenue.htm"
        ),
    ),
    "GME": TickerSpec(
        symbol="GME",
        name="GameStop",
        revenue_url=(
            "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
            "IBMDeveloperSkillsNetwork-PY0220EN-SkillsNetwork/labs/project/stock.html"
        ),
    ),
}

@dataclass(frozen=True)
class AnalysisConfig:
    price_period: str = "max"
    vol_windows: tuple[int, ...] = (21, 63)
    cv_splits: int = 5
    tickers: dict[str, TickerSpec] = field(default_factory=lambda: TICKERS)
