from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline


FEATURE_COLS = [
    "rev_qoq",
    "rev_yoy",
    "rev_surprise_pct",
    "log_return",
    "vol_21d_ann",
    "drawdown",
]


@dataclass
class ModelSummary:
    ticker: str
    target: str
    n_obs: int
    hac_r2: float
    hac_coef_rev_yoy: float
    hac_pval_rev_yoy: float
    cv_rmse_baseline: float
    cv_rmse_ridge: float
    cv_rmse_hgb: float


def fit_hac_volatility_model(panel: pd.DataFrame, target: str = "fwd_vol_21d_ann"):
    """Fit OLS with Newey-West (HAC) standard errors on lagged features."""
    cols = [c for c in FEATURE_COLS if c in panel.columns]
    sub = panel[cols + [target]].dropna().copy()
    if len(sub) < 40:
        raise ValueError(f"Insufficient rows ({len(sub)}) to fit HAC model for {target}.")

    X = sm.add_constant(sub[cols], has_constant="add")
    y = sub[target]
    max_lags = min(21, max(1, len(sub) // 10))
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": max_lags})
    return model, sub


def evaluate_timeseries_cv(
    panel: pd.DataFrame,
    target: str = "fwd_vol_21d_ann",
    n_splits: int = 5,
) -> dict[str, float]:
    """Evaluate baseline vs Ridge vs HistGradientBoosting using TimeSeriesSplit."""
    cols = [c for c in FEATURE_COLS if c in panel.columns]
    sub = panel[cols + [target]].dropna().reset_index(drop=True)
    if len(sub) <= n_splits + 20:
        raise ValueError(f"Insufficient rows ({len(sub)}) for {n_splits}-split TimeSeriesSplit.")

    X = sub[cols]
    y = sub[target].to_numpy()
    tscv = TimeSeriesSplit(n_splits=n_splits)

    base_sq_err: list[np.ndarray] = []
    ridge_sq_err: list[np.ndarray] = []
    hgb_sq_err: list[np.ndarray] = []

    ridge_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    hgb_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=150, random_state=42)),
        ]
    )

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Expanding-window mean baseline (no future leakage)
        base_pred = np.full_like(y_test, fill_value=float(np.mean(y_train)), dtype=float)
        base_sq_err.append((y_test - base_pred) ** 2)

        ridge_pipe.fit(X_train, y_train)
        ridge_pred = ridge_pipe.predict(X_test)
        ridge_sq_err.append((y_test - ridge_pred) ** 2)

        hgb_pipe.fit(X_train, y_train)
        hgb_pred = hgb_pipe.predict(X_test)
        hgb_sq_err.append((y_test - hgb_pred) ** 2)

    return {
        "cv_rmse_baseline": float(np.sqrt(np.mean(np.concatenate(base_sq_err)))),
        "cv_rmse_ridge": float(np.sqrt(np.mean(np.concatenate(ridge_sq_err)))),
        "cv_rmse_hgb": float(np.sqrt(np.mean(np.concatenate(hgb_sq_err)))),
        "n_obs": int(len(sub)),
    }


def summarize_ticker_models(ticker: str, panel: pd.DataFrame, target: str = "fwd_vol_21d_ann", n_splits: int = 5) -> ModelSummary:
    hac_model, _ = fit_hac_volatility_model(panel, target=target)
    cv = evaluate_timeseries_cv(panel, target=target, n_splits=n_splits)

    return ModelSummary(
        ticker=ticker,
        target=target,
        n_obs=cv["n_obs"],
        hac_r2=float(hac_model.rsquared),
        hac_coef_rev_yoy=float(hac_model.params.get("rev_yoy", np.nan)),
        hac_pval_rev_yoy=float(hac_model.pvalues.get("rev_yoy", np.nan)),
        cv_rmse_baseline=cv["cv_rmse_baseline"],
        cv_rmse_ridge=cv["cv_rmse_ridge"],
        cv_rmse_hgb=cv["cv_rmse_hgb"],
    )
