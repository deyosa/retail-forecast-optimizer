"""Model performance monitoring and drift detection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else 0.0


def rolling_accuracy(
    test_preds: pd.DataFrame,
    window: int = 4,
    actual_col: str = "sales_units",
    pred_col: str = "prediction",
) -> pd.DataFrame:
    """
    Compute WMAPE over rolling windows of the holdout test set.

    Returns a DataFrame with columns [date_end, wmape, n_rows].
    Useful for spotting whether accuracy degrades toward the end of the holdout
    period — an early signal of model drift.
    """
    df    = test_preds.sort_values("date").copy()
    dates = sorted(df["date"].unique())

    if len(dates) < window:
        return pd.DataFrame(columns=["date_end", "wmape", "n_rows"])

    rows: list[dict] = []
    for i in range(window - 1, len(dates)):
        window_dates = dates[i - window + 1 : i + 1]
        chunk = df[df["date"].isin(window_dates)]
        w = _wmape(
            chunk[actual_col].to_numpy(dtype=float),
            chunk[pred_col].to_numpy(dtype=float),
        )
        rows.append({
            "date_end": dates[i],
            "wmape":    w,
            "n_rows":   len(chunk),
        })

    return pd.DataFrame(rows)


def detect_drift(
    rolling: pd.DataFrame,
    baseline_wmape: float,
    threshold: float = 0.20,
) -> dict:
    """
    Flag whether the most recent rolling WMAPE has degraded by more than
    `threshold` (relative) compared to the overall baseline WMAPE.

    threshold=0.20 means a >20% relative increase triggers a warning,
    e.g. baseline WMAPE 10% → recent WMAPE > 12% triggers drift.
    """
    if rolling.empty or baseline_wmape == 0:
        return {
            "drift_detected":  False,
            "recent_wmape":    baseline_wmape,
            "baseline_wmape":  baseline_wmape,
            "relative_change": 0.0,
            "threshold":       threshold,
        }

    recent_wmape = float(rolling.iloc[-1]["wmape"])
    rel_change   = (recent_wmape - baseline_wmape) / baseline_wmape

    return {
        "drift_detected":  rel_change > threshold,
        "recent_wmape":    recent_wmape,
        "baseline_wmape":  baseline_wmape,
        "relative_change": rel_change,
        "threshold":       threshold,
    }


def generate_monitoring_summary(
    test_preds: pd.DataFrame,
    baseline_wmape: float,
    window: int = 4,
    drift_threshold: float = 0.20,
) -> dict:
    """
    Full monitoring report combining rolling accuracy and drift detection.

    Returns a dict with keys:
        rolling_df    — DataFrame of rolling WMAPE values
        drift_info    — drift detection result dict
        baseline_wmape — overall baseline WMAPE
    """
    rolling    = rolling_accuracy(test_preds, window=window)
    drift_info = detect_drift(rolling, baseline_wmape, threshold=drift_threshold)

    return {
        "rolling_df":     rolling,
        "drift_info":     drift_info,
        "baseline_wmape": baseline_wmape,
    }
