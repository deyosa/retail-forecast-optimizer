"""Model training, evaluation, and multi-week forecasting for retail demand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    make_future_scenario_features,
    prepare_training_frame,
)


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def wmape(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(np.asarray(y_true) - y_pred)) / denom) if denom > 0 else 0.0


def mape_safe(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    mask   = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))) if mask.any() else 0.0


def evaluate_model(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE":   float(mean_absolute_error(y_true, y_pred)),
        "RMSE":  float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE":  mape_safe(y_true, y_pred),
        "WMAPE": wmape(y_true, y_pred),
    }


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    numeric_transformer: Any = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("categorical", make_one_hot_encoder(), CATEGORICAL_FEATURES),
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def candidate_models() -> dict[str, Pipeline]:
    return {
        "ridge": Pipeline([
            ("preprocess", build_preprocessor(scale_numeric=True)),
            ("model", Ridge(alpha=2.0)),
        ]),
        "random_forest": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=350, max_depth=16, min_samples_leaf=3,
                random_state=42, n_jobs=-1,
            )),
        ]),
        "gradient_boosting": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", GradientBoostingRegressor(
                n_estimators=350, learning_rate=0.035, max_depth=4,
                random_state=42,
            )),
        ]),
    }


def time_based_split(
    model_frame: pd.DataFrame,
    test_weeks: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = model_frame["date"].max() - pd.Timedelta(weeks=test_weeks)
    return (
        model_frame[model_frame["date"] <= cutoff].copy(),
        model_frame[model_frame["date"] > cutoff].copy(),
    )


def compute_prediction_intervals(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_pred: pd.DataFrame,
    confidence: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Residual-based prediction intervals.

    Computes the empirical distribution of training residuals and uses
    the (alpha/2) and (1 - alpha/2) quantiles as the interval offset.
    This is a computationally cheap approximation; for production use
    consider conformalized quantile regression.

    Returns:
        point_pred  — model predictions on X_pred
        lower_bound — lower bound of the confidence interval (clipped at 0)
        upper_bound — upper bound of the confidence interval
    """
    alpha     = 1.0 - confidence
    residuals = np.asarray(y_train, dtype=float) - model.predict(X_train)
    r_lo      = np.percentile(residuals, alpha / 2 * 100)
    r_hi      = np.percentile(residuals, (1 - alpha / 2) * 100)

    point = model.predict(X_pred)
    return point, np.maximum(0.0, point + r_lo), point + r_hi


def forecast_horizon(
    model: Pipeline,
    history: pd.DataFrame,
    n_weeks: int = 8,
) -> pd.DataFrame:
    """
    Recursively forecast n_weeks ahead using a no-promo baseline.

    Each week's prediction is fed back into the working history so the
    next week can use it as a lag feature.  Uncertainty compounds with
    the horizon — treat long-range forecasts as directional only.

    Returns a DataFrame with columns:
        date, sku, category, account, predicted_units, week_ahead
    """
    history = history.copy()
    history["date"] = pd.to_datetime(history["date"])
    all_rows: list[pd.DataFrame] = []

    for week_ahead in range(1, n_weeks + 1):
        next_date = history["date"].max() + pd.Timedelta(weeks=1)

        # Latest state per item — used as the base for the scenario
        latest = (
            history.sort_values("date")
            .groupby(["sku", "account"], as_index=False)
            .last()
        )
        scenario = latest.copy()
        scenario["date"]         = next_date
        scenario["promo_type"]   = "None"
        scenario["discount_pct"] = 0.0
        scenario["ad_spend"]     = 0.0
        scenario["holiday"]      = int(next_date.month in [11, 12])

        features = make_future_scenario_features(history, scenario)
        X        = features[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
        preds    = np.maximum(0, model.predict(X)).round(0).astype(int)

        week_result = scenario[["date", "sku", "category", "account"]].copy()
        week_result["predicted_units"] = preds
        week_result["week_ahead"]      = week_ahead
        all_rows.append(week_result)

        # Add predictions to history so subsequent weeks can use them as lags
        synthetic = scenario.copy()
        synthetic[TARGET] = preds
        common   = [c for c in history.columns if c in synthetic.columns]
        history  = pd.concat([history, synthetic[common]], ignore_index=True)

    return pd.concat(all_rows, ignore_index=True)


def train_and_select_model(
    raw_df: pd.DataFrame,
    output_dir: str | Path = "outputs",
    test_weeks: int = 16,
) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Train Ridge, Random Forest, and Gradient Boosting; select best by WMAPE.

    Returns (best_model, metrics_df, test_predictions, model_frame).
    test_predictions includes lower_80 and upper_80 prediction interval columns.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_frame = prepare_training_frame(raw_df)
    train_df, test_df = time_based_split(model_frame, test_weeks=test_weeks)

    X_train = train_df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y_train = train_df[TARGET]
    X_test  = test_df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y_test  = test_df[TARGET]

    results: dict[str, dict]  = {}
    fitted:  dict[str, Pipeline] = {}

    for name, pipeline in candidate_models().items():
        pipeline.fit(X_train, y_train)
        preds   = pipeline.predict(X_test)
        results[name] = {"model": name, **evaluate_model(y_test, preds)}
        fitted[name]  = pipeline

    metrics_df = pd.DataFrame(results.values()).sort_values("WMAPE")
    best_name  = str(metrics_df.iloc[0]["model"])
    best_model = fitted[best_name]

    # Point predictions + 80% prediction intervals on the holdout set
    point, lower_80, upper_80 = compute_prediction_intervals(
        best_model, X_train, y_train, X_test, confidence=0.80
    )

    test_predictions = test_df[["date", "sku", "account", TARGET]].copy()
    test_predictions["prediction"]     = point.round(2)
    test_predictions["lower_80"]       = lower_80.round(1)
    test_predictions["upper_80"]       = upper_80.round(1)
    test_predictions["absolute_error"] = (test_predictions[TARGET] - test_predictions["prediction"]).abs()

    metrics_df.to_csv(output_dir / "model_metrics.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    joblib.dump(best_model, output_dir / "best_retail_forecast_model.joblib")

    return best_model, metrics_df, test_predictions, model_frame
