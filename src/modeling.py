"""Model training and evaluation for retail demand forecasting."""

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

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, prepare_training_frame


def make_one_hot_encoder() -> OneHotEncoder:
    """Create a OneHotEncoder compatible with newer and older sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def wmape(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.sum(np.abs(y_true))
    if denominator == 0:
        return 0.0
    return float(np.sum(np.abs(np.asarray(y_true) - y_pred)) / denominator)


def mape_safe(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    y_true_array = np.asarray(y_true)
    mask = y_true_array != 0
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs((y_true_array[mask] - y_pred[mask]) / y_true_array[mask])))


def evaluate_model(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": mape_safe(y_true, y_pred),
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
        "ridge": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(scale_numeric=True)),
                ("model", Ridge(alpha=2.0)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=350,
                        max_depth=16,
                        min_samples_leaf=3,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=350,
                        learning_rate=0.035,
                        max_depth=4,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def time_based_split(
    model_frame: pd.DataFrame,
    test_weeks: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = model_frame["date"].max() - pd.Timedelta(weeks=test_weeks)
    train_df = model_frame[model_frame["date"] <= cutoff].copy()
    test_df = model_frame[model_frame["date"] > cutoff].copy()
    return train_df, test_df


def train_and_select_model(
    raw_df: pd.DataFrame,
    output_dir: str | Path = "outputs",
    test_weeks: int = 16,
) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train several models and return the best model by WMAPE."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_frame = prepare_training_frame(raw_df)
    train_df, test_df = time_based_split(model_frame, test_weeks=test_weeks)

    X_train = train_df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y_train = train_df[TARGET]
    X_test = test_df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y_test = test_df[TARGET]

    rows = []
    fitted_models: dict[str, Pipeline] = {}

    for name, pipeline in candidate_models().items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = evaluate_model(y_test, predictions)
        rows.append({"model": name, **metrics})
        fitted_models[name] = pipeline

    metrics_df = pd.DataFrame(rows).sort_values("WMAPE")
    best_model_name = str(metrics_df.iloc[0]["model"])
    best_model = fitted_models[best_model_name]

    test_predictions = test_df[["date", "sku", "account", TARGET]].copy()
    test_predictions["prediction"] = best_model.predict(X_test).round(2)
    test_predictions["absolute_error"] = (
        test_predictions[TARGET] - test_predictions["prediction"]
    ).abs()

    metrics_df.to_csv(output_dir / "model_metrics.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    joblib.dump(best_model, output_dir / "best_retail_forecast_model.joblib")

    return best_model, metrics_df, test_predictions, model_frame
