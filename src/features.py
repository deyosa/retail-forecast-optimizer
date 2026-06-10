"""Feature engineering utilities for retail forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL_FEATURES = ["sku", "category", "account", "promo_type"]

NUMERIC_FEATURES = [
    # Price features
    "base_price", "discount_pct", "net_price",
    # Contextual
    "holiday", "ad_spend", "competitor_price_index", "stockout_rate",
    # Calendar
    "week", "month", "quarter", "year",
    # Fourier seasonality terms (annual 52-week cycle)
    "sin_week_1", "cos_week_1", "sin_week_2", "cos_week_2",
    # Long-run trend proxy (monotonically increasing)
    "week_ordinal",
    # Demand history
    "lag_1_sales", "lag_4_sales", "rolling_4_sales", "rolling_8_sales",
    # Cold-start indicator
    "is_new_sku",
]

TARGET = "sales_units"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, Fourier, trend, and price features."""
    df = df.copy()
    df["date"]    = pd.to_datetime(df["date"])
    df["week"]    = df["date"].dt.isocalendar().week.astype(int)
    df["month"]   = df["date"].dt.month.astype(int)
    df["quarter"] = df["date"].dt.quarter.astype(int)
    df["year"]    = df["date"].dt.year.astype(int)

    df["net_price"] = df["base_price"] * (1.0 - df["discount_pct"])

    # Fourier terms — capture annual seasonality more smoothly than raw week/month
    w = df["week"].astype(float)
    df["sin_week_1"] = np.sin(2 * np.pi * w / 52)
    df["cos_week_1"] = np.cos(2 * np.pi * w / 52)
    df["sin_week_2"] = np.sin(4 * np.pi * w / 52)
    df["cos_week_2"] = np.cos(4 * np.pi * w / 52)

    # Monotonic trend proxy: avoids dataset-relative date arithmetic
    df["week_ordinal"] = (df["year"] - 2020) * 52 + df["week"]

    if "is_new_sku" not in df.columns:
        df["is_new_sku"] = 0

    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag and rolling demand features plus cold-start indicator."""
    df    = add_time_features(df)
    df    = df.sort_values(["sku", "account", "date"]).copy()
    group = ["sku", "account"]

    df["lag_1_sales"] = df.groupby(group)[TARGET].shift(1)
    df["lag_4_sales"] = df.groupby(group)[TARGET].shift(4)
    df["rolling_4_sales"] = df.groupby(group)[TARGET].transform(
        lambda s: s.shift(1).rolling(4, min_periods=2).mean()
    )
    df["rolling_8_sales"] = df.groupby(group)[TARGET].transform(
        lambda s: s.shift(1).rolling(8, min_periods=3).mean()
    )

    # Cumulative row count per item — used to flag early/cold-start periods
    df["is_new_sku"] = (df.groupby(group).cumcount() < 8).astype(int)

    return df


def _fill_cold_start_lags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill NaN lag features for new/sparse SKUs using category-level medians.
    This allows the model to generate forecasts for new products (cold start)
    using category averages rather than discarding those rows entirely.
    """
    df       = df.copy()
    lag_cols = ["lag_1_sales", "lag_4_sales", "rolling_4_sales", "rolling_8_sales"]

    for col in lag_cols:
        cat_fill = df.groupby("category")[col].transform(
            lambda s: s.fillna(s.median())
        )
        df[col] = df[col].fillna(cat_fill)
        df[col] = df[col].fillna(df[col].median())

    return df


def prepare_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build model-ready rows.
    Cold-start rows (new SKUs with NaN lags) are filled with category medians
    rather than dropped, so new products still contribute training signal.
    """
    df = add_lag_features(df)
    df = _fill_cold_start_lags(df)
    required = CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET]
    return df[required + ["date"]].copy()


def make_future_scenario_features(
    history: pd.DataFrame,
    scenario_rows: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build feature rows for future promotion scenarios without leakage.

    Lag/rolling features are derived solely from actual historical sales.
    For SKUs with fewer than min_history weeks, falls back to category-level
    median from the same history (cold-start handling).
    """
    history = history.copy()
    history["date"] = pd.to_datetime(history["date"])
    scenario_rows   = add_time_features(scenario_rows)

    # Pre-compute category medians from history for cold-start fallback
    cat_median: dict[str, float] = (
        history.groupby("category")[TARGET]
        .median()
        .to_dict()
    )
    global_median = float(history[TARGET].median())

    output_rows: list[dict] = []
    for _, scenario in scenario_rows.iterrows():
        item_hist = history[
            (history["sku"]     == scenario["sku"]) &
            (history["account"] == scenario["account"])
        ].sort_values("date")

        sales = item_hist[TARGET].astype(float).tolist()
        n     = len(sales)

        fallback = float(cat_median.get(str(scenario.get("category", "")), global_median))
        if np.isnan(fallback):
            fallback = global_median

        lag_1  = sales[-1]                    if n >= 1 else fallback
        lag_4  = sales[-4]                    if n >= 4 else (sales[-1] if n >= 1 else fallback)
        roll_4 = float(np.mean(sales[-4:]))   if n >= 2 else fallback
        roll_8 = float(np.mean(sales[-8:]))   if n >= 1 else fallback

        row = scenario.to_dict()
        row.update({
            "lag_1_sales":     lag_1,
            "lag_4_sales":     lag_4,
            "rolling_4_sales": roll_4,
            "rolling_8_sales": roll_8,
            "is_new_sku":      int(n < 8),
        })
        output_rows.append(row)

    out = pd.DataFrame(output_rows)
    return out[CATEGORICAL_FEATURES + NUMERIC_FEATURES + ["date"]].copy()
