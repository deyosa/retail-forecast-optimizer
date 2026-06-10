"""Feature engineering utilities for retail forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd


CATEGORICAL_FEATURES = ["sku", "category", "account", "promo_type"]
NUMERIC_FEATURES = [
    "base_price",
    "discount_pct",
    "net_price",
    "holiday",
    "ad_spend",
    "competitor_price_index",
    "stockout_rate",
    "week",
    "month",
    "quarter",
    "year",
    "lag_1_sales",
    "lag_4_sales",
    "rolling_4_sales",
    "rolling_8_sales",
]
TARGET = "sales_units"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month.astype(int)
    df["quarter"] = df["date"].dt.quarter.astype(int)
    df["year"] = df["date"].dt.year.astype(int)
    df["net_price"] = df["base_price"] * (1 - df["discount_pct"])
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_time_features(df)
    df = df.sort_values(["sku", "account", "date"]).copy()
    group_cols = ["sku", "account"]

    df["lag_1_sales"] = df.groupby(group_cols)[TARGET].shift(1)
    df["lag_4_sales"] = df.groupby(group_cols)[TARGET].shift(4)
    df["rolling_4_sales"] = df.groupby(group_cols)[TARGET].transform(
        lambda s: s.shift(1).rolling(window=4, min_periods=2).mean()
    )
    df["rolling_8_sales"] = df.groupby(group_cols)[TARGET].transform(
        lambda s: s.shift(1).rolling(window=8, min_periods=3).mean()
    )

    return df


def prepare_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready rows and drop rows without historical lag context."""
    df = add_lag_features(df)
    required = CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET]
    df = df.dropna(subset=["lag_1_sales", "lag_4_sales", "rolling_4_sales", "rolling_8_sales"])
    return df[required + ["date"]].copy()


def make_future_scenario_features(
    history: pd.DataFrame,
    scenario_rows: pd.DataFrame,
) -> pd.DataFrame:
    """Create feature rows for future promotion scenarios.

    This avoids leakage between multiple scenario rows that share the same future date.
    Lag/rolling features are calculated only from actual historical sales.
    """
    history = history.copy()
    history["date"] = pd.to_datetime(history["date"])
    scenario_rows = add_time_features(scenario_rows)

    output_rows = []
    for _, scenario in scenario_rows.iterrows():
        item_history = history[
            (history["sku"] == scenario["sku"]) & (history["account"] == scenario["account"])
        ].sort_values("date")

        sales = item_history[TARGET].astype(float).tolist()
        lag_1 = sales[-1] if len(sales) >= 1 else np.nan
        lag_4 = sales[-4] if len(sales) >= 4 else lag_1
        rolling_4 = float(np.mean(sales[-4:])) if len(sales) >= 1 else np.nan
        rolling_8 = float(np.mean(sales[-8:])) if len(sales) >= 1 else np.nan

        row = scenario.to_dict()
        row.update(
            {
                "lag_1_sales": lag_1,
                "lag_4_sales": lag_4,
                "rolling_4_sales": rolling_4,
                "rolling_8_sales": rolling_8,
            }
        )
        output_rows.append(row)

    scenario_features = pd.DataFrame(output_rows)
    return scenario_features[CATEGORICAL_FEATURES + NUMERIC_FEATURES + ["date"]].copy()
