"""Trade promotion scenario generator and optimizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, make_future_scenario_features

PROMO_FIXED_COST = {"None": 0, "Display": 800, "Feature": 1200, "Bundle": 1500}


def build_candidate_scenarios(history: pd.DataFrame) -> pd.DataFrame:
    """Create future promotion candidates for each SKU/account combination."""
    history = history.copy()
    history["date"] = pd.to_datetime(history["date"])
    latest = history.sort_values("date").groupby(["sku", "account"], as_index=False).tail(1)
    next_date = history["date"].max() + pd.Timedelta(weeks=1)

    rows: list[dict] = []
    for _, row in latest.iterrows():
        for promo_type in ["None", "Display", "Feature", "Bundle"]:
            valid_discounts = [0.0] if promo_type == "None" else [0.05, 0.10, 0.15, 0.20]
            valid_ad_spend = [0.0] if promo_type == "None" else [1000.0, 2500.0, 5000.0, 8000.0]

            for discount_pct in valid_discounts:
                for ad_spend in valid_ad_spend:
                    rows.append(
                        {
                            "date": next_date,
                            "sku": row["sku"],
                            "category": row["category"],
                            "account": row["account"],
                            "base_price": float(row["base_price"]),
                            "discount_pct": discount_pct,
                            "promo_type": promo_type,
                            "holiday": int(next_date.month in [11, 12]),
                            "ad_spend": ad_spend,
                            "competitor_price_index": float(row["competitor_price_index"]),
                            "stockout_rate": 0.015,
                        }
                    )

    return pd.DataFrame(rows)


def score_scenarios(model: Pipeline, history: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Predict sales and calculate financials for all candidate scenarios."""
    feature_rows = make_future_scenario_features(history, candidates)
    X = feature_rows[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    scored = candidates.copy()
    scored["predicted_sales_units"] = np.maximum(0, model.predict(X)).round(0).astype(int)
    scored["net_price"] = scored["base_price"] * (1 - scored["discount_pct"])
    scored["estimated_unit_cost"] = scored["base_price"] * 0.55
    scored["trade_spend"] = scored["ad_spend"] + scored["promo_type"].map(PROMO_FIXED_COST)
    scored["gross_profit"] = (
        scored["predicted_sales_units"] * (scored["net_price"] - scored["estimated_unit_cost"])
        - scored["trade_spend"]
    )
    return scored


def calculate_incremental_value(scored: pd.DataFrame) -> pd.DataFrame:
    """Compare each scenario against its no-promo baseline."""
    baseline = scored[scored["promo_type"] == "None"][
        ["sku", "account", "gross_profit", "predicted_sales_units"]
    ].rename(
        columns={
            "gross_profit": "baseline_profit",
            "predicted_sales_units": "baseline_sales_units",
        }
    )
    out = scored.merge(baseline, on=["sku", "account"], how="left")
    out["incremental_profit"] = out["gross_profit"] - out["baseline_profit"]
    out["incremental_units"] = out["predicted_sales_units"] - out["baseline_sales_units"]
    out["incremental_roi"] = np.where(
        out["trade_spend"] > 0,
        out["incremental_profit"] / out["trade_spend"],
        0,
    )
    return out


def optimize_trade_plan(
    model: Pipeline,
    history: pd.DataFrame,
    budget: float = 25000,
    output_dir: str | Path = "outputs",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Greedy selection of one best scenario per SKU/account under a total budget.

    This is intentionally transparent for a portfolio project. You can later upgrade
    this to integer programming using scipy or pulp.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = build_candidate_scenarios(history)
    scored = score_scenarios(model, history, candidates)
    scored = calculate_incremental_value(scored)

    best_per_item = (
        scored[scored["promo_type"] != "None"]
        .sort_values(["sku", "account", "incremental_profit", "incremental_roi"], ascending=[True, True, False, False])
        .groupby(["sku", "account"], as_index=False)
        .head(1)
    )

    selected_rows = []
    used_budget = 0.0
    for _, row in best_per_item.sort_values(
        ["incremental_roi", "incremental_profit"], ascending=False
    ).iterrows():
        if row["incremental_profit"] <= 0:
            continue
        if used_budget + row["trade_spend"] <= budget:
            selected_rows.append(row)
            used_budget += float(row["trade_spend"])

    selected = pd.DataFrame(selected_rows)
    if selected.empty:
        selected = scored[scored["promo_type"] == "None"].copy()

    scored.to_csv(output_dir / "all_promotion_scenarios.csv", index=False)
    selected.to_csv(output_dir / "optimized_trade_plan.csv", index=False)
    return scored, selected
