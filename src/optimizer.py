"""Trade promotion scenario generator and budget optimizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, make_future_scenario_features

# Fixed costs per promotion type (execution / display fees)
PROMO_FIXED_COST: dict[str, float] = {
    "None": 0, "Display": 800, "Feature": 1200, "Bundle": 1500,
}

# Realistic COGS rates by category (fraction of base_price)
COGS_BY_CATEGORY: dict[str, float] = {
    "Beauty":    0.42,
    "Home Care": 0.50,
    "Food":      0.60,
}
DEFAULT_COGS_RATE = 0.55

# Minimum ad spend required per promo type (retailer commitment threshold)
MIN_PROMO_AD_SPEND: dict[str, float] = {
    "Display": 800.0,
    "Feature": 1_200.0,
    "Bundle":  1_000.0,
}

# Fraction of baseline units assumed cannibalized from secondary same-category
# promos at the same account (12% cross-SKU demand steal)
CANNIBALIZATION_RATE = 0.12

# scipy MILP available in scipy >= 1.7; fall back to greedy if not installed
try:
    from scipy.optimize import milp, LinearConstraint, Bounds as _Bounds
    _HAS_MILP = True
except ImportError:
    _HAS_MILP = False


def _cogs_rate(category: str) -> float:
    return COGS_BY_CATEGORY.get(category, DEFAULT_COGS_RATE)


def build_candidate_scenarios(history: pd.DataFrame) -> pd.DataFrame:
    """Create all valid future promotion candidates for every SKU/account."""
    history = history.copy()
    history["date"] = pd.to_datetime(history["date"])
    latest    = history.sort_values("date").groupby(["sku", "account"], as_index=False).tail(1)
    next_date = history["date"].max() + pd.Timedelta(weeks=1)

    rows: list[dict] = []
    for _, row in latest.iterrows():
        for promo_type in ["None", "Display", "Feature", "Bundle"]:
            valid_discounts = [0.0] if promo_type == "None" else [0.05, 0.10, 0.15, 0.20]
            min_ad = MIN_PROMO_AD_SPEND.get(promo_type, 0.0)
            valid_ad = (
                [0.0] if promo_type == "None"
                else [a for a in [1_000.0, 2_500.0, 5_000.0, 8_000.0] if a >= min_ad]
            )

            for discount_pct in valid_discounts:
                for ad_spend in valid_ad:
                    rows.append({
                        "date":                   next_date,
                        "sku":                    row["sku"],
                        "category":               row["category"],
                        "account":                row["account"],
                        "base_price":             float(row["base_price"]),
                        "discount_pct":           discount_pct,
                        "promo_type":             promo_type,
                        "holiday":                int(next_date.month in [11, 12]),
                        "ad_spend":               ad_spend,
                        "competitor_price_index": float(row["competitor_price_index"]),
                        "stockout_rate":          0.015,
                    })

    return pd.DataFrame(rows)


def score_scenarios(model: Pipeline, history: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Predict sales and compute per-scenario financials using category-level COGS."""
    feature_rows = make_future_scenario_features(history, candidates)
    X = feature_rows[CATEGORICAL_FEATURES + NUMERIC_FEATURES]

    scored = candidates.copy()
    scored["predicted_sales_units"] = np.maximum(0, model.predict(X)).round(0).astype(int)
    scored["net_price"]             = scored["base_price"] * (1.0 - scored["discount_pct"])
    scored["estimated_unit_cost"]   = scored.apply(
        lambda r: r["base_price"] * _cogs_rate(r["category"]), axis=1
    )
    scored["trade_spend"]  = scored["ad_spend"] + scored["promo_type"].map(PROMO_FIXED_COST)
    scored["gross_profit"] = (
        scored["predicted_sales_units"] * (scored["net_price"] - scored["estimated_unit_cost"])
        - scored["trade_spend"]
    )
    return scored


def calculate_incremental_value(scored: pd.DataFrame) -> pd.DataFrame:
    """Compare each scenario to the no-promo baseline for its SKU/account."""
    baseline = (
        scored[scored["promo_type"] == "None"][
            ["sku", "account", "gross_profit", "predicted_sales_units"]
        ]
        .rename(columns={
            "gross_profit":          "baseline_profit",
            "predicted_sales_units": "baseline_sales_units",
        })
    )
    out = scored.merge(baseline, on=["sku", "account"], how="left")
    out["incremental_profit"] = out["gross_profit"] - out["baseline_profit"]
    out["incremental_units"]  = out["predicted_sales_units"] - out["baseline_sales_units"]
    out["incremental_roi"]    = np.where(
        out["trade_spend"] > 0,
        out["incremental_profit"] / out["trade_spend"],
        0.0,
    )
    return out


def _ilp_select(candidates: pd.DataFrame, budget: float) -> pd.DataFrame:
    """
    Binary integer linear programme (requires scipy >= 1.7):
      maximise  sum(incremental_profit * x)
      subject to
        sum(trade_spend * x) <= budget          [budget constraint]
        sum_j x[i,j]         <= 1   for each i  [one promo per SKU/account]
        x in {0, 1}

    Returns selected rows, or empty DataFrame if MILP unavailable / infeasible.
    """
    if not _HAS_MILP:
        return pd.DataFrame()

    cands = (
        candidates[candidates["incremental_profit"] > 0]
        .copy()
        .reset_index(drop=True)
    )
    if cands.empty:
        return pd.DataFrame()

    n     = len(cands)
    items = cands[["sku", "account"]].drop_duplicates().reset_index(drop=True)
    n_i   = len(items)

    # Objective: minimise negative incremental profit
    c = -cands["incremental_profit"].values.astype(float)

    # Budget row + one row per item (at-most-one constraint)
    A_budget = cands["trade_spend"].values.astype(float).reshape(1, -1)
    A_items  = np.zeros((n_i, n), dtype=float)
    for idx, (_, item) in enumerate(items.iterrows()):
        mask = (cands["sku"] == item["sku"]) & (cands["account"] == item["account"])
        A_items[idx, mask.values] = 1.0

    A    = np.vstack([A_budget, A_items])
    b_lo = np.full(1 + n_i, -np.inf)
    b_hi = np.concatenate([[float(budget)], np.ones(n_i)])

    result = milp(
        c,
        constraints=LinearConstraint(A, b_lo, b_hi),
        integrality=np.ones(n),
        bounds=_Bounds(lb=np.zeros(n), ub=np.ones(n)),
    )

    if result.success:
        return cands.iloc[np.where(result.x > 0.5)[0]].copy()

    return pd.DataFrame()


def _greedy_select(candidates: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Greedy fallback: pick best-ROI scenario per item until budget exhausted."""
    best_per_item = (
        candidates[candidates["promo_type"] != "None"]
        .sort_values(
            ["sku", "account", "incremental_profit", "incremental_roi"],
            ascending=[True, True, False, False],
        )
        .groupby(["sku", "account"], as_index=False)
        .head(1)
    )

    selected: list[pd.Series] = []
    used = 0.0
    for _, row in best_per_item.sort_values(
        ["incremental_roi", "incremental_profit"], ascending=False
    ).iterrows():
        if row["incremental_profit"] <= 0:
            continue
        if used + row["trade_spend"] <= budget:
            selected.append(row)
            used += float(row["trade_spend"])

    return pd.DataFrame(selected)


def apply_cannibalization(selected: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce incremental profit and units for secondary promotions that compete
    within the same category and account (same-category cannibalization effect).

    The highest-ROI promotion in each category/account group is the 'primary'
    and is left unchanged.  All others take a CANNIBALIZATION_RATE penalty on
    their incremental units and corresponding profit.
    """
    if selected.empty or "category" not in selected.columns:
        return selected

    result = selected.copy()

    for (_, _), grp in selected.groupby(["category", "account"]):
        if len(grp) <= 1:
            continue

        ranked = grp.sort_values("incremental_roi", ascending=False)
        for rank, (idx, row) in enumerate(ranked.iterrows()):
            if rank == 0:
                continue  # Primary — no penalty

            baseline_units = float(row.get("baseline_sales_units") or 0)
            net_price      = float(row.get("net_price", row["base_price"]))
            unit_cost      = float(
                row.get("estimated_unit_cost", row["base_price"] * DEFAULT_COGS_RATE)
            )
            margin = max(0.0, net_price - unit_cost)

            stolen_units  = baseline_units * CANNIBALIZATION_RATE
            stolen_profit = stolen_units * margin

            result.loc[idx, "incremental_profit"] = max(
                0.0, float(result.loc[idx, "incremental_profit"]) - stolen_profit
            )
            if "incremental_units" in result.columns:
                result.loc[idx, "incremental_units"] = max(
                    0, int(result.loc[idx, "incremental_units"]) - int(stolen_units)
                )
            if "incremental_roi" in result.columns and float(result.loc[idx, "trade_spend"]) > 0:
                result.loc[idx, "incremental_roi"] = (
                    float(result.loc[idx, "incremental_profit"])
                    / float(result.loc[idx, "trade_spend"])
                )

    return result


def optimize_trade_plan(
    model: Pipeline,
    history: pd.DataFrame,
    budget: float = 25_000,
    output_dir: str | Path = "outputs",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Select the globally optimal promotion mix under a budget constraint.

    Strategy:
    1. Try binary ILP via scipy.optimize.milp (globally optimal)
    2. Fall back to greedy ROI-ranked selection if scipy is unavailable
    3. Apply same-category cannibalization adjustment to the final selection
    4. Final fallback: no-promo baseline if nothing profitable is found

    Returns (all_scored_scenarios, selected_plan).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = build_candidate_scenarios(history)
    scored     = score_scenarios(model, history, candidates)
    scored     = calculate_incremental_value(scored)

    selected = _ilp_select(scored, budget)
    if selected.empty:
        selected = _greedy_select(scored, budget)

    if not selected.empty:
        selected = apply_cannibalization(selected)

    if selected.empty:
        selected = scored[scored["promo_type"] == "None"].copy()

    scored.to_csv(output_dir / "all_promotion_scenarios.csv", index=False)
    selected.to_csv(output_dir / "optimized_trade_plan.csv", index=False)
    return scored, selected
