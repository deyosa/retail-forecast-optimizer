"""Data validation, cleaning, and quality reporting for retail sales data."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "date", "sku", "category", "account", "base_price",
    "discount_pct", "promo_type", "holiday", "ad_spend",
    "competitor_price_index", "stockout_rate", "sales_units",
]

NUMERIC_BOUNDS: dict[str, tuple] = {
    "discount_pct":           (0.0,  1.0),
    "holiday":                (0.0,  1.0),
    "stockout_rate":          (0.0,  1.0),
    "competitor_price_index": (0.3,  3.0),
    "ad_spend":               (0.0,  None),
    "base_price":             (0.01, None),
    "sales_units":            (0.0,  None),
}

VALID_PROMO_TYPES = {"None", "Display", "Feature", "Bundle"}


def validate_schema(df: pd.DataFrame) -> list[str]:
    """Return list of missing required columns."""
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def _standardize_promo_types(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    df = df.copy()
    mask  = ~df["promo_type"].astype(str).isin(VALID_PROMO_TYPES)
    count = int(mask.sum())
    df.loc[mask, "promo_type"] = "None"
    return df, count


def _fill_missing_weeks(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Detect gaps of 1-2 consecutive missing weeks per SKU/account and fill them
    via linear interpolation of sales_units; non-numeric fields are forward-filled.
    """
    df   = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    fill_rows: list[pd.Series] = []

    for (_, _), grp in df.groupby(["sku", "account"]):
        grp = grp.sort_values("date").reset_index(drop=True)
        for i in range(len(grp) - 1):
            curr, nxt = grp.loc[i], grp.loc[i + 1]
            gap = int(round((nxt["date"] - curr["date"]).days / 7)) - 1
            if 1 <= gap <= 2:
                for j in range(1, gap + 1):
                    alpha   = j / (gap + 1)
                    new_row = curr.copy()
                    new_row["date"]        = curr["date"] + pd.Timedelta(weeks=j)
                    new_row["sales_units"] = int(round(
                        (1 - alpha) * float(curr["sales_units"]) +
                        alpha       * float(nxt["sales_units"])
                    ))
                    new_row["discount_pct"] = 0.0
                    new_row["promo_type"]   = "None"
                    new_row["ad_spend"]     = 0.0
                    fill_rows.append(new_row)

    n_added = len(fill_rows)
    if fill_rows:
        df = pd.concat([df, pd.DataFrame(fill_rows)], ignore_index=True)
        df = df.sort_values(["sku", "account", "date"]).reset_index(drop=True)

    return df, n_added


def _winsorize_sales(
    df: pd.DataFrame,
    lower_pct: float = 0.01,
    upper_pct: float = 0.99,
) -> tuple[pd.DataFrame, int]:
    """Cap sales_units at per-SKU percentile bounds to remove extreme outliers."""
    df = df.copy()
    n_capped = 0
    for sku in df["sku"].unique():
        mask   = df["sku"] == sku
        lo     = df.loc[mask, "sales_units"].quantile(lower_pct)
        hi     = df.loc[mask, "sales_units"].quantile(upper_pct)
        before = df.loc[mask, "sales_units"].copy()
        df.loc[mask, "sales_units"] = df.loc[mask, "sales_units"].clip(lo, hi).round().astype(int)
        n_capped += int((df.loc[mask, "sales_units"] != before).sum())
    return df, n_capped


def _flag_new_skus(df: pd.DataFrame, min_weeks: int = 8) -> tuple[pd.DataFrame, list[str]]:
    """Add is_new_sku column (1 = fewer than min_weeks of history)."""
    df     = df.copy()
    counts = (
        df.groupby(["sku", "account"])["date"]
        .nunique()
        .rename("_n")
        .reset_index()
    )
    df = df.merge(counts, on=["sku", "account"], how="left")
    df["is_new_sku"] = (df["_n"] < min_weeks).astype(int)
    new_list = (
        counts[counts["_n"] < min_weeks]
        .apply(lambda r: f"{r['sku']}@{r['account']}", axis=1)
        .tolist()
    )
    return df.drop(columns=["_n"]), new_list


def clean_and_validate(
    df: pd.DataFrame,
    fill_gaps: bool = True,
    winsorize: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Validate and clean retail sales data.

    Steps applied:
    1. Check for required columns (raises ValueError if any are missing)
    2. Coerce numeric columns; clip to valid ranges
    3. Standardize promo_type values
    4. Winsorize per-SKU sales outliers (p1–p99)
    5. Fill gaps of 1-2 missing weeks via interpolation
    6. Flag sparse/new SKU-account pairs

    Returns (cleaned_df, quality_report_dict).
    """
    missing = validate_schema(df)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Coerce all numeric columns up front
    for col in ["base_price", "discount_pct", "holiday", "ad_spend",
                "competitor_price_index", "stockout_rate", "sales_units"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    rows_original = len(df)

    # Clip numeric columns to valid ranges
    n_bounds_clipped = 0
    for col, (lo, hi) in NUMERIC_BOUNDS.items():
        if col not in df.columns:
            continue
        before = df[col].copy()
        if lo is not None:
            df[col] = df[col].clip(lower=lo)
        if hi is not None:
            df[col] = df[col].clip(upper=hi)
        n_bounds_clipped += int((df[col] != before).sum())

    # Fix invalid promo types
    df, n_promo_fixed = _standardize_promo_types(df)

    # Winsorize extreme sales values
    n_winsorized = 0
    if winsorize:
        df, n_winsorized = _winsorize_sales(df)

    # Fill short gaps
    n_gaps_filled = 0
    if fill_gaps:
        df, n_gaps_filled = _fill_missing_weeks(df)

    # Flag sparse SKUs
    df, new_skus = _flag_new_skus(df)

    warnings: list[str] = []
    if n_promo_fixed:
        warnings.append(f"{n_promo_fixed} unknown promo_type values replaced with 'None'")
    if n_winsorized:
        warnings.append(f"{n_winsorized} sales_units outliers capped (per-SKU p1–p99)")
    if n_gaps_filled:
        warnings.append(f"{n_gaps_filled} missing week-rows filled by interpolation")
    if new_skus:
        warnings.append(f"Sparse SKU-account pairs (<8 wks history): {', '.join(new_skus)}")

    report: dict = {
        "rows_original":      rows_original,
        "rows_after_cleaning": len(df),
        "weeks_filled":       n_gaps_filled,
        "outliers_winsorized": n_winsorized,
        "bounds_clipped":     n_bounds_clipped,
        "promo_types_fixed":  n_promo_fixed,
        "new_sparse_skus":    new_skus,
        "warnings":           warnings,
    }

    return df, report
