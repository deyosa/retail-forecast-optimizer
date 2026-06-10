"""Synthetic retail data generator for portfolio/demo use."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SKUS = {
    "SKINCARE_A":  {"category": "Beauty",    "base_price": 185.0, "base_demand": 420, "trend": 0.0025},
    "SKINCARE_B":  {"category": "Beauty",    "base_price": 140.0, "base_demand": 360, "trend": 0.0015},
    "DETERGENT_A": {"category": "Home Care", "base_price": 275.0, "base_demand": 520, "trend": 0.0010},
    "DETERGENT_B": {"category": "Home Care", "base_price": 230.0, "base_demand": 460, "trend": 0.0008},
    "SNACK_A":     {"category": "Food",      "base_price":  95.0, "base_demand": 680, "trend": 0.0035},
    "SNACK_B":     {"category": "Food",      "base_price":  88.0, "base_demand": 620, "trend": 0.0040},
}

ACCOUNTS = {
    "Retailer_Alpha": {"traffic_multiplier": 1.25},
    "Retailer_Beta":  {"traffic_multiplier": 1.00},
    "Retailer_Gamma": {"traffic_multiplier": 0.85},
}

PROMO_TYPES = ["None", "Display", "Feature", "Bundle"]
PROMO_LIFT  = {"None": 0.00, "Display": 0.12, "Feature": 0.20, "Bundle": 0.28}

# Category-specific calendar event lifts: {month: lift_fraction}
CATEGORY_EVENTS: dict[str, dict[int, float]] = {
    "Beauty":    {1: 0.14, 2: 0.10, 12: 0.18},   # New Year resolutions, Valentine's, Christmas
    "Home Care": {3: 0.12, 4: 0.10,  9: 0.08},   # Spring cleaning, Back-to-school
    "Food":      {2: 0.15, 9: 0.10, 11: 0.12},   # Super Bowl, Football season, Thanksgiving
}


def generate_sample_data(
    output_path: str | Path = "data/retail_sales_sample.csv",
    start_date: str = "2024-01-07",
    weeks: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic weekly retail sales data and save as CSV.

    Improvements over the naive generator:
    - Multi-frequency seasonality (52-week + 26-week Fourier terms)
    - Category-specific calendar events (Valentine's, Super Bowl, etc.)
    - Long-term SKU-level growth trend
    - Occasional large stockout events (~5% of weeks)
    - Heavier-tailed noise model
    """
    rng   = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=weeks, freq="W-SUN")
    rows: list[dict] = []

    for t, date in enumerate(dates):
        week  = int(date.isocalendar().week)
        month = date.month

        # Multi-frequency seasonality: primary 52-week + secondary 26-week harmonic
        seasonal = (
            1.0
            + 0.12 * np.sin(2 * np.pi * week / 52)
            + 0.05 * np.cos(2 * np.pi * week / 52)
            + 0.04 * np.sin(4 * np.pi * week / 52)
        )

        # Major holiday flag (November–December + early January + spring)
        holiday      = int(month in [11, 12] or week in [1, 2, 13, 14])
        holiday_lift = 1.20 if holiday else 1.00

        for sku, sku_info in SKUS.items():
            # Long-term growth trend per SKU
            trend_mult = 1.0 + sku_info["trend"] * t

            # Category-specific event lift for this month
            cat_event = 1.0 + CATEGORY_EVENTS.get(sku_info["category"], {}).get(month, 0.0)

            for account, acct_info in ACCOUNTS.items():
                promo_type   = rng.choice(PROMO_TYPES, p=[0.58, 0.18, 0.14, 0.10])
                discount_pct = 0.0 if promo_type == "None" else float(
                    rng.choice([0.05, 0.10, 0.15, 0.20])
                )
                ad_spend = 0.0 if promo_type == "None" else float(
                    rng.choice([1_000, 2_500, 5_000, 8_000])
                )

                base_price             = sku_info["base_price"]
                competitor_price_index = float(np.clip(rng.normal(1.00, 0.06), 0.75, 1.30))

                # Baseline low stockout; occasional large stockout event
                stockout_rate = float(max(0.0, rng.normal(0.025, 0.025)))
                if rng.random() < 0.05:
                    stockout_rate = float(rng.uniform(0.15, 0.40))

                price_elasticity  = -1.25
                discount_lift     = 1.0 + discount_pct * abs(price_elasticity) * 1.8
                promo_lift_val    = 1.0 + PROMO_LIFT[promo_type]
                ad_lift           = 1.0 + min(ad_spend / 60_000, 0.18)
                competitor_effect = 1.0 + (competitor_price_index - 1) * 0.8
                stockout_penalty  = 1.0 - min(stockout_rate, 0.25)

                expected = (
                    sku_info["base_demand"]
                    * acct_info["traffic_multiplier"]
                    * seasonal
                    * holiday_lift
                    * cat_event
                    * trend_mult
                    * discount_lift
                    * promo_lift_val
                    * ad_lift
                    * competitor_effect
                    * stockout_penalty
                )

                # Heavier-tailed noise: primary Gaussian + occasional spike
                noise = rng.normal(0, expected * 0.08) + 0.3 * rng.normal(0, expected * 0.08)
                sales_units = max(0, expected + noise)

                rows.append({
                    "date":                   date,
                    "sku":                    sku,
                    "category":               sku_info["category"],
                    "account":                account,
                    "base_price":             round(base_price, 2),
                    "discount_pct":           round(discount_pct, 3),
                    "promo_type":             promo_type,
                    "holiday":                holiday,
                    "ad_spend":               round(ad_spend, 2),
                    "competitor_price_index": round(competitor_price_index, 3),
                    "stockout_rate":          round(stockout_rate, 4),
                    "sales_units":            int(round(sales_units)),
                })

    df = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generated = generate_sample_data()
    print(generated.head())
    print(f"Generated {len(generated):,} rows")
