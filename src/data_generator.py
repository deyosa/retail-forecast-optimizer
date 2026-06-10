"""Synthetic retail data generator for portfolio/demo use.

The generated data imitates weekly SKU/account demand with seasonality,
promotions, prices, ad spend, competitor pressure, and stockouts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SKUS = {
    "SKINCARE_A": {"category": "Beauty", "base_price": 185.0, "base_demand": 420},
    "SKINCARE_B": {"category": "Beauty", "base_price": 140.0, "base_demand": 360},
    "DETERGENT_A": {"category": "Home Care", "base_price": 275.0, "base_demand": 520},
    "DETERGENT_B": {"category": "Home Care", "base_price": 230.0, "base_demand": 460},
    "SNACK_A": {"category": "Food", "base_price": 95.0, "base_demand": 680},
    "SNACK_B": {"category": "Food", "base_price": 88.0, "base_demand": 620},
}

ACCOUNTS = {
    "Retailer_Alpha": {"traffic_multiplier": 1.25},
    "Retailer_Beta": {"traffic_multiplier": 1.00},
    "Retailer_Gamma": {"traffic_multiplier": 0.85},
}

PROMO_TYPES = ["None", "Display", "Feature", "Bundle"]
PROMO_LIFT = {"None": 0.00, "Display": 0.12, "Feature": 0.20, "Bundle": 0.28}


def generate_sample_data(
    output_path: str | Path = "data/retail_sales_sample.csv",
    start_date: str = "2024-01-07",
    weeks: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic weekly retail sales data and save it as CSV."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=weeks, freq="W-SUN")
    rows: list[dict] = []

    for date in dates:
        week = int(date.isocalendar().week)
        month = date.month
        holiday = int(month in [11, 12] or week in [1, 2, 13, 14])
        seasonality = 1 + 0.15 * np.sin(2 * np.pi * week / 52)
        holiday_lift = 1.20 if holiday else 1.00

        for sku, sku_info in SKUS.items():
            for account, acct_info in ACCOUNTS.items():
                promo_type = rng.choice(PROMO_TYPES, p=[0.58, 0.18, 0.14, 0.10])
                discount_pct = 0.0 if promo_type == "None" else float(rng.choice([0.05, 0.10, 0.15, 0.20]))
                ad_spend = 0.0 if promo_type == "None" else float(rng.choice([1000, 2500, 5000, 8000]))

                base_price = sku_info["base_price"]
                competitor_price_index = float(rng.normal(1.00, 0.06))
                stockout_rate = float(max(0, rng.normal(0.025, 0.025)))

                price_elasticity = -1.25
                discount_lift = 1 + (discount_pct * abs(price_elasticity) * 1.8)
                promo_lift = 1 + PROMO_LIFT[promo_type]
                ad_lift = 1 + min(ad_spend / 60000, 0.18)
                competitor_effect = 1 + (competitor_price_index - 1) * 0.8
                stockout_penalty = 1 - min(stockout_rate, 0.25)

                expected_sales = (
                    sku_info["base_demand"]
                    * acct_info["traffic_multiplier"]
                    * seasonality
                    * holiday_lift
                    * discount_lift
                    * promo_lift
                    * ad_lift
                    * competitor_effect
                    * stockout_penalty
                )

                sales_units = max(0, rng.normal(expected_sales, expected_sales * 0.08))

                rows.append(
                    {
                        "date": date,
                        "sku": sku,
                        "category": sku_info["category"],
                        "account": account,
                        "base_price": round(base_price, 2),
                        "discount_pct": round(discount_pct, 3),
                        "promo_type": promo_type,
                        "holiday": holiday,
                        "ad_spend": round(ad_spend, 2),
                        "competitor_price_index": round(competitor_price_index, 3),
                        "stockout_rate": round(stockout_rate, 4),
                        "sales_units": int(round(sales_units)),
                    }
                )

    df = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generated = generate_sample_data()
    print(generated.head())
    print(f"Generated {len(generated):,} rows")
