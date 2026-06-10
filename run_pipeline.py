"""Run the complete retail forecasting and promotion optimization pipeline.

Examples:
    python run_pipeline.py --generate-sample --budget 25000
    python run_pipeline.py --input data/retail_sales_sample.csv --budget 50000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_generator import generate_sample_data
from src.modeling import train_and_select_model
from src.optimizer import optimize_trade_plan
from src.visualize import plot_actual_vs_predicted, plot_optimizer_summary, plot_sales_trend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/retail_sales_sample.csv")
    parser.add_argument("--generate-sample", action="store_true")
    parser.add_argument("--budget", type=float, default=25000)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--test-weeks", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.generate_sample or not input_path.exists():
        print("Generating sample retail data...")
        df = generate_sample_data(input_path)
    else:
        df = pd.read_csv(input_path)

    df["date"] = pd.to_datetime(df["date"])
    print(f"Loaded {len(df):,} rows from {input_path}")

    plot_sales_trend(df, output_dir)

    print("Training forecast models...")
    model, metrics_df, test_predictions, _ = train_and_select_model(
        df,
        output_dir=output_dir,
        test_weeks=args.test_weeks,
    )
    print("\nModel comparison:")
    print(metrics_df.to_string(index=False))

    plot_actual_vs_predicted(test_predictions, output_dir)

    print("\nOptimizing trade promotion plan...")
    _, selected_plan = optimize_trade_plan(
        model,
        df,
        budget=args.budget,
        output_dir=output_dir,
    )

    print("\nSelected trade plan:")
    display_cols = [
        "sku",
        "account",
        "promo_type",
        "discount_pct",
        "ad_spend",
        "trade_spend",
        "predicted_sales_units",
        "incremental_units",
        "incremental_profit",
        "incremental_roi",
    ]
    available_cols = [col for col in display_cols if col in selected_plan.columns]
    print(selected_plan[available_cols].to_string(index=False))
    plot_optimizer_summary(selected_plan, output_dir)

    print(f"\nDone. Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
