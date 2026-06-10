"""Run the complete retail forecasting and promotion optimization pipeline.

Examples:
    python run_pipeline.py --generate-sample --budget 25000
    python run_pipeline.py --input data/retail_sales_sample.csv --budget 50000
    python run_pipeline.py --input data/sales.xlsx --budget 50000 --html-report
"""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import pandas as pd

from src.data_generator import generate_sample_data
from src.modeling import train_and_select_model
from src.optimizer import optimize_trade_plan
from src.report_generator import generate_html_report
from src.visualize import plot_actual_vs_predicted, plot_optimizer_summary, plot_sales_trend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retail demand forecasting & promotion optimizer"
    )
    parser.add_argument("--input", type=str, default="data/retail_sales_sample.csv",
                        help="Path to CSV or Excel (.xlsx) input file")
    parser.add_argument("--generate-sample", action="store_true",
                        help="Generate and use synthetic sample data")
    parser.add_argument("--budget", type=float, default=25000,
                        help="Promotion budget in dollars")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--test-weeks", type=int, default=16,
                        help="Weeks to hold out for model evaluation")
    parser.add_argument("--html-report", action="store_true",
                        help="Generate and open a standalone HTML report")
    return parser.parse_args()


def _load_input(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.generate_sample or not input_path.exists():
        print("Generating sample retail data...")
        df = generate_sample_data(input_path)
    else:
        df = _load_input(input_path)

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

    print("\nOptimising trade promotion plan...")
    all_scenarios, selected_plan = optimize_trade_plan(
        model,
        df,
        budget=args.budget,
        output_dir=output_dir,
    )

    print("\nSelected trade plan:")
    display_cols = [
        "sku", "account", "promo_type", "discount_pct", "ad_spend",
        "trade_spend", "predicted_sales_units", "incremental_units",
        "incremental_profit", "incremental_roi",
    ]
    available_cols = [c for c in display_cols if c in selected_plan.columns]
    print(selected_plan[available_cols].to_string(index=False))
    plot_optimizer_summary(selected_plan, output_dir)

    if args.html_report:
        report_path = output_dir / "retail_forecast_report.html"
        print(f"\nGenerating HTML report: {report_path.resolve()}")
        html = generate_html_report(
            raw_df=df,
            metrics_df=metrics_df,
            test_preds=test_predictions,
            selected_plan=selected_plan,
            all_scenarios=all_scenarios,
            budget=args.budget,
        )
        report_path.write_text(html, encoding="utf-8")
        webbrowser.open(report_path.resolve().as_uri())

    print(f"\nDone. Outputs saved to: {output_dir.resolve()}")
    print("Run the interactive dashboard: streamlit run app.py")


if __name__ == "__main__":
    main()
