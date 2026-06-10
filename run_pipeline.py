"""Run the complete retail forecasting and promotion optimization pipeline.

Examples:
    python run_pipeline.py --generate-sample --budget 25000
    python run_pipeline.py --input data/retail_sales_sample.csv --budget 50000
    python run_pipeline.py --input data/sales.xlsx --budget 50000 --html-report
    python run_pipeline.py --generate-sample --budget 25000 --html-report --no-clean
"""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import pandas as pd

from src.data_cleaner import clean_and_validate
from src.data_generator import generate_sample_data
from src.modeling import forecast_horizon, train_and_select_model
from src.monitor import generate_monitoring_summary
from src.optimizer import optimize_trade_plan
from src.report_generator import generate_html_report
from src.visualize import plot_actual_vs_predicted, plot_optimizer_summary, plot_sales_trend


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Retail demand forecasting & promotion optimizer")
    p.add_argument("--input",          default="data/retail_sales_sample.csv",
                   help="Path to CSV or Excel (.xlsx) input file")
    p.add_argument("--generate-sample", action="store_true",
                   help="Generate and use synthetic sample data")
    p.add_argument("--budget",         type=float, default=25_000)
    p.add_argument("--output-dir",     default="outputs")
    p.add_argument("--test-weeks",     type=int,   default=16)
    p.add_argument("--forecast-weeks", type=int,   default=8,
                   help="Number of weeks to forecast ahead")
    p.add_argument("--html-report",    action="store_true",
                   help="Generate a standalone HTML report and open it in the browser")
    p.add_argument("--no-clean",       action="store_true",
                   help="Skip automatic data cleaning (gap fill, winsorization)")
    return p.parse_args()


def _load_input(path: Path) -> pd.DataFrame:
    return pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)


def main() -> None:
    args       = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    if args.generate_sample or not input_path.exists():
        print("Generating sample retail data...")
        df = generate_sample_data(input_path)
    else:
        df = _load_input(input_path)

    df["date"] = pd.to_datetime(df["date"])
    print(f"Loaded {len(df):,} rows from {input_path}")

    # ── Data cleaning ─────────────────────────────────────────────────────────
    if not args.no_clean:
        df, qreport = clean_and_validate(df)
        if qreport["warnings"]:
            print("\nData quality notes:")
            for w in qreport["warnings"]:
                print(f"  - {w}")
        print(
            f"After cleaning: {qreport['rows_after_cleaning']:,} rows "
            f"({qreport['weeks_filled']} gaps filled, "
            f"{qreport['outliers_winsorized']} outliers capped)"
        )

    # ── Visualize raw trend ───────────────────────────────────────────────────
    plot_sales_trend(df, output_dir)

    # ── Train models ──────────────────────────────────────────────────────────
    print("\nTraining forecast models...")
    model, metrics_df, test_predictions, _ = train_and_select_model(
        df, output_dir=output_dir, test_weeks=args.test_weeks
    )
    print("\nModel comparison:")
    print(metrics_df.to_string(index=False))

    plot_actual_vs_predicted(test_predictions, output_dir)

    # ── Model monitoring ──────────────────────────────────────────────────────
    best_wmape = float(metrics_df.iloc[0]["WMAPE"])
    mon        = generate_monitoring_summary(test_predictions, baseline_wmape=best_wmape)
    drift      = mon["drift_info"]
    if drift["drift_detected"]:
        print(
            f"\nDrift warning: recent WMAPE {drift['recent_wmape']:.1%} is "
            f"{drift['relative_change']:+.0%} above baseline {drift['baseline_wmape']:.1%}"
        )
    else:
        print(f"\nModel health OK: recent WMAPE {drift['recent_wmape']:.1%} (baseline {best_wmape:.1%})")

    # ── Multi-week forecast ───────────────────────────────────────────────────
    print(f"\nGenerating {args.forecast_weeks}-week demand forecast...")
    horizon = forecast_horizon(model, df, n_weeks=args.forecast_weeks)
    horizon.to_csv(output_dir / "demand_forecast.csv", index=False)
    total_forecast = horizon.groupby("week_ahead")["predicted_units"].sum()
    print("Week-ahead forecast (total units):")
    print(total_forecast.to_string())

    # ── Optimize promotions ───────────────────────────────────────────────────
    print("\nOptimising trade promotion plan...")
    all_scenarios, selected_plan = optimize_trade_plan(
        model, df, budget=args.budget, output_dir=output_dir
    )

    print("\nSelected trade plan:")
    show_cols = [c for c in [
        "sku", "account", "promo_type", "discount_pct", "ad_spend",
        "trade_spend", "predicted_sales_units", "incremental_units",
        "incremental_profit", "incremental_roi",
    ] if c in selected_plan.columns]
    print(selected_plan[show_cols].to_string(index=False))

    plot_optimizer_summary(selected_plan, output_dir)

    # ── HTML report ───────────────────────────────────────────────────────────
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
    print("Launch dashboard: streamlit run app.py")


if __name__ == "__main__":
    main()
