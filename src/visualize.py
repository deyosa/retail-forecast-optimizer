"""Visualization utilities for the retail forecasting project."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def plot_sales_trend(raw_df: pd.DataFrame, output_dir: str | Path = "outputs") -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    weekly = df.groupby("date", as_index=False)["sales_units"].sum()

    plt.figure(figsize=(11, 5))
    plt.plot(weekly["date"], weekly["sales_units"])
    plt.title("Total Weekly Sales Units")
    plt.xlabel("Date")
    plt.ylabel("Units")
    plt.xticks(rotation=35)
    plt.tight_layout()
    path = output_dir / "weekly_sales_trend.png"
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_actual_vs_predicted(test_predictions: pd.DataFrame, output_dir: str | Path = "outputs") -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    by_date = test_predictions.groupby("date", as_index=False)[["sales_units", "prediction"]].sum()

    plt.figure(figsize=(11, 5))
    plt.plot(by_date["date"], by_date["sales_units"], label="Actual")
    plt.plot(by_date["date"], by_date["prediction"], label="Predicted")
    plt.title("Actual vs Predicted Sales - Holdout Period")
    plt.xlabel("Date")
    plt.ylabel("Units")
    plt.legend()
    plt.xticks(rotation=35)
    plt.tight_layout()
    path = output_dir / "actual_vs_predicted.png"
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_optimizer_summary(selected_plan: pd.DataFrame, output_dir: str | Path = "outputs") -> Path | None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if selected_plan.empty or "incremental_profit" not in selected_plan.columns:
        return None

    labels = selected_plan["sku"] + " | " + selected_plan["account"]
    values = selected_plan["incremental_profit"]

    plt.figure(figsize=(11, 6))
    plt.barh(labels, values)
    plt.title("Selected Trade Plan - Incremental Profit by SKU/Account")
    plt.xlabel("Incremental Profit")
    plt.tight_layout()
    path = output_dir / "optimized_plan_incremental_profit.png"
    plt.savefig(path, dpi=160)
    plt.close()
    return path
