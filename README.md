# Retail Demand Forecasting & Trade Promotion Optimizer

End-to-end pipeline that predicts weekly retail demand by SKU/account and recommends a budget-constrained trade promotion plan. Includes an interactive web dashboard and a shareable HTML report.

---

## Features

- **Drag-and-drop dashboard** — upload CSV or Excel, get results in the browser
- **Automatic data cleaning** — gap filling, outlier winsorization, promo type validation, data quality report
- **Three ML models compared** — Ridge, Random Forest, Gradient Boosting; winner selected by WMAPE on a time-based holdout
- **80% prediction intervals** — residual-based confidence bands on every forecast
- **Multi-week demand forecast** — recursive horizon forecast (configurable 4–16 weeks ahead)
- **Feature engineering** — Fourier seasonality terms, long-run trend, price elasticity, discount lift, lag features, rolling demand, ad spend effects
- **Cold-start handling** — new/sparse SKUs forecasted using category-level medians as lag fallback
- **Globally optimal promotion plan** — binary ILP via `scipy.optimize.milp`; greedy fallback if unavailable
- **Cannibalization adjustment** — 12% incremental profit penalty for competing same-category promos at the same account
- **Per-category COGS** — realistic cost-of-goods rates by category instead of a flat 55%
- **Model drift monitoring** — rolling WMAPE tracking with configurable drift alert threshold
- **Interactive Plotly charts** — sales trend, actual vs predicted with confidence band, multi-week horizon, rolling accuracy, promotion ROI
- **Standalone HTML report** — one shareable file, no server required
- **CSV + Excel input** — `.csv`, `.xlsx`, `.xls` all supported

---

## Quickstart

### Install dependencies

```bash
pip install -r requirements.txt
```

### Interactive dashboard (recommended)

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), upload your file or click **Use sample data**, set your budget, and hit **Run Analysis**.

### Command-line pipeline

```bash
# Generate sample data and run
python run_pipeline.py --generate-sample --budget 25000

# Use your own file (CSV or Excel)
python run_pipeline.py --input data/your_file.xlsx --budget 50000

# Generate HTML report and open it in the browser
python run_pipeline.py --generate-sample --budget 25000 --html-report

# Skip automatic data cleaning
python run_pipeline.py --input data/your_file.csv --no-clean
```

---

## Dashboard walkthrough

| Tab | What you see |
|-----|-------------|
| **Data Overview** | KPI cards, data quality warnings (gaps filled, outliers capped), weekly sales trend, sales by SKU & account, promo-type lift chart |
| **Forecast & Monitor** | Best model KPIs, model comparison table, actual vs predicted chart with 80% confidence band, error distribution, MAE by SKU, multi-week horizon forecast, rolling WMAPE chart with drift alert |
| **Promotion Plan** | Budget utilisation, blended ROI, incremental profit bar chart, spend vs profit scatter, cannibalization disclosure, full recommended action table |
| **Export** | Download promotion plan / all scenarios / model metrics / demand forecast as CSV; generate & download the standalone HTML report |

---

## Input file format

Your CSV or Excel file must contain these columns:

| Column | Type | Description |
|--------|------|-------------|
| `date` | date | Week start date (`YYYY-MM-DD`) |
| `sku` | string | Product SKU identifier |
| `category` | string | Product category |
| `account` | string | Retailer / account name |
| `base_price` | float | Regular shelf price ($) |
| `discount_pct` | float | Discount as a decimal (e.g. `0.10` = 10%) |
| `promo_type` | string | `None`, `Display`, `Feature`, or `Bundle` |
| `holiday` | 0 / 1 | `1` if the week contains a holiday |
| `ad_spend` | float | Weekly advertising spend ($) |
| `competitor_price_index` | float | Competitor price index (typically 0.8–1.2) |
| `stockout_rate` | float | Fraction of time out of stock (0.0–1.0) |
| `sales_units` | int | Units sold — the forecast target |

The auto-clean step will fix short date gaps, cap extreme outliers, and standardize `promo_type` values before training.

---

## Outputs

| File | Description |
|------|-------------|
| `outputs/model_metrics.csv` | MAE, RMSE, MAPE, WMAPE for all three models |
| `outputs/test_predictions.csv` | Holdout actuals, predictions, 80% intervals, absolute error |
| `outputs/best_retail_forecast_model.joblib` | Serialised best-model pipeline |
| `outputs/demand_forecast.csv` | Multi-week ahead baseline forecast by SKU/account |
| `outputs/all_promotion_scenarios.csv` | Every candidate scenario with predicted sales and financials |
| `outputs/optimized_trade_plan.csv` | Final selected promotions under budget (post-cannibalization) |
| `outputs/weekly_sales_trend.png` | Static sales trend chart |
| `outputs/actual_vs_predicted.png` | Static holdout accuracy chart |
| `outputs/optimized_plan_incremental_profit.png` | Static promotion ROI chart |
| `outputs/retail_forecast_report.html` | Standalone interactive HTML report (with `--html-report`) |

---

## Project structure

```
retail-forecast-optimizer/
├── app.py                      # Streamlit dashboard (main entry point)
├── run_pipeline.py             # CLI pipeline runner
├── requirements.txt
├── data/
│   └── retail_sales_sample.csv
├── src/
│   ├── data_cleaner.py         # Validation, gap fill, winsorization, quality report
│   ├── data_generator.py       # Synthetic data with seasonality, events, trends
│   ├── features.py             # Fourier terms, lag features, cold-start fallback
│   ├── modeling.py             # Model training, prediction intervals, horizon forecast
│   ├── optimizer.py            # ILP optimizer, cannibalization, per-category COGS
│   ├── monitor.py              # Rolling WMAPE, drift detection
│   ├── visualize.py            # Static matplotlib charts
│   └── report_generator.py    # Standalone HTML report builder
└── outputs/                    # All generated files
```

---

## CLI reference

```
python run_pipeline.py [OPTIONS]

Options:
  --input PATH            Path to CSV or Excel input file (default: data/retail_sales_sample.csv)
  --generate-sample       Generate and use synthetic sample data
  --budget FLOAT          Promotion budget in dollars (default: 25000)
  --output-dir PATH       Output directory (default: outputs)
  --test-weeks INT        Weeks held out for model evaluation (default: 16)
  --forecast-weeks INT    Number of weeks to forecast ahead (default: 8)
  --html-report           Generate a standalone HTML report and open it in the browser
  --no-clean              Skip automatic data cleaning (gap fill, winsorization)
```

---

## Summary

Built an end-to-end retail forecasting and trade promotion optimization system in Python. Engineered time-series features including Fourier seasonality terms, long-run trend proxies, price elasticity, lag/rolling demand features, and a cold-start fallback for new SKUs. Compared Ridge, Random Forest, and Gradient Boosting on a chronological holdout set and added residual-based 80% prediction intervals. Implemented a globally optimal binary ILP budget allocator with cannibalization adjustment and per-category COGS, plus rolling WMAPE drift monitoring. Delivered results through an interactive Streamlit dashboard with drag-and-drop file upload, confidence band charts, multi-week horizon forecasts, and a shareable standalone HTML report.
