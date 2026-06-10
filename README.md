# Retail Demand Forecasting & Trade Promotion Optimizer

End-to-end pipeline that predicts weekly retail demand by SKU/account and recommends a budget-constrained trade promotion plan. Includes an interactive web dashboard and a shareable HTML report.

---

## Features

- **Drag-and-drop dashboard** — upload CSV or Excel, get results in the browser
- **Three ML models compared** — Ridge, Random Forest, Gradient Boosting; winner selected by WMAPE on a time-based holdout
- **Feature engineering** — seasonality, price elasticity, discount lift, lag features, rolling demand, ad spend effects
- **Promotion optimizer** — greedy ROI-ranked scenario selection under a fixed budget
- **Interactive Plotly charts** — sales trend, actual vs predicted, incremental profit, spend scatter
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

# Also generate an HTML report and open it in the browser
python run_pipeline.py --generate-sample --budget 25000 --html-report
```

---

## Dashboard walkthrough

| Tab | What you see |
|-----|-------------|
| **Data Overview** | Total records, date range, SKU/account count, weekly sales trend, sales by SKU & account, promo-type lift chart |
| **Forecast Results** | Best model KPIs (WMAPE, MAE, RMSE), model comparison table, actual vs predicted chart, error distribution, MAE by SKU |
| **Promotion Plan** | Budget utilisation, blended ROI, incremental profit bar chart, spend vs profit scatter, full recommended action table |
| **Export** | Download promotion plan / all scenarios / model metrics as CSV, generate & download the standalone HTML report |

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

---

## Outputs

| File | Description |
|------|-------------|
| `outputs/model_metrics.csv` | MAE, RMSE, MAPE, WMAPE for all three models |
| `outputs/test_predictions.csv` | Holdout actuals vs predictions with absolute error |
| `outputs/best_retail_forecast_model.joblib` | Serialised best-model pipeline |
| `outputs/all_promotion_scenarios.csv` | Every candidate scenario with predicted sales and financials |
| `outputs/optimized_trade_plan.csv` | Final selected promotions under budget |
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
│   ├── data_generator.py       # Synthetic data generation
│   ├── features.py             # Feature engineering & lag features
│   ├── modeling.py             # Model training, evaluation, selection
│   ├── optimizer.py            # Promotion scenario scoring & budget optimisation
│   ├── visualize.py            # Static matplotlib charts
│   └── report_generator.py    # Standalone HTML report builder
└── outputs/                    # All generated files
```

---

## CLI reference

```
python run_pipeline.py [OPTIONS]

Options:
  --input PATH          Path to CSV or Excel input file (default: data/retail_sales_sample.csv)
  --generate-sample     Generate and use synthetic sample data
  --budget FLOAT        Promotion budget in dollars (default: 25000)
  --output-dir PATH     Output directory (default: outputs)
  --test-weeks INT      Weeks held out for model evaluation (default: 16)
  --html-report         Generate a standalone HTML report and open it in the browser
```

---

## Resume-friendly description

Built an end-to-end retail forecasting and trade promotion optimization system in Python. Engineered time-series features (lags, rolling averages, seasonality, price elasticity) and compared Ridge, Random Forest, and Gradient Boosting models on a chronological holdout set. Implemented a greedy ROI-ranked budget optimizer across SKU/account promotion scenarios. Delivered results through an interactive Streamlit dashboard with drag-and-drop file upload, Plotly charts, and a shareable standalone HTML report.
