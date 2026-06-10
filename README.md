# Retail Demand Forecasting & Trade Promotion Optimization

## What this project does

This project predicts future weekly retail demand by SKU/account and recommends a trade promotion plan under a fixed budget.

It includes:

- Synthetic retail data generator
- Feature engineering with seasonality, discounts, promo mechanics, lag features, and rolling demand
- Model comparison across Ridge, Random Forest, and Gradient Boosting
- Time-based validation, not random split
- Evaluation with MAE, RMSE, MAPE, and WMAPE
- Promotion scenario simulation
- Budget-constrained trade plan recommendation
- CSV outputs and charts
- Optional Streamlit dashboard

## Run

```bash
python run_pipeline.py --generate-sample --budget 25000
```

## Expected outputs

The `outputs/` folder will contain:

- `model_metrics.csv`
- `test_predictions.csv`
- `best_retail_forecast_model.joblib`
- `all_promotion_scenarios.csv`
- `optimized_trade_plan.csv`
- `weekly_sales_trend.png`
- `actual_vs_predicted.png`
- `optimized_plan_incremental_profit.png`

## How to replace with real data

Prepare a CSV with these columns:

```text
date, sku, category, account, base_price, discount_pct, promo_type, holiday,
ad_spend, competitor_price_index, stockout_rate, sales_units
```

Then run:

```bash
python run_pipeline.py --input your_file.csv --budget 50000
```

## Resume-friendly description

Built an end-to-end retail forecasting and trade promotion optimization pipeline using Python, machine learning, feature engineering, and budget-constrained scenario simulation. Compared multiple forecast models on a time-based holdout set and generated SKU/account-level promotion recommendations based on predicted incremental profit and ROI.
