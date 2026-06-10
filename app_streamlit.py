"""Streamlit dashboard for Project 1.

Run:
    streamlit run app_streamlit.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_generator import generate_sample_data
from src.modeling import train_and_select_model
from src.optimizer import optimize_trade_plan

st.set_page_config(page_title="Retail Demand Forecasting Optimizer", layout="wide")
st.title("Retail Demand Forecasting & Trade Promotion Optimizer")

st.write(
    "Upload retail data or generate sample data. The app trains forecast models, "
    "evaluates holdout accuracy, and recommends a promotion plan under budget."
)

budget = st.sidebar.number_input("Trade budget", min_value=0, value=25000, step=5000)
use_sample = st.sidebar.checkbox("Use generated sample data", value=True)
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if use_sample:
    df = generate_sample_data(output_path=Path("data/retail_sales_sample.csv"))
elif uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    st.info("Upload a CSV or use generated sample data.")
    st.stop()

df["date"] = pd.to_datetime(df["date"])

st.subheader("Raw data preview")
st.dataframe(df.head(25), use_container_width=True)

if st.button("Run forecasting and optimization"):
    with st.spinner("Training models..."):
        model, metrics_df, test_predictions, _ = train_and_select_model(df, output_dir="outputs")
        _, selected_plan = optimize_trade_plan(model, df, budget=budget, output_dir="outputs")

    st.subheader("Model comparison")
    st.dataframe(metrics_df, use_container_width=True)

    st.subheader("Holdout actual vs predicted")
    by_date = test_predictions.groupby("date", as_index=False)[["sales_units", "prediction"]].sum()
    st.line_chart(by_date, x="date", y=["sales_units", "prediction"])

    st.subheader("Selected trade promotion plan")
    st.dataframe(selected_plan, use_container_width=True)
