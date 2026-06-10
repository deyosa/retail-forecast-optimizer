"""Retail Forecast Optimizer — interactive Streamlit dashboard.

Usage:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from src.data_cleaner import clean_and_validate
from src.data_generator import generate_sample_data
from src.modeling import forecast_horizon, train_and_select_model
from src.monitor import generate_monitoring_summary
from src.optimizer import optimize_trade_plan

REQUIRED_COLUMNS = [
    "date", "sku", "category", "account", "base_price",
    "discount_pct", "promo_type", "holiday", "ad_spend",
    "competitor_price_index", "stockout_rate", "sales_units",
]


def _load_file(f) -> pd.DataFrame:
    name = f.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(f)
    return pd.read_csv(f)


def _missing_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Retail Forecast Optimizer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  [data-testid="stMetricValue"] { font-size: 1.65rem !important; font-weight: 700; }
  div[data-testid="stFileUploader"] > section {
      border: 2px dashed #1f77b4 !important;
      border-radius: 12px !important;
      background: #f5f9ff !important;
  }
  .block-container { padding-top: 1.5rem !important; }
  .stTabs [data-baseweb="tab"] { font-size: 0.95rem; font-weight: 600; }
  footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Settings")
    st.markdown("---")
    budget = st.number_input(
        "Promotion Budget ($)",
        min_value=1_000, max_value=500_000, value=25_000, step=1_000, format="%d",
    )
    test_weeks = st.slider("Holdout Test Weeks", 8, 24, 16)
    forecast_weeks = st.slider("Forecast Horizon (weeks)", 4, 16, 8)
    st.markdown("---")
    clean_data = st.checkbox("Auto-clean uploaded data", value=True,
                              help="Fill short gaps, winsorize outliers, standardize promo types")
    st.markdown("---")
    st.markdown("**Data Source**")
    data_source = st.radio("", ["Upload a file", "Use sample data"],
                            label_visibility="collapsed")

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📈 Retail Forecast Optimizer")
st.markdown(
    "Upload retail sales history (CSV or Excel), set your budget, "
    "and get AI-driven demand forecasts with a budget-optimized promotion plan."
)

# ── Data loading ──────────────────────────────────────────────────────────────
raw_df: pd.DataFrame | None    = None
quality_report: dict | None    = None

if data_source == "Use sample data":
    with st.spinner("Generating sample data..."):
        raw_df = generate_sample_data()
    if clean_data:
        raw_df, quality_report = clean_and_validate(raw_df)
    st.success(
        f"Sample data ready — **{len(raw_df):,}** rows · "
        f"**{raw_df['date'].nunique()}** weeks · "
        f"**{raw_df['sku'].nunique()}** SKUs · "
        f"**{raw_df['account'].nunique()}** accounts"
    )
else:
    up_col, fmt_col = st.columns([3, 2])
    with up_col:
        uploaded = st.file_uploader(
            "Drag & drop your CSV or Excel file here, or click to browse",
            type=["csv", "xlsx", "xls"],
            label_visibility="visible",
        )
    with fmt_col:
        with st.expander("Required columns"):
            st.markdown("""
| Column | Type | Example |
|---|---|---|
| `date` | date | 2024-01-07 |
| `sku` | string | SKINCARE_A |
| `category` | string | Skincare |
| `account` | string | Retailer_Alpha |
| `base_price` | float | 12.99 |
| `discount_pct` | float | 0.10 |
| `promo_type` | string | Display |
| `holiday` | 0/1 | 1 |
| `ad_spend` | float | 2500.00 |
| `competitor_price_index` | float | 1.02 |
| `stockout_rate` | float | 0.02 |
| `sales_units` | int | 347 |
""")

    if uploaded is not None:
        try:
            raw_df = _load_file(uploaded)
            raw_df["date"] = pd.to_datetime(raw_df["date"])
            missing = _missing_cols(raw_df)
            if missing:
                st.error(f"**Missing columns:** {', '.join(missing)}")
                raw_df = None
            else:
                if clean_data:
                    raw_df, quality_report = clean_and_validate(raw_df)
                st.success(
                    f"**{uploaded.name}** loaded — **{len(raw_df):,}** rows · "
                    f"**{raw_df['date'].nunique()}** weeks · "
                    f"**{raw_df['sku'].nunique()}** SKUs · "
                    f"**{raw_df['account'].nunique()}** accounts"
                )
        except Exception as exc:
            st.error(f"Could not read file: {exc}")

if raw_df is None:
    st.info("Upload a file or switch to **Use sample data** to get started.")
    st.stop()

raw_df["date"] = pd.to_datetime(raw_df["date"])

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_data, tab_forecast, tab_promo, tab_export = st.tabs(
    ["📊 Data Overview", "🔮 Forecast & Monitor", "🎯 Promotion Plan", "📥 Export"]
)

# ── Tab 1: Data Overview ──────────────────────────────────────────────────────
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(raw_df):,}")
    c2.metric(
        "Date Range",
        f"{raw_df['date'].min().strftime('%b %Y')} – {raw_df['date'].max().strftime('%b %Y')}",
    )
    c3.metric("Unique SKUs", raw_df["sku"].nunique())
    c4.metric("Accounts",    raw_df["account"].nunique())

    # Data quality report
    if quality_report:
        warnings = quality_report.get("warnings", [])
        if warnings:
            with st.expander(f"Data Quality: {len(warnings)} note(s)", expanded=False):
                for w in warnings:
                    st.warning(w)
                col_a, col_b, col_c, col_d = st.columns(4)
                col_a.metric("Rows Added (gap fill)", quality_report["weeks_filled"])
                col_b.metric("Outliers Capped",       quality_report["outliers_winsorized"])
                col_c.metric("Bounds Clipped",         quality_report["bounds_clipped"])
                col_d.metric("Promo Types Fixed",      quality_report["promo_types_fixed"])
        else:
            st.success("Data quality: no issues detected.")

    st.markdown("---")

    weekly = raw_df.groupby("date", as_index=False)["sales_units"].sum()
    fig_trend = px.line(
        weekly, x="date", y="sales_units",
        title="Weekly Total Sales",
        labels={"sales_units": "Units Sold", "date": ""},
        template="plotly_white",
    )
    fig_trend.update_traces(line_color="#1f77b4", line_width=2.5)
    fig_trend.update_layout(height=320, margin=dict(t=40, b=10))
    st.plotly_chart(fig_trend, use_container_width=True)

    left, right = st.columns(2)
    with left:
        sku_acc = raw_df.groupby(["sku", "account"], as_index=False)["sales_units"].sum()
        fig_sku = px.bar(
            sku_acc, x="sku", y="sales_units", color="account", barmode="group",
            title="Total Sales by SKU & Account",
            labels={"sales_units": "Units", "sku": ""},
            template="plotly_white",
        )
        fig_sku.update_layout(height=320, margin=dict(t=40, b=10), legend_title="Account")
        st.plotly_chart(fig_sku, use_container_width=True)

    with right:
        promo_avg = raw_df.groupby("promo_type", as_index=False)["sales_units"].mean()
        fig_pt = px.bar(
            promo_avg.sort_values("sales_units"),
            x="sales_units", y="promo_type", orientation="h",
            title="Avg Units Sold by Promo Type",
            labels={"sales_units": "Avg Units", "promo_type": ""},
            template="plotly_white",
            color="sales_units", color_continuous_scale="Blues",
        )
        fig_pt.update_layout(height=320, margin=dict(t=40, b=10), showlegend=False)
        st.plotly_chart(fig_pt, use_container_width=True)

    with st.expander("Raw data preview (first 100 rows)"):
        st.dataframe(raw_df.head(100), use_container_width=True)

# ── Run button ────────────────────────────────────────────────────────────────
st.markdown("---")
btn_col, info_col = st.columns([1, 5])
with btn_col:
    run_clicked = st.button("Run Analysis", type="primary", use_container_width=True)
with info_col:
    st.caption(
        f"Trains Ridge, Random Forest & Gradient Boosting on {len(raw_df):,} rows, "
        f"evaluates on the last {test_weeks} weeks, then optimises a ${budget:,.0f} "
        f"promotion budget and generates a {forecast_weeks}-week forecast."
    )

if run_clicked:
    import tempfile
    out_dir  = tempfile.mkdtemp()
    progress = st.progress(0, text="Preparing features...")
    try:
        progress.progress(10, text="Training Ridge, Random Forest & Gradient Boosting...")
        model, metrics_df, test_preds, model_frame = train_and_select_model(
            raw_df.copy(), output_dir=out_dir, test_weeks=test_weeks
        )

        progress.progress(65, text="Optimising promotion plan...")
        all_scenarios, selected_plan = optimize_trade_plan(
            model, raw_df.copy(), budget=budget, output_dir=out_dir
        )

        progress.progress(80, text=f"Generating {forecast_weeks}-week demand forecast...")
        horizon_df = forecast_horizon(model, raw_df.copy(), n_weeks=forecast_weeks)

        progress.progress(92, text="Computing model monitoring metrics...")
        best_wmape = float(metrics_df.iloc[0]["WMAPE"])
        monitor    = generate_monitoring_summary(test_preds, baseline_wmape=best_wmape)

        progress.progress(100, text="Done!")
        progress.empty()

        st.session_state.update(
            results=True,
            metrics_df=metrics_df,
            test_preds=test_preds,
            selected_plan=selected_plan,
            all_scenarios=all_scenarios,
            horizon_df=horizon_df,
            monitor=monitor,
            raw_df=raw_df,
            budget=budget,
        )
        st.success("Analysis complete — see results in the tabs above.")

    except Exception as exc:
        progress.empty()
        st.error(f"Analysis failed: {exc}")
        st.exception(exc)

# ── Tab 2: Forecast & Monitor ─────────────────────────────────────────────────
with tab_forecast:
    if not st.session_state.get("results"):
        st.info("Run the analysis to see forecast results.")
        st.stop()

    metrics_df = st.session_state["metrics_df"]
    test_preds = st.session_state["test_preds"]
    horizon_df = st.session_state["horizon_df"]
    monitor    = st.session_state["monitor"]
    best       = metrics_df.iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Model", str(best["model"]).replace("_", " ").title())
    c2.metric("WMAPE",      f"{best['WMAPE']:.1%}")
    c3.metric("MAE",        f"{best['MAE']:.0f} units")
    c4.metric("RMSE",       f"{best['RMSE']:.0f} units")

    st.markdown("#### Model Comparison")
    display = metrics_df.copy()
    for col in ["WMAPE", "MAPE"]:
        if col in display.columns:
            display[col] = display[col].map("{:.1%}".format)
    for col in ["MAE", "RMSE"]:
        if col in display.columns:
            display[col] = display[col].map("{:.1f}".format)
    st.dataframe(display.set_index("model"), use_container_width=True)

    # ── Actual vs Predicted with 80% confidence band ──────────────────────────
    st.markdown("#### Holdout Period: Actual vs. Predicted (80% interval)")
    weekly_test = (
        test_preds.groupby("date")[["sales_units", "prediction", "lower_80", "upper_80"]]
        .sum()
        .reset_index()
    )

    fig_avp = go.Figure()
    fig_avp.add_trace(go.Scatter(
        x=weekly_test["date"], y=weekly_test["upper_80"],
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig_avp.add_trace(go.Scatter(
        x=weekly_test["date"], y=weekly_test["lower_80"],
        fill="tonexty", fillcolor="rgba(255,127,14,0.15)",
        line=dict(width=0), name="80% interval", hoverinfo="skip",
    ))
    fig_avp.add_trace(go.Scatter(
        x=weekly_test["date"], y=weekly_test["sales_units"],
        name="Actual", line=dict(color="#1f77b4", width=2.5),
    ))
    fig_avp.add_trace(go.Scatter(
        x=weekly_test["date"], y=weekly_test["prediction"],
        name="Predicted", line=dict(color="#ff7f0e", width=2.5, dash="dash"),
    ))
    fig_avp.update_layout(
        template="plotly_white", height=380,
        xaxis_title="Week", yaxis_title="Units Sold",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=20),
    )
    st.plotly_chart(fig_avp, use_container_width=True)

    left, right = st.columns(2)
    with left:
        fig_err = px.histogram(
            test_preds, x="absolute_error", nbins=30,
            title="Forecast Error Distribution",
            labels={"absolute_error": "Absolute Error (units)"},
            template="plotly_white", color_discrete_sequence=["#1f77b4"],
        )
        fig_err.update_layout(height=300, margin=dict(t=40))
        st.plotly_chart(fig_err, use_container_width=True)

    with right:
        sku_err = (
            test_preds.groupby("sku")["absolute_error"]
            .mean().reset_index()
            .rename(columns={"absolute_error": "Mean AE"})
        )
        fig_sku_err = px.bar(
            sku_err.sort_values("Mean AE"),
            x="Mean AE", y="sku", orientation="h",
            title="Mean Absolute Error by SKU",
            template="plotly_white", color="Mean AE", color_continuous_scale="Reds",
        )
        fig_sku_err.update_layout(height=300, margin=dict(t=40), showlegend=False)
        st.plotly_chart(fig_sku_err, use_container_width=True)

    # ── Multi-week forecast horizon ───────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Demand Forecast Horizon (no-promo baseline)")
    horizon_weekly = horizon_df.groupby(["date", "week_ahead"], as_index=False)["predicted_units"].sum()
    fig_horizon = px.line(
        horizon_weekly, x="date", y="predicted_units",
        title="Forecasted Weekly Demand",
        labels={"predicted_units": "Predicted Units", "date": ""},
        template="plotly_white",
        markers=True,
    )
    fig_horizon.update_traces(line_color="#2ca02c", line_width=2.5)
    fig_horizon.update_layout(height=300, margin=dict(t=40, b=10))
    st.plotly_chart(fig_horizon, use_container_width=True)

    with st.expander("Forecast detail by SKU/account"):
        st.dataframe(horizon_df, use_container_width=True)

    # ── Model monitoring ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Model Monitoring")

    drift_info = monitor["drift_info"]
    rolling_df = monitor["rolling_df"]

    if drift_info["drift_detected"]:
        st.error(
            f"Drift detected: recent WMAPE {drift_info['recent_wmape']:.1%} is "
            f"{drift_info['relative_change']:+.0%} above baseline "
            f"{drift_info['baseline_wmape']:.1%}. Consider retraining the model."
        )
    else:
        st.success(
            f"No drift detected. Recent WMAPE {drift_info['recent_wmape']:.1%} vs "
            f"baseline {drift_info['baseline_wmape']:.1%}."
        )

    if not rolling_df.empty:
        fig_roll = go.Figure()
        fig_roll.add_hline(
            y=drift_info["baseline_wmape"],
            line_dash="dash", line_color="gray",
            annotation_text="Baseline", annotation_position="right",
        )
        fig_roll.add_trace(go.Scatter(
            x=rolling_df["date_end"], y=rolling_df["wmape"],
            name="Rolling WMAPE", line=dict(color="#d62728", width=2.5), mode="lines+markers",
        ))
        fig_roll.update_layout(
            title=f"Rolling {monitor['rolling_df']['n_rows'].iloc[0]}-row WMAPE",
            template="plotly_white", height=280,
            xaxis_title="", yaxis_title="WMAPE",
            yaxis_tickformat=".1%", margin=dict(t=40),
        )
        st.plotly_chart(fig_roll, use_container_width=True)

# ── Tab 3: Promotion Plan ─────────────────────────────────────────────────────
with tab_promo:
    if not st.session_state.get("results"):
        st.info("Run the analysis to see promotion recommendations.")
        st.stop()

    selected_plan = st.session_state["selected_plan"]
    all_scenarios = st.session_state["all_scenarios"]
    budget_s      = st.session_state["budget"]

    if selected_plan is None or selected_plan.empty:
        st.warning("No profitable promotion scenarios found. Try a larger budget or different data.")
        st.stop()

    total_spend = float(selected_plan["trade_spend"].sum()) if "trade_spend" in selected_plan.columns else 0.0
    total_inc   = float(selected_plan["incremental_profit"].sum()) if "incremental_profit" in selected_plan.columns else 0.0
    roi         = (total_inc / total_spend * 100) if total_spend > 0 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Budget",               f"${budget_s:,.0f}")
    c2.metric("Allocated Spend",      f"${total_spend:,.0f}",
              delta=f"{total_spend/budget_s:.0%} utilised")
    c3.metric("Incremental Profit",   f"${total_inc:,.0f}")
    c4.metric("Blended ROI",          f"{roi:.0f}%")

    st.markdown("---")

    left, right = st.columns(2)
    with left:
        plot_df = selected_plan.copy()
        plot_df["label"] = plot_df["sku"] + " / " + plot_df["account"]
        fig_bar = px.bar(
            plot_df.sort_values("incremental_profit"),
            x="incremental_profit", y="label", orientation="h", color="promo_type",
            title="Incremental Profit by SKU / Account",
            labels={"incremental_profit": "Incremental Profit ($)", "label": ""},
            template="plotly_white",
        )
        fig_bar.update_layout(height=400, margin=dict(t=40), legend_title="Promo Type")
        st.plotly_chart(fig_bar, use_container_width=True)

    with right:
        if "trade_spend" in selected_plan.columns and "incremental_profit" in selected_plan.columns:
            fig_scatter = px.scatter(
                selected_plan,
                x="trade_spend", y="incremental_profit",
                size="predicted_sales_units" if "predicted_sales_units" in selected_plan.columns else None,
                color="promo_type",
                hover_data=["sku", "account"] + (["incremental_roi"] if "incremental_roi" in selected_plan.columns else []),
                title="Trade Spend vs. Incremental Profit",
                labels={"trade_spend": "Trade Spend ($)", "incremental_profit": "Incremental Profit ($)"},
                template="plotly_white",
            )
            fig_scatter.update_layout(height=400, margin=dict(t=40), legend_title="Promo Type")
            st.plotly_chart(fig_scatter, use_container_width=True)

    # Cannibalization note
    multi_promo_cats = (
        selected_plan.groupby(["category", "account"])["sku"].nunique()
    )
    cannib_pairs = int((multi_promo_cats > 1).sum())
    if cannib_pairs > 0:
        st.info(
            f"**Cannibalization applied:** {cannib_pairs} category/account group(s) have "
            "multiple promos active. Incremental profit for secondary promos has been "
            "discounted by 12% to account for same-category demand steal."
        )

    st.markdown("#### Recommended Promotion Actions")
    display_cols = [
        "sku", "account", "promo_type", "discount_pct", "ad_spend",
        "trade_spend", "predicted_sales_units", "incremental_units",
        "incremental_profit", "incremental_roi",
    ]
    show_cols = [c for c in display_cols if c in selected_plan.columns]
    fmt: dict = {}
    if "discount_pct"     in show_cols: fmt["discount_pct"]     = "{:.0%}"
    if "ad_spend"         in show_cols: fmt["ad_spend"]         = "${:,.0f}"
    if "trade_spend"      in show_cols: fmt["trade_spend"]      = "${:,.0f}"
    if "incremental_profit" in show_cols: fmt["incremental_profit"] = "${:,.0f}"
    if "incremental_roi"  in show_cols: fmt["incremental_roi"]  = "{:.2f}x"

    st.dataframe(
        selected_plan[show_cols].style.format(fmt),
        use_container_width=True,
    )

    with st.expander("All scored scenarios"):
        if all_scenarios is not None and not all_scenarios.empty:
            st.dataframe(all_scenarios, use_container_width=True)

# ── Tab 4: Export ─────────────────────────────────────────────────────────────
with tab_export:
    if not st.session_state.get("results"):
        st.info("Run the analysis first to export results.")
        st.stop()

    metrics_df_e    = st.session_state["metrics_df"]
    test_preds_e    = st.session_state["test_preds"]
    selected_plan_e = st.session_state["selected_plan"]
    all_scenarios_e = st.session_state["all_scenarios"]
    horizon_df_e    = st.session_state["horizon_df"]
    raw_df_e        = st.session_state["raw_df"]
    budget_e        = st.session_state["budget"]

    st.markdown("### CSV Downloads")
    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        st.download_button("Promotion Plan",   selected_plan_e.to_csv(index=False),
                           "optimized_trade_plan.csv", "text/csv", use_container_width=True)
    with col_b:
        st.download_button("All Scenarios",
                           all_scenarios_e.to_csv(index=False) if all_scenarios_e is not None else "",
                           "all_promotion_scenarios.csv", "text/csv", use_container_width=True)
    with col_c:
        st.download_button("Model Metrics",    metrics_df_e.to_csv(index=False),
                           "model_metrics.csv", "text/csv", use_container_width=True)
    with col_d:
        st.download_button("Demand Forecast",  horizon_df_e.to_csv(index=False),
                           "demand_forecast.csv", "text/csv", use_container_width=True)

    st.markdown("---")
    st.markdown("### HTML Report")
    st.markdown("A standalone, shareable HTML file with all interactive charts and tables.")
    if st.button("Generate HTML Report", type="primary"):
        with st.spinner("Building report..."):
            from src.report_generator import generate_html_report
            html = generate_html_report(
                raw_df=raw_df_e,
                metrics_df=metrics_df_e,
                test_preds=test_preds_e,
                selected_plan=selected_plan_e,
                all_scenarios=all_scenarios_e,
                budget=budget_e,
            )
        st.download_button(
            "Download retail_forecast_report.html",
            html, "retail_forecast_report.html", "text/html",
            use_container_width=True,
        )
        st.success("Report ready — click above to download.")
