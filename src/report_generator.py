"""Standalone HTML report generator using Plotly."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio


def _fig_html(fig, div_id: str = "") -> str:
    return pio.to_html(fig, full_html=False, include_plotlyjs=False,
                       div_id=div_id or None, config={"responsive": True})


def generate_html_report(
    raw_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    test_preds: pd.DataFrame,
    selected_plan: pd.DataFrame,
    all_scenarios: pd.DataFrame | None,
    budget: float,
) -> str:
    """Return a self-contained HTML string with embedded Plotly charts."""
    raw_df = raw_df.copy()
    raw_df["date"] = pd.to_datetime(raw_df["date"])

    best = metrics_df.iloc[0]
    best_name = str(best["model"]).replace("_", " ").title()

    total_spend = float(selected_plan["trade_spend"].sum()) if "trade_spend" in selected_plan.columns else 0.0
    total_inc_profit = float(selected_plan["incremental_profit"].sum()) if "incremental_profit" in selected_plan.columns else 0.0
    blended_roi = (total_inc_profit / total_spend * 100) if total_spend > 0 else 0.0

    # ── Charts ────────────────────────────────────────────────────────────────

    weekly = raw_df.groupby("date", as_index=False)["sales_units"].sum()
    fig_trend = px.line(
        weekly, x="date", y="sales_units",
        labels={"sales_units": "Units Sold", "date": ""},
        template="plotly_white",
    )
    fig_trend.update_traces(line_color="#1f77b4", line_width=2.5)
    fig_trend.update_layout(height=340, margin=dict(t=10, b=10, l=10, r=10))

    weekly_test = (
        test_preds.groupby("date")[["sales_units", "prediction"]].sum().reset_index()
    )
    fig_avp = go.Figure()
    fig_avp.add_trace(go.Scatter(
        x=weekly_test["date"], y=weekly_test["sales_units"],
        name="Actual", line=dict(color="#1f77b4", width=2.5),
    ))
    fig_avp.add_trace(go.Scatter(
        x=weekly_test["date"], y=weekly_test["prediction"],
        name="Predicted", line=dict(color="#ff7f0e", width=2.5, dash="dash"),
    ))
    fig_avp.update_layout(
        template="plotly_white", height=340,
        xaxis_title="Week", yaxis_title="Units Sold",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=10, b=10, l=10, r=10),
    )

    fig_models = px.bar(
        metrics_df.sort_values("WMAPE", ascending=False),
        x="model", y="WMAPE",
        labels={"WMAPE": "WMAPE", "model": ""},
        template="plotly_white",
        color="WMAPE",
        color_continuous_scale="RdYlGn_r",
    )
    fig_models.update_layout(height=260, showlegend=False,
                              margin=dict(t=10, b=10, l=10, r=10))
    fig_models.update_yaxes(tickformat=".1%")

    promo_html_div = "<p style='color:#888'>No profitable promotions found.</p>"
    if not selected_plan.empty and "incremental_profit" in selected_plan.columns:
        plot_df = selected_plan.copy()
        plot_df["label"] = plot_df["sku"] + " / " + plot_df["account"]
        fig_promo = px.bar(
            plot_df.sort_values("incremental_profit"),
            x="incremental_profit", y="label", orientation="h",
            color="promo_type",
            labels={"incremental_profit": "Incremental Profit ($)", "label": ""},
            template="plotly_white",
        )
        fig_promo.update_layout(height=380, legend_title="Promo Type",
                                 margin=dict(t=10, b=10, l=10, r=10))
        promo_html_div = _fig_html(fig_promo, "promo")

    if not selected_plan.empty and "trade_spend" in selected_plan.columns and "incremental_profit" in selected_plan.columns:
        fig_scatter = px.scatter(
            selected_plan,
            x="trade_spend", y="incremental_profit",
            size="predicted_sales_units" if "predicted_sales_units" in selected_plan.columns else None,
            color="promo_type",
            hover_data=["sku", "account"],
            labels={"trade_spend": "Trade Spend ($)", "incremental_profit": "Incremental Profit ($)"},
            template="plotly_white",
        )
        fig_scatter.update_layout(height=340, legend_title="Promo Type",
                                   margin=dict(t=10, b=10, l=10, r=10))
        scatter_html_div = _fig_html(fig_scatter, "scatter")
    else:
        scatter_html_div = ""

    # ── Table rows ────────────────────────────────────────────────────────────

    metric_rows = ""
    for _, row in metrics_df.iterrows():
        cls = ' class="best-row"' if row["model"] == best["model"] else ""
        metric_rows += (
            f"<tr{cls}><td>{str(row['model']).replace('_',' ').title()}</td>"
            f"<td>{row['MAE']:.1f}</td><td>{row['RMSE']:.1f}</td>"
            f"<td>{row['MAPE']:.1%}</td><td>{row['WMAPE']:.1%}</td></tr>"
        )

    display_cols = [
        "sku", "account", "promo_type", "discount_pct", "ad_spend",
        "trade_spend", "predicted_sales_units", "incremental_units",
        "incremental_profit", "incremental_roi",
    ]
    show_cols = [c for c in display_cols if c in selected_plan.columns]
    plan_header = "".join(f"<th>{c.replace('_', ' ').title()}</th>" for c in show_cols)
    plan_rows = ""
    for _, row in selected_plan[show_cols].iterrows():
        cells = ""
        for c in show_cols:
            v = row[c]
            if c == "discount_pct":
                cells += f"<td>{float(v):.0%}</td>"
            elif c in ("ad_spend", "trade_spend", "incremental_profit"):
                cells += f"<td>${float(v):,.0f}</td>"
            elif c == "incremental_roi":
                cells += f"<td>{float(v):.2f}x</td>"
            else:
                cells += f"<td>{v}</td>"
        plan_rows += f"<tr>{cells}</tr>"

    sku_count = raw_df["sku"].nunique()
    account_count = raw_df["account"].nunique()
    generated_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")

    scatter_section = f"""
      <div class="card">
        <h2>Spend vs. Incremental Profit</h2>
        {scatter_html_div}
      </div>""" if scatter_html_div else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Retail Forecast Optimizer — Report</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        background: #f4f6f9; color: #1a1a2e; line-height: 1.5; }}
.page {{ max-width: 1200px; margin: 0 auto; padding: 2rem 1.25rem; }}
header {{ background: linear-gradient(135deg, #1f3c88 0%, #2979c2 100%);
          color: white; padding: 2rem 2.5rem; border-radius: 14px; margin-bottom: 1.75rem;
          box-shadow: 0 4px 20px rgba(31,60,136,.25); }}
header h1 {{ font-size: 1.9rem; font-weight: 700; letter-spacing: -.02em; }}
header .meta {{ opacity: .8; margin-top: .35rem; font-size: .95rem; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem;
             margin-bottom: 1.75rem; }}
.kpi {{ background: white; border-radius: 10px; padding: 1.2rem 1.4rem;
        box-shadow: 0 1px 5px rgba(0,0,0,.07); border-left: 4px solid #1f77b4; }}
.kpi.green  {{ border-left-color: #2ecc71; }}
.kpi.orange {{ border-left-color: #e67e22; }}
.kpi.purple {{ border-left-color: #9b59b6; }}
.kpi-label {{ font-size: .75rem; color: #777; text-transform: uppercase;
              letter-spacing: .06em; margin-bottom: .3rem; }}
.kpi-value {{ font-size: 1.65rem; font-weight: 700; color: #1f3c88; }}
.kpi-sub   {{ font-size: .75rem; color: #aaa; margin-top: .2rem; }}
.card {{ background: white; border-radius: 10px; padding: 1.5rem;
         box-shadow: 0 1px 5px rgba(0,0,0,.07); margin-bottom: 1.5rem; }}
.card h2 {{ font-size: 1rem; font-weight: 600; color: #1f3c88; text-transform: uppercase;
            letter-spacing: .05em; border-bottom: 2px solid #e8ecf3;
            padding-bottom: .5rem; margin-bottom: 1rem; }}
.two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 1.5rem; }}
table {{ width: 100%; border-collapse: collapse; font-size: .84rem; margin-top: .75rem; }}
th {{ background: #1f3c88; color: white; padding: .55rem .75rem; text-align: left;
      font-weight: 600; font-size: .8rem; }}
td {{ padding: .5rem .75rem; border-bottom: 1px solid #eef1f7; }}
tr:last-child td {{ border-bottom: none; }}
tbody tr:hover td {{ background: #f5f8ff; }}
tr.best-row td {{ font-weight: 700; background: #eef6ff; }}
footer {{ text-align: center; color: #bbb; font-size: .78rem;
          margin-top: 2rem; padding: 1.25rem; }}
@media (max-width: 840px) {{
  .kpi-grid {{ grid-template-columns: 1fr 1fr; }}
  .two-col  {{ grid-template-columns: 1fr; }}
}}
@media (max-width: 480px) {{
  .kpi-grid {{ grid-template-columns: 1fr; }}
  header h1 {{ font-size: 1.4rem; }}
}}
</style>
</head>
<body>
<div class="page">

  <header>
    <h1>📈 Retail Forecast Optimizer — Report</h1>
    <div class="meta">
      {sku_count} SKUs · {account_count} Accounts · Budget: ${budget:,.0f} · Generated {generated_at}
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Best Model</div>
      <div class="kpi-value">{best_name}</div>
      <div class="kpi-sub">Selected by lowest WMAPE</div>
    </div>
    <div class="kpi green">
      <div class="kpi-label">WMAPE</div>
      <div class="kpi-value">{best["WMAPE"]:.1%}</div>
      <div class="kpi-sub">MAE: {best["MAE"]:.0f} units</div>
    </div>
    <div class="kpi orange">
      <div class="kpi-label">Incremental Profit</div>
      <div class="kpi-value">${total_inc_profit:,.0f}</div>
      <div class="kpi-sub">Above no-promo baseline</div>
    </div>
    <div class="kpi purple">
      <div class="kpi-label">Blended ROI</div>
      <div class="kpi-value">{blended_roi:.0f}%</div>
      <div class="kpi-sub">On ${total_spend:,.0f} allocated</div>
    </div>
  </div>

  <div class="card">
    <h2>Weekly Sales Trend</h2>
    {_fig_html(fig_trend, "trend")}
  </div>

  <div class="two-col">
    <div class="card">
      <h2>Holdout Forecast: Actual vs. Predicted</h2>
      {_fig_html(fig_avp, "avp")}
    </div>
    <div class="card">
      <h2>Model Comparison</h2>
      {_fig_html(fig_models, "models")}
      <table>
        <thead><tr>
          <th>Model</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>WMAPE</th>
        </tr></thead>
        <tbody>{metric_rows}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Optimized Promotion Plan — Incremental Profit</h2>
    {promo_html_div}
  </div>

  {scatter_section}

  <div class="card">
    <h2>Recommended Promotion Actions</h2>
    <table>
      <thead><tr>{plan_header}</tr></thead>
      <tbody>{plan_rows}</tbody>
    </table>
  </div>

  <footer>
    Retail Forecast Optimizer · Report generated {generated_at}
  </footer>
</div>
</body>
</html>"""
