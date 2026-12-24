"""Page 1: Executive Overview dashboard wired directly to live database metrics."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.theme import PALETTE, apply_plotly_theme
from dashboard.components.ui_helpers import (
    get_dashboard_service,
    render_empty_state,
    render_kpi_card,
    render_prototype_banner,
    render_section_header,
)

st.title("Operations Overview")
st.markdown(
    "<div class='fg-subtitle'>Live summary of ingested observations, historical failures, model risk tiers, data quality, and pipeline health.</div>",
    unsafe_allow_html=True,
)

service, _url, db_error = get_dashboard_service()
if db_error or service is None:
    st.error(db_error or "Database service unavailable.")
    st.stop()

kpis = service.get_overview_kpis()
render_prototype_banner(has_simulated_data=kpis["has_simulated_data"])

if kpis["total_observations"] == 0:
    render_empty_state(
        "No machine observations loaded yet",
        "python scripts/download_data.py\npython -m src.pipeline",
    )
    st.stop()

# 6 live KPI cards in two balanced rows
c1, c2, c3 = st.columns(3)
with c1:
    sim_note = f"{kpis['simulated_observations']:,} simulated" if kpis["simulated_observations"] else "Official dataset only"
    render_kpi_card("Total Observations", f"{kpis['total_observations']:,}", sim_note, "cyan")
with c2:
    render_kpi_card(
        "Historical Failure Count",
        f"{kpis['historical_failures']:,}",
        f"Across {kpis['labelled_observations']:,} labelled records",
        "red",
    )
with c3:
    render_kpi_card(
        "Historical Failure Rate",
        f"{kpis['historical_failure_rate_pct']:.2f}%",
        "Imbalanced target class (rare event)",
        "amber",
    )

c4, c5, c6 = st.columns(3)
with c4:
    render_kpi_card(
        "Predicted High-Risk Obs.",
        f"{kpis['predicted_high_risk_count']:,}",
        f"{kpis['anomaly_count']:,} unsupervised anomalies flagged",
        "red" if kpis["predicted_high_risk_count"] > 0 else "teal",
    )
with c5:
    q_str = f"{kpis['latest_quality_score']:.2f} / 100" if kpis["latest_quality_score"] is not None else "N/A"
    render_kpi_card(
        "Latest Data-Quality Score",
        q_str,
        "Most recent ETL execution score",
        "teal" if (kpis["latest_quality_score"] or 0) >= 90 else "amber",
    )
with c6:
    status = kpis["latest_pipeline_status"]
    accent = "teal" if status == "SUCCESS" else ("amber" if status == "PARTIAL_SUCCESS" else "red")
    render_kpi_card(
        "Latest Pipeline Status",
        status,
        kpis["latest_run_id"] or "—",
        accent,
    )

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

# Row 1 charts: Sensor distribution + Historical failure rate by product type
obs_df = service.get_enriched_observations_df(data_origin="all")
left, right = st.columns([1.25, 1.0])

with left:
    render_section_header("Sensor Distribution")
    sensor_choice = st.selectbox(
        "Select sensor or derived feature",
        options=[
            ("rotational_speed_rpm", "Rotational Speed [rpm]"),
            ("torque_nm", "Torque [Nm]"),
            ("tool_wear_min", "Tool Wear [min]"),
            ("air_temperature_k", "Air Temperature [K]"),
            ("process_temperature_k", "Process Temperature [K]"),
            ("temp_diff_k", "Temperature Difference [K]"),
            ("mechanical_power_w", "Mechanical Power [W]"),
        ],
        format_func=lambda item: item[1],
        label_visibility="collapsed",
    )
    col_key, col_label = sensor_choice
    hist_df = obs_df.copy()
    hist_df["Outcome"] = hist_df["actual_failure"].map(
        {0: "No Failure", 1: "Historical Failure"}
    ).fillna("Unlabelled / Simulated")
    fig_hist = px.histogram(
        hist_df,
        x=col_key,
        color="Outcome",
        nbins=40,
        barmode="overlay",
        opacity=0.72,
        color_discrete_map={
            "No Failure": PALETTE["accent_cyan"],
            "Historical Failure": PALETTE["accent_red"],
            "Unlabelled / Simulated": PALETTE["accent_amber"],
        },
        labels={col_key: col_label},
    )
    apply_plotly_theme(fig_hist, height=320, title=f"Distribution of {col_label}")
    st.plotly_chart(fig_hist, use_container_width=True)

with right:
    render_section_header("Historical Failures by Product Type")
    ftype_df = service.get_failures_by_product_type_df()
    if ftype_df.empty:
        st.info("No labelled observations available for failure-rate breakdown.")
    else:
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    x=ftype_df["product_type"],
                    y=ftype_df["failure_rate_pct"],
                    text=[
                        f"{r.failure_rate_pct:.2f}%<br>({int(r.failures)}/{int(r.observations)})"
                        for r in ftype_df.itertuples(index=False)
                    ],
                    textposition="outside",
                    marker_color=[PALETTE["accent_cyan"], PALETTE["accent_teal"], PALETTE["accent_amber"]],
                )
            ]
        )
        fig_bar.update_yaxes(title_text="Failure Rate (%)", range=[0, max(ftype_df["failure_rate_pct"].max() * 1.32, 1.0)])
        fig_bar.update_xaxes(title_text="Product Variant (L / M / H)")
        apply_plotly_theme(fig_bar, height=362, title="Failure Rate by Product Variant")
        st.plotly_chart(fig_bar, use_container_width=True)

# Row 2: Model prediction distribution + Recent pipeline runs
left2, right2 = st.columns([1.0, 1.25])
with left2:
    render_section_header("Model Prediction Risk Distribution")
    pred_dist = service.get_prediction_distribution_df()
    if pred_dist.empty:
        st.info("No scored predictions yet. Train & score via `python -m src.ml.train` and `python -m src.pipeline`.")
    else:
        order = ["Low Risk", "Medium Risk", "High Risk"]
        pred_dist["sort_key"] = pred_dist["risk_category"].map({k: i for i, k in enumerate(order)})
        pred_dist = pred_dist.sort_values("sort_key")
        color_map = {
            "Low Risk": PALETTE["accent_teal"],
            "Medium Risk": PALETTE["accent_amber"],
            "High Risk": PALETTE["accent_red"],
        }
        fig_pred = go.Figure(
            data=[
                go.Bar(
                    x=pred_dist["risk_category"],
                    y=pred_dist["observations"],
                    marker_color=[color_map.get(c, PALETTE["accent_cyan"]) for c in pred_dist["risk_category"]],
                    text=[f"{int(v):,}" for v in pred_dist["observations"]],
                    textposition="outside",
                )
            ]
        )
        fig_pred.update_yaxes(title_text="Observations", range=[0, pred_dist["observations"].max() * 1.18])
        apply_plotly_theme(fig_pred, height=300, title="Active Classifier Risk Tiers")
        st.plotly_chart(fig_pred, use_container_width=True)

with right2:
    render_section_header("Recent Pipeline Runs")
    runs_df = service.get_pipeline_runs_df()
    if runs_df.empty:
        st.info("No pipeline runs recorded.")
    else:
        display_cols = [
            "run_id",
            "source",
            "status",
            "records_received",
            "records_inserted",
            "records_rejected",
            "quality_score",
            "started_at",
        ]
        st.dataframe(
            runs_df[display_cols].head(8),
            use_container_width=True,
            hide_index=True,
            column_config={
                "quality_score": st.column_config.NumberColumn("Quality Score", format="%.2f"),
                "started_at": st.column_config.DatetimeColumn("Started (UTC)", format="YYYY-MM-DD HH:mm:ss"),
            },
        )
