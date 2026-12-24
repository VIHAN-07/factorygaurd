"""Page 4: Data Quality monitoring, validation issues, and quarantined records."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.theme import PALETTE, apply_plotly_theme
from dashboard.components.ui_helpers import (
    get_dashboard_service,
    render_empty_state,
    render_kpi_card,
    render_prototype_banner,
    render_section_header,
)

st.title("Data Quality & Quarantine Monitor")
st.markdown(
    "<div class='fg-subtitle'>Inspect validation rule outcomes, data-quality component scores, missingness, duplicate counts, and quarantined records.</div>",
    unsafe_allow_html=True,
)

service, _url, db_error = get_dashboard_service()
if db_error or service is None:
    st.error(db_error or "Database service unavailable.")
    st.stop()

kpis = service.get_overview_kpis()
render_prototype_banner(has_simulated_data=kpis["has_simulated_data"])

reports = service.get_quality_reports()
runs_df = service.get_pipeline_runs_df()
if not reports and runs_df.empty:
    render_empty_state("No data-quality reports generated yet", "python -m src.pipeline")
    st.stop()

# Select batch report
run_options = [r["run_id"] for r in reports] if reports else runs_df["run_id"].tolist()
selected_run_id = st.selectbox("Inspect Pipeline Batch Run", options=run_options)
active_report = next((r for r in reports if r["run_id"] == selected_run_id), None)

if active_report:
    sev = active_report["severity_counts"]
    comp = active_report["component_scores"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Overall Quality Score",
            f"{active_report['quality_score']:.2f} / 100",
            f"Source: {active_report['source']}" + (" (SIM)" if active_report.get("is_simulated") else ""),
            "teal" if active_report["quality_score"] >= 90 else "amber",
        )
    with c2:
        render_kpi_card("Critical Issues", f"{sev['CRITICAL']:,}", f"{active_report['records_rejected']:,} rows quarantined", "red" if sev["CRITICAL"] > 0 else "teal")
    with c3:
        render_kpi_card("Warnings", f"{sev['WARNING']:,}", "Unusual but retained rows", "amber" if sev["WARNING"] > 0 else "teal")
    with c4:
        render_kpi_card("Duplicate UDIs", f"{active_report['duplicate_udi_count']:,}", f"Exact dup rows: {active_report['duplicate_row_count']:,}", "cyan")

    st.caption(f"**Scoring Formula:** `{active_report['scoring_formula']}`")

    left, right = st.columns(2)
    with left:
        render_section_header("Issues by Column")
        col_counts = active_report.get("issues_by_column", {})
        if not col_counts:
            st.success("Zero validation issues reported for this batch.")
        else:
            col_df = pd.DataFrame(
                [{"column": k, "count": v} for k, v in col_counts.items()]
            ).sort_values("count", ascending=True)
            fig_col = px.bar(
                col_df,
                x="count",
                y="column",
                orientation="h",
                color_discrete_sequence=[PALETTE["accent_amber"]],
                labels={"count": "Issue Count", "column": "Column"},
            )
            apply_plotly_theme(fig_col, height=300)
            st.plotly_chart(fig_col, use_container_width=True)

    with right:
        render_section_header("Component Scores & Missing Values")
        comp_df = pd.DataFrame(
            [{"Component": k.replace("_", " ").title(), "Score": v} for k, v in comp.items()]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        miss_df = pd.DataFrame(
            [{"Column": k, "Missing Count": v} for k, v in active_report.get("missing_values_by_column", {}).items()]
        )
        if not miss_df.empty:
            st.dataframe(miss_df, use_container_width=True, hide_index=True)

# Individual Validation Issues Inspector
render_section_header("Individual Validation Issues")
ic1, ic2 = st.columns([1.2, 1.0])
with ic1:
    issue_run_filter = st.selectbox("Filter issues by run", options=["All", selected_run_id], index=1)
with ic2:
    sev_filter = st.selectbox("Severity Filter", options=["All", "CRITICAL", "WARNING", "INFO"])

issues_df = service.get_quality_issues_df(
    run_id=None if issue_run_filter == "All" else issue_run_filter,
    severity=None if sev_filter == "All" else sev_filter,
    limit=500,
)
if issues_df.empty:
    st.info("No validation issues match the current filter.")
else:
    display_cols = [
        "run_id",
        "severity",
        "issue_category",
        "column_name",
        "record_identifier",
        "source_row_number",
        "observed_value",
        "description",
    ]
    st.dataframe(issues_df[[c for c in display_cols if c in issues_df.columns]], use_container_width=True, hide_index=True)

# Quarantined / Rejected Records Viewer
render_section_header("Quarantined / Rejected Records")
quarantine_df = service.get_quarantined_records_df(run_id=selected_run_id)
if quarantine_df.empty:
    st.success(f"Zero records quarantined for run `{selected_run_id}`.")
else:
    st.warning(f"{len(quarantine_df):,} invalid record(s) preserved in `data/quarantine/` for audit and remediation.")
    st.dataframe(quarantine_df, use_container_width=True, hide_index=True)
