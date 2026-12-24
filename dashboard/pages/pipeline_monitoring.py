"""Page 5: Pipeline Execution History & Operational Monitoring."""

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

st.title("Pipeline Execution Monitoring")
st.markdown(
    "<div class='fg-subtitle'>Real ETL execution timestamps (UTC), throughput, rejection rates, duration, and error logs. Sensor event timelines are not fabricated.</div>",
    unsafe_allow_html=True,
)

service, _url, db_error = get_dashboard_service()
if db_error or service is None:
    st.error(db_error or "Database service unavailable.")
    st.stop()

kpis = service.get_overview_kpis()
render_prototype_banner(has_simulated_data=kpis["has_simulated_data"])

runs_df = service.get_pipeline_runs_df()
if runs_df.empty:
    render_empty_state("No pipeline executions logged yet", "python -m src.pipeline")
    st.stop()

total_runs = len(runs_df)
success_runs = int((runs_df["status"] == "SUCCESS").sum())
partial_runs = int((runs_df["status"] == "PARTIAL_SUCCESS").sum())
failed_runs = int((runs_df["status"] == "FAILED").sum())
avg_duration = float(runs_df["duration_ms"].dropna().mean()) if runs_df["duration_ms"].notna().any() else 0.0

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Total Pipeline Runs", f"{total_runs:,}", "Recorded in pipeline_runs", "cyan")
with c2:
    render_kpi_card("Successful Runs", f"{success_runs:,}", f"{partial_runs:,} partial success", "teal")
with c3:
    render_kpi_card("Failed Runs", f"{failed_runs:,}", "Requires investigation", "red" if failed_runs > 0 else "teal")
with c4:
    render_kpi_card("Avg Duration", f"{avg_duration:,.0f} ms", "Wall-clock ETL runtime", "amber")

plot_df = runs_df.sort_values("started_at", ascending=True).copy()
plot_df["run_label"] = plot_df["run_id"].str[-12:]

left, right = st.columns(2)
with left:
    render_section_header("Processing Duration by Run (ms)")
    fig_dur = px.bar(
        plot_df,
        x="run_label",
        y="duration_ms",
        color="status",
        hover_data=["run_id", "source", "records_received", "records_rejected", "started_at"],
        color_discrete_map={
            "SUCCESS": PALETTE["accent_teal"],
            "PARTIAL_SUCCESS": PALETTE["accent_amber"],
            "FAILED": PALETTE["accent_red"],
            "RUNNING": PALETTE["accent_cyan"],
        },
        labels={"run_label": "Run ID Suffix", "duration_ms": "Duration (ms)"},
    )
    apply_plotly_theme(fig_dur, height=320)
    st.plotly_chart(fig_dur, use_container_width=True)

with right:
    render_section_header("Records Accepted vs Rejected per Run")
    fig_rec = go.Figure(
        data=[
            go.Bar(name="Valid (Retained)", x=plot_df["run_label"], y=plot_df["records_valid"], marker_color=PALETTE["accent_teal"]),
            go.Bar(name="Rejected (Quarantined)", x=plot_df["run_label"], y=plot_df["records_rejected"], marker_color=PALETTE["accent_red"]),
        ]
    )
    fig_rec.update_layout(barmode="stack")
    fig_rec.update_xaxes(title_text="Run ID Suffix")
    fig_rec.update_yaxes(title_text="Row Count")
    apply_plotly_theme(fig_rec, height=320)
    st.plotly_chart(fig_rec, use_container_width=True)

render_section_header("Pipeline Execution History Table")
st.dataframe(
    runs_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "started_at": st.column_config.DatetimeColumn("Started (UTC)", format="YYYY-MM-DD HH:mm:ss"),
        "completed_at": st.column_config.DatetimeColumn("Completed (UTC)", format="YYYY-MM-DD HH:mm:ss"),
        "quality_score": st.column_config.NumberColumn("Quality Score", format="%.2f"),
        "is_simulated": st.column_config.CheckboxColumn("Simulated"),
    },
)

failed_df = runs_df.loc[runs_df["error_summary"].notna() & (runs_df["error_summary"].astype(str) != "")]
if not failed_df.empty:
    render_section_header("Failure & Error Logs")
    for row in failed_df.itertuples(index=False):
        with st.expander(f"{row.run_id} — {row.source} ({row.status})"):
            st.code(str(row.error_summary))
