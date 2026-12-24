"""Page 2: Observation-level Machine Health explorer with working filters."""

from __future__ import annotations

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

st.title("Machine Health & Observation Explorer")
st.markdown(
    "<div class='fg-subtitle'>Filter individual sensor observations by product variant, supervised risk tier, unsupervised anomaly status, and data origin. <strong>Note:</strong> <code>product_id</code> codes are variant+serial labels, not persistent physical machine IDs.</div>",
    unsafe_allow_html=True,
)

service, _url, db_error = get_dashboard_service()
if db_error or service is None:
    st.error(db_error or "Database service unavailable.")
    st.stop()

kpis = service.get_overview_kpis()
render_prototype_banner(has_simulated_data=kpis["has_simulated_data"])

if kpis["total_observations"] == 0:
    render_empty_state("No observations available", "python -m src.pipeline")
    st.stop()

# Filters bar
f1, f2, f3, f4 = st.columns(4)
with f1:
    product_type = st.selectbox("Product Type", options=["All", "L", "M", "H"])
with f2:
    risk_category = st.selectbox(
        "Risk Category", options=["All", "High Risk", "Medium Risk", "Low Risk", "Unscored"]
    )
with f3:
    anomaly_status = st.selectbox(
        "Anomaly Status", options=["All", "Anomaly", "Normal", "Unscored"]
    )
with f4:
    origin_label = st.selectbox(
        "Data Origin",
        options=["All Sources", "Official UCI Only", "Simulated Demo Only"],
    )
origin_map = {
    "All Sources": "all",
    "Official UCI Only": "official",
    "Simulated Demo Only": "simulated",
}

filtered_df = service.get_enriched_observations_df(
    product_type=product_type,
    risk_category=risk_category,
    anomaly_status=anomaly_status,
    data_origin=origin_map[origin_label],
)

m1, m2, m3, m4 = st.columns(4)
with m1:
    render_kpi_card("Matching Observations", f"{len(filtered_df):,}", "After active filters", "cyan")
with m2:
    hr_cnt = int((filtered_df["risk_category"] == "High Risk").sum()) if not filtered_df.empty else 0
    render_kpi_card("High Risk", f"{hr_cnt:,}", "Supervised score >= threshold", "red")
with m3:
    an_cnt = int((filtered_df["anomaly_label"] == "Anomaly").sum()) if not filtered_df.empty else 0
    render_kpi_card("Anomalies", f"{an_cnt:,}", "Unsupervised Isolation Forest", "amber")
with m4:
    fail_cnt = (
        int((filtered_df["actual_failure"] == 1).sum())
        if not filtered_df.empty and filtered_df["actual_failure"].notna().any()
        else 0
    )
    render_kpi_card("Historical Failures", f"{fail_cnt:,}", "Labelled rows only", "slate")

if filtered_df.empty:
    st.warning("No observations match the selected filter combination.")
    st.stop()

st.caption(
    "**Important distinction:** An *Anomaly* flags an unusual sensor pattern in feature space; "
    "it is **not** automatically a confirmed failure. *Risk Category* comes from the supervised "
    "failure classifier and reflects uncalibrated prototype risk ranking."
)

# Visual operating envelope scatter plot
render_section_header("Operating Envelope — Torque vs Rotational Speed")
color_mode = st.radio(
    "Color observations by",
    options=["Risk Category", "Anomaly Status"],
    horizontal=True,
)
sample_df = filtered_df if len(filtered_df) <= 3500 else filtered_df.sample(3500, random_state=42)
if color_mode == "Risk Category":
    fig = px.scatter(
        sample_df,
        x="rotational_speed_rpm",
        y="torque_nm",
        color="risk_category",
        hover_data=["udi", "product_id", "tool_wear_min", "temp_diff_k", "failure_probability", "failure_type"],
        color_discrete_map={
            "Low Risk": PALETTE["accent_teal"],
            "Medium Risk": PALETTE["accent_amber"],
            "High Risk": PALETTE["accent_red"],
            "Unscored": PALETTE["accent_slate"],
        },
        opacity=0.68,
        labels={"rotational_speed_rpm": "Rotational Speed [rpm]", "torque_nm": "Torque [Nm]"},
    )
else:
    fig = px.scatter(
        sample_df,
        x="rotational_speed_rpm",
        y="torque_nm",
        color="anomaly_label",
        hover_data=["udi", "product_id", "tool_wear_min", "temp_diff_k", "normalized_anomaly_risk", "failure_type"],
        color_discrete_map={
            "Normal": PALETTE["accent_cyan"],
            "Anomaly": PALETTE["accent_red"],
            "Unscored": PALETTE["accent_slate"],
        },
        opacity=0.68,
        labels={"rotational_speed_rpm": "Rotational Speed [rpm]", "torque_nm": "Torque [Nm]"},
    )
apply_plotly_theme(fig, height=370)
st.plotly_chart(fig, use_container_width=True)
if len(filtered_df) > 3500:
    st.caption(f"Showing deterministic 3,500-row sample in scatter plot out of {len(filtered_df):,} matching observations.")

# Observation detail table
render_section_header("Observation-Level Records")
show_cols = [
    "udi",
    "product_id",
    "product_type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "failure_probability",
    "risk_category",
    "anomaly_label",
    "normalized_anomaly_risk",
    "actual_failure",
    "failure_type",
    "quality_status",
    "is_simulated",
]
present_cols = [c for c in show_cols if c in filtered_df.columns]
st.dataframe(
    filtered_df[present_cols].head(500),
    use_container_width=True,
    hide_index=True,
    column_config={
        "product_id": st.column_config.TextColumn("Product Code*"),
        "failure_probability": st.column_config.ProgressColumn(
            "Failure Score", min_value=0.0, max_value=1.0, format="%.3f"
        ),
        "normalized_anomaly_risk": st.column_config.NumberColumn("Anomaly Idx (0-100)", format="%.1f"),
        "actual_failure": st.column_config.NumberColumn("Actual Failure"),
        "is_simulated": st.column_config.CheckboxColumn("Simulated"),
    },
)
st.caption(
    f"Displaying top {min(500, len(filtered_df)):,} of {len(filtered_df):,} rows sorted by highest predicted failure score. "
    "*Product Code denotes variant + serial number, NOT a persistent physical machine ID."
)
