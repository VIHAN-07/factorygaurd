"""FactoryGuard — Industrial Predictive Maintenance & Machine Intelligence Dashboard.

Launch via:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.theme import INDUSTRIAL_CSS, PALETTE
from dashboard.components.ui_helpers import get_dashboard_service, render_status_badge

st.set_page_config(
    page_title="FactoryGuard — Predictive Maintenance Platform",
    page_icon="FG",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(INDUSTRIAL_CSS, unsafe_allow_html=True)

# Shared sidebar context (always live, never hardcoded credentials or fake stats)
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 0.2rem 0 0.9rem 0; border-bottom: 1px solid {PALETTE['border']}; margin-bottom: 0.85rem;">
            <div style="font-size: 1.25rem; font-weight: 800; letter-spacing: 0.04em; color: {PALETTE['text_primary']};">
                FACTORY<span style="color: {PALETTE['accent_cyan']};">GUARD</span>
            </div>
            <div style="font-size: 0.74rem; color: {PALETTE['text_muted']}; letter-spacing: 0.05em; text-transform: uppercase;">
                Machine Intelligence Prototype
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

service, safe_db_url, db_error = get_dashboard_service()

pages = [
    st.Page("pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/machine_health.py", title="Machine Health", icon=":material/precision_manufacturing:"),
    st.Page("pages/predictive_analytics.py", title="Predictive Analytics", icon=":material/analytics:"),
    st.Page("pages/data_quality.py", title="Data Quality", icon=":material/verified_user:"),
    st.Page("pages/pipeline_monitoring.py", title="Pipeline Monitoring", icon=":material/monitoring:"),
]

nav = st.navigation(pages)

with st.sidebar:
    st.markdown(f"<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    backend_label = "SQLite" if safe_db_url.startswith("sqlite") else "MySQL"
    if db_error:
        st.markdown(render_status_badge("DB DISCONNECTED"), unsafe_allow_html=True)
        st.caption(db_error)
    else:
        st.markdown(render_status_badge(f"DB: {backend_label}"), unsafe_allow_html=True)
        if service is not None:
            models = service.get_active_models()
            clf = models.get("classification")
            anom = models.get("anomaly_detection")
            if clf:
                st.caption(
                    f"**Active Classifier:** `{clf['model_name']}`  \n"
                    f"Threshold: `{clf['decision_threshold']:.2f}`"
                )
            else:
                st.caption("No classifier registered yet.")
            if anom:
                st.caption(f"**Anomaly Detector:** `{anom['algorithm']}`")
            kpis = service.get_overview_kpis()
            if kpis["has_simulated_data"]:
                st.markdown(render_status_badge("DEMO DATA PRESENT"), unsafe_allow_html=True)
                st.caption(f"{kpis['simulated_observations']} simulated batch rows in DB.")

    st.divider()
    st.caption(
        "Dataset: UCI AI4I 2020 (ID 601) — synthetic, CC BY 4.0. "
        "`product_id` codes are product variants, not persistent physical machines."
    )

nav.run()
