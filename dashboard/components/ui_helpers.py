"""Reusable UI cards, badges, service loader, and empty/error states."""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Optional

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, mask_database_url
from src.database import create_db_engine, init_database_schema, verify_connection
from src.services.bootstrap import bootstrap_sqlite_if_empty
from src.services.dashboard_service import DashboardService


def get_dashboard_service() -> tuple[Optional[DashboardService], str, Optional[str]]:
    """Build (or reuse) a cached DB-backed DashboardService without leaking credentials."""
    cfg = load_config()
    db_url = cfg.database.build_url()
    safe_url = mask_database_url(db_url)
    try:
        engine = _get_cached_engine(db_url)
        if not verify_connection(engine):
            return None, safe_url, "Database connectivity check failed. Confirm server status or switch to SQLite."
        init_database_schema(engine)
        if engine.dialect.name == "sqlite":
            with st.spinner("Checking FactoryGuard database (one-time bootstrap runs on fresh cloud deploys)..."):
                _ensure_sqlite_bootstrapped(db_url)
        return DashboardService(engine=engine, config=cfg), safe_url, None
    except Exception as exc:
        return None, safe_url, f"Unable to connect to database: {exc}"


@st.cache_resource(show_spinner=False)
def _get_cached_engine(database_url: str):
    return create_db_engine(database_url=database_url)


@st.cache_resource(show_spinner=False)
def _ensure_sqlite_bootstrapped(database_url: str) -> bool:
    cfg = load_config()
    engine = _get_cached_engine(database_url)
    return bootstrap_sqlite_if_empty(engine, config=cfg)


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = "cyan",
) -> None:
    """Render a crisp, accessible industrial KPI card."""
    safe_label = html.escape(label)
    safe_val = html.escape(value)
    safe_sub = html.escape(subtitle)
    sub_html = f"<div class='fg-kpi-sub'>{safe_sub}</div>" if safe_sub else ""
    st.markdown(
        f"""
        <div class="fg-kpi-card fg-kpi-accent-{accent}">
            <div class="fg-kpi-label">{safe_label}</div>
            <div class="fg-kpi-value">{safe_val}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str) -> None:
    st.markdown(f"<div class='fg-section-title'>{html.escape(title)}</div>", unsafe_allow_html=True)


def render_prototype_banner(has_simulated_data: bool = False) -> None:
    extra = (
        " &nbsp;|&nbsp; <strong>DEMO DATA DETECTED:</strong> Simulated batch rows are "
        "currently loaded alongside the official dataset — use the source filter to isolate them."
        if has_simulated_data
        else ""
    )
    st.markdown(
        f"""
        <div class="fg-banner">
            <strong>PROTOTYPE NOTICE:</strong> Built on the synthetic <em>UCI AI4I 2020</em> dataset
            for educational &amp; portfolio demonstration. Not validated for real-world or
            safety-critical industrial maintenance decisions.{extra}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, command_hint: str) -> None:
    st.info(f"**{title}**\n\nRun the following command to populate data:\n```powershell\n{command_hint}\n```")


def render_status_badge(status: str) -> str:
    upper = status.upper()
    if upper in ("SUCCESS", "VALID", "NORMAL", "LOW RISK"):
        cls = "fg-badge-ok"
    elif upper in ("PARTIAL_SUCCESS", "WARNING", "MEDIUM RISK", "RUNNING"):
        cls = "fg-badge-warn"
    elif upper in ("FAILED", "CRITICAL", "HIGH RISK", "ANOMALY"):
        cls = "fg-badge-danger"
    else:
        cls = "fg-badge-info"
    return f"<span class='fg-badge {cls}'>{html.escape(status)}</span>"
