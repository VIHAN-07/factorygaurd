"""Industrial dark-navy visual design tokens and Plotly styling helpers."""

from __future__ import annotations

from typing import Any

PALETTE = {
    "bg_canvas": "#0B1120",
    "bg_surface": "#111827",
    "bg_card": "#131D31",
    "border": "#243044",
    "text_primary": "#E2E8F0",
    "text_muted": "#94A3B8",
    "accent_cyan": "#38BDF8",
    "accent_teal": "#14B8A6",
    "accent_amber": "#F59E0B",
    "accent_red": "#EF4444",
    "accent_slate": "#64748B",
}

INDUSTRIAL_CSS = f"""
<style>
    /* Global canvas & typography */
    .stApp {{
        background-color: {PALETTE["bg_canvas"]};
        color: {PALETTE["text_primary"]};
        font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    }}
    section[data-testid="stSidebar"] {{
        background-color: {PALETTE["bg_surface"]};
        border-right: 1px solid {PALETTE["border"]};
    }}
    /* Subtle header spacing */
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }}
    /* KPI Cards */
    .fg-kpi-card {{
        background: {PALETTE["bg_card"]};
        border: 1px solid {PALETTE["border"]};
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
        height: 100%;
        min-width: 0;
        overflow: hidden;
    }}
    .fg-kpi-label {{
        color: {PALETTE["text_muted"]};
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.3rem;
        line-height: 1.25;
        word-break: normal;
        overflow-wrap: break-word;
    }}
    .fg-kpi-value {{
        color: {PALETTE["text_primary"]};
        font-size: clamp(1.22rem, 1.45vw, 1.62rem);
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
        margin-bottom: 0.25rem;
        word-break: normal;
        overflow-wrap: break-word;
    }}
    .fg-kpi-sub {{
        color: {PALETTE["text_muted"]};
        font-size: 0.76rem;
        line-height: 1.3;
        word-break: normal;
        overflow-wrap: break-word;
    }}
    .fg-kpi-accent-cyan {{ border-left: 3px solid {PALETTE["accent_cyan"]}; }}
    .fg-kpi-accent-teal {{ border-left: 3px solid {PALETTE["accent_teal"]}; }}
    .fg-kpi-accent-amber {{ border-left: 3px solid {PALETTE["accent_amber"]}; }}
    .fg-kpi-accent-red {{ border-left: 3px solid {PALETTE["accent_red"]}; }}
    .fg-kpi-accent-slate {{ border-left: 3px solid {PALETTE["accent_slate"]}; }}

    /* Badges & banners */
    .fg-badge {{
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }}
    .fg-badge-info {{
        background: rgba(56, 189, 248, 0.14);
        color: {PALETTE["accent_cyan"]};
        border: 1px solid rgba(56, 189, 248, 0.35);
    }}
    .fg-badge-warn {{
        background: rgba(245, 158, 11, 0.14);
        color: {PALETTE["accent_amber"]};
        border: 1px solid rgba(245, 158, 11, 0.35);
    }}
    .fg-badge-danger {{
        background: rgba(239, 68, 68, 0.14);
        color: {PALETTE["accent_red"]};
        border: 1px solid rgba(239, 68, 68, 0.35);
    }}
    .fg-badge-ok {{
        background: rgba(20, 184, 166, 0.14);
        color: {PALETTE["accent_teal"]};
        border: 1px solid rgba(20, 184, 166, 0.35);
    }}
    .fg-banner {{
        background: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-radius: 8px;
        padding: 0.65rem 0.95rem;
        font-size: 0.84rem;
        color: #FCD34D;
        margin-bottom: 1rem;
    }}
    .fg-section-title {{
        font-size: 1.02rem;
        font-weight: 600;
        color: {PALETTE["text_primary"]};
        margin-top: 0.6rem;
        margin-bottom: 0.45rem;
        padding-bottom: 0.25rem;
        border-bottom: 1px solid {PALETTE["border"]};
    }}
    .fg-subtitle {{
        color: {PALETTE["text_muted"]};
        font-size: 0.90rem;
        margin-top: -0.45rem;
        margin-bottom: 1.1rem;
    }}
</style>
"""


def apply_plotly_theme(fig: Any, height: int = 340, title: str | None = None) -> Any:
    """Apply consistent dark-navy industrial styling to any Plotly figure."""
    layout_kwargs: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": PALETTE["bg_card"],
        "font": {"color": PALETTE["text_primary"], "family": "Inter, Segoe UI, sans-serif", "size": 12},
        "height": height,
        "margin": {"l": 56, "r": 28, "t": 62 if title else 48, "b": 52},
        "xaxis": {"gridcolor": PALETTE["border"], "zerolinecolor": PALETTE["border"], "automargin": True},
        "yaxis": {"gridcolor": PALETTE["border"], "zerolinecolor": PALETTE["border"], "automargin": True},
        "legend": {
            "orientation": "h",
            "title": {"text": ""},
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(17,24,39,0.0)",
            "borderwidth": 0,
            "font": {"size": 11},
        },
    }
    if title:
        layout_kwargs["title"] = {"text": title, "font": {"size": 14, "color": PALETTE["text_primary"]}}
    fig.update_layout(**layout_kwargs)
    return fig
