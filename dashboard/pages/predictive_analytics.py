"""Page 3: Model Evaluation, Explainability & Interactive Prototype Predictor."""

from __future__ import annotations

import pandas as pd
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

st.title("Predictive Analytics & Failure Risk Scorer")
st.markdown(
    "<div class='fg-subtitle'>Untouched held-out test-set evaluation metrics, imbalance diagnostics, permutation importance, and live prototype inference.</div>",
    unsafe_allow_html=True,
)

service, _url, db_error = get_dashboard_service()
if db_error or service is None:
    st.error(db_error or "Database service unavailable.")
    st.stop()

kpis = service.get_overview_kpis()
render_prototype_banner(has_simulated_data=kpis["has_simulated_data"])

eval_report = service.get_evaluation_report()
if eval_report is None:
    render_empty_state(
        "Model evaluation report not found",
        "python -m src.ml.train\npython -m src.ml.evaluate",
    )
    st.stop()

sel = eval_report["selected_model"]
tm = sel["test_metrics_at_tuned_threshold"]
cm = sel["confusion_matrix"]

st.caption(
    f"**Selected Model:** `{sel['model_version']}` (`{sel['algorithm']}`) &nbsp;|&nbsp; "
    f"**Test Set:** {eval_report['test_count']:,} rows ({eval_report['test_positive_count']} failures) &nbsp;|&nbsp; "
    f"**Decision Threshold (validation-tuned):** `{sel['decision_threshold']:.2f}`"
)

# Metric cards
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    render_kpi_card("PR-AUC (AP)", f"{tm['pr_auc']:.4f}", "Primary imbalanced metric", "cyan")
with c2:
    render_kpi_card("ROC-AUC", f"{tm['roc_auc']:.4f}", "Ranking separability", "teal")
with c3:
    render_kpi_card("Recall", f"{tm['recall']:.4f}", f"{cm['tp']}/{cm['tp'] + cm['fn']} failures caught", "amber")
with c4:
    fp_label = "1 false alarm" if cm["fp"] == 1 else f"{cm['fp']} false alarms"
    render_kpi_card("Precision", f"{tm['precision']:.4f}", fp_label, "cyan")
with c5:
    render_kpi_card("F2-Score", f"{tm.get('f2', 0.0):.4f}", f"F1 = {tm['f1']:.4f}", "teal")

# Charts row 1: Confusion matrix + PR Curve
left, right = st.columns([1.0, 1.35])
with left:
    render_section_header("Confusion Matrix (Held-Out Test Set)")
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Pred: No Failure", "Pred: Failure"],
            y=["Actual: No Failure", "Actual: Failure"],
            text=[[f"TN<br>{cm['tn']:,}", f"FP<br>{cm['fp']:,}"], [f"FN<br>{cm['fn']:,}", f"TP<br>{cm['tp']:,}"]],
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale=[[0, "#0F172A"], [0.5, "#0369A1"], [1.0, "#38BDF8"]],
            showscale=False,
        )
    )
    fig_cm.update_yaxes(autorange="reversed")
    apply_plotly_theme(fig_cm, height=340)
    st.plotly_chart(fig_cm, use_container_width=True)

with right:
    render_section_header("Precision-Recall Curves (Test Set)")
    fig_pr = go.Figure()
    for name, curve in eval_report.get("pr_curve_points", {}).items():
        fig_pr.add_trace(
            go.Scatter(
                x=curve["recall"],
                y=curve["precision"],
                mode="lines",
                name=f"{name} (AP={curve['ap']:.3f})",
                line={"width": 2.4 if name == sel["model_name"] else 1.5},
            )
        )
    fig_pr.add_hline(
        y=eval_report["test_positive_rate"],
        line_dash="dash",
        line_color=PALETTE["accent_slate"],
        annotation_text=f"Baseline ({eval_report['test_positive_rate']:.3f})",
        annotation_position="top left",
    )
    fig_pr.update_xaxes(title_text="Recall")
    fig_pr.update_yaxes(title_text="Precision")
    apply_plotly_theme(fig_pr, height=340)
    st.plotly_chart(fig_pr, use_container_width=True)

# Charts row 2: Feature Importance + Prediction Distribution
left2, right2 = st.columns([1.2, 1.0])
with left2:
    render_section_header("Permutation Feature Importance (Non-Causal)")
    imp_df = pd.DataFrame(eval_report.get("feature_importance", [])).head(12)
    if not imp_df.empty:
        imp_df = imp_df.iloc[::-1]
        fig_imp = go.Figure(
            data=[
                go.Bar(
                    x=imp_df["importance_mean"],
                    y=imp_df["feature"],
                    orientation="h",
                    error_x={"type": "data", "array": imp_df["importance_std"]},
                    marker_color=PALETTE["accent_cyan"],
                )
            ]
        )
        fig_imp.update_xaxes(title_text="Mean PR-AUC Drop When Permuted")
        apply_plotly_theme(fig_imp, height=360)
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption("Feature importance reflects predictive contribution in this model, NOT proof of physical causality.")

with right2:
    render_section_header("Predicted Score Distribution (All DB Observations)")
    obs_df = service.get_enriched_observations_df()
    scored_df = obs_df.loc[obs_df["failure_probability"].notna()].copy()
    if scored_df.empty:
        st.info("No stored database predictions found yet.")
    else:
        fig_pdist = px.histogram(
            scored_df,
            x="failure_probability",
            color="risk_category",
            nbins=30,
            color_discrete_map={
                "Low Risk": PALETTE["accent_teal"],
                "Medium Risk": PALETTE["accent_amber"],
                "High Risk": PALETTE["accent_red"],
            },
            labels={"failure_probability": "Model Failure Risk Score"},
        )
        fig_pdist.add_vline(
            x=sel["decision_threshold"],
            line_dash="dash",
            line_color=PALETTE["accent_red"],
            annotation_text=f"Threshold {sel['decision_threshold']:.2f}",
            annotation_position="top right",
        )
        apply_plotly_theme(fig_pdist, height=360)
        st.plotly_chart(fig_pdist, use_container_width=True)

# Candidate Model Comparison Table
render_section_header("Candidate Model Comparison (Held-Out Test Set)")
comp_rows = []
for name, info in eval_report.get("candidate_test_comparison", {}).items():
    m = info["test_metrics"]
    comp_rows.append(
        {
            "Model": name,
            "Selected": name == sel["model_name"],
            "Threshold": m["threshold"],
            "Accuracy": m["accuracy"],
            "Balanced Acc": m["balanced_accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1": m["f1"],
            "F2": m.get("f2", 0.0),
            "ROC-AUC": m["roc_auc"],
            "PR-AUC": m["pr_auc"],
        }
    )
st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

# Interactive Prototype Predictor
render_section_header("Interactive Failure Risk Predictor (Educational Prototype)")
st.caption(
    "Enter sensor measurements below to run real-time inference through the saved Joblib pipeline "
    "(identical preprocessing and validation rules as batch scoring). Results are **uncalibrated prototype scores**."
)

with st.form("live_predictor_form"):
    p1, p2, p3 = st.columns(3)
    with p1:
        inp_type = st.selectbox("Product Type", options=["L", "M", "H"], index=0)
        inp_air = st.number_input("Air Temperature [K]", min_value=200.0, max_value=500.0, value=300.5, step=0.1)
    with p2:
        inp_proc = st.number_input("Process Temperature [K]", min_value=200.0, max_value=600.0, value=310.2, step=0.1)
        inp_rpm = st.number_input("Rotational Speed [rpm]", min_value=0.0, max_value=10000.0, value=1420.0, step=10.0)
    with p3:
        inp_torque = st.number_input("Torque [Nm]", min_value=0.0, max_value=500.0, value=48.0, step=0.5)
        inp_wear = st.number_input("Tool Wear [min]", min_value=0.0, max_value=1000.0, value=185.0, step=1.0)

    submitted = st.form_submit_button("Generate Prototype Prediction", type="primary")

if submitted:
    payload = {
        "product_type": inp_type,
        "air_temperature_k": inp_air,
        "process_temperature_k": inp_proc,
        "rotational_speed_rpm": inp_rpm,
        "torque_nm": inp_torque,
        "tool_wear_min": inp_wear,
    }
    try:
        result = service.predict_single_observation(payload)
        rc1, rc2, rc3, rc4 = st.columns([1.0, 1.0, 1.0, 1.25])
        with rc1:
            accent = "red" if result.risk_category == "High Risk" else ("amber" if result.risk_category == "Medium Risk" else "teal")
            render_kpi_card("Risk Category", result.risk_category, "Uncalibrated prototype tier", accent)
        with rc2:
            render_kpi_card("Model Risk Score", f"{result.failure_probability:.4f}", f"Threshold: {result.decision_threshold:.2f}", "cyan")
        with rc3:
            render_kpi_card("Predicted Class", "Failure (1)" if result.predicted_failure == 1 else "No Failure (0)", "Binary decision output", "amber" if result.predicted_failure == 1 else "teal")
        with rc4:
            render_kpi_card("Model Version", result.model_version.split("_20")[0], result.model_version[-16:], "slate")
        st.caption(f"{result.disclaimer}")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
