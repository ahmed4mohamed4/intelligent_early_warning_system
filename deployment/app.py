from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from components.patient_input import label_for, render_inputs
from components.sidebar import render_sidebar
from components.visualizations import render_probability
from config import PREDICTION_THRESHOLD
from model_loader import ArtifactError, load_artifacts
from prediction import predict
from preprocessing import InputValidationError, transform_row


st.set_page_config(page_title="Model 1 | ICU Deterioration", page_icon="＋", layout="wide")
st.markdown("""
<style>
.stApp {background:#0B1120;color:#F8FAFC}
[data-testid="stSidebar"] {background:#111827;border-right:1px solid #263449}
.block-container {max-width:1440px;padding-top:2rem;padding-bottom:3rem}
.hero {background:linear-gradient(110deg,#111827,#17263a);border:1px solid #263449;border-radius:18px;padding:1.5rem 1.8rem;margin-bottom:1.25rem}
.hero h1 {color:#F8FAFC;font-size:2rem;margin:0 0 .35rem 0}
.hero p {color:#94A3B8;margin:0}
.card {background:#1E293B;border:1px solid #334155;border-radius:14px;padding:1.1rem 1.25rem;height:100%}
.muted {color:#94A3B8;font-size:.9rem}
.disclaimer {background:#291d12;border:1px solid #754b18;border-radius:10px;padding:1rem;color:#FDE68A;margin-top:1.5rem}
div[data-testid="stForm"] {border:1px solid #334155;border-radius:14px;padding:1rem;background:#111827}
div[data-testid="stExpander"] {border:1px solid #263449;border-radius:10px}
</style>
<div class="hero"><h1>AI Emergency Decision Support System</h1>
<p>ICU Patient Deterioration Prediction &nbsp;·&nbsp; Model 1 — XGBoost &nbsp;·&nbsp; Prediction horizon: 6 hours</p></div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading trained Model 1 artifacts…")
def get_artifacts():
    return load_artifacts()


try:
    artifacts = get_artifacts()
except ArtifactError as exc:
    st.error(str(exc))
    st.stop()

render_sidebar(artifacts["report"], len(artifacts["features"]))
st.markdown("""
<div class="card"><b>Clinical decision support</b><div class="muted" style="margin-top:.35rem">
This model estimates the probability of a deterioration label within the next six hours from an ICU hourly feature row.</div></div>
""", unsafe_allow_html=True)
st.write("")

left, right = st.columns([1.25, 0.75], gap="large")
with left:
    values = render_inputs(artifacts["features"], artifacts["encoders"])
with right:
    st.markdown("### Model information")
    st.markdown("<div class='card'><b>Target</b><div class='muted'>OR of new hypotension, vasopressor, ventilation, or AKI events in the next 6 hours; training rows were restricted to valid horizons.</div><br><b>Decision threshold</b><div class='muted'>0.50 from the Model 1 notebook. This is the default classification cutoff, not a clinically validated risk threshold.</div><br><b>Interpretation</b><div class='muted'>Probability is the model output and has not been established as a calibrated clinical risk.</div></div>", unsafe_allow_html=True)

if values is not None:
    try:
        scaled, audit = transform_row(values, artifacts)
        result = predict(scaled, artifacts)
        st.divider()
        st.markdown("## Analysis result")
        result_col, chart_col = st.columns([0.9, 1.1])
        positive = result["prediction"] == 1
        with result_col:
            title = "Deterioration" if positive else "No Deterioration"
            color = "#EF4444" if positive else "#22C55E"
            st.markdown(f"<div class='card'><div class='muted'>Model classification · next 6 hours</div><h2 style='color:{color};margin:.35rem 0'>{title}</h2><div class='muted'>Default threshold: {PREDICTION_THRESHOLD:.2f}</div></div>", unsafe_allow_html=True)
            st.caption("This is a model output, not a diagnosis or definitive clinical assessment.")
            st.caption("Prediction timestamp: " + datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"))
        with chart_col:
            render_probability(result["probability"])
        with st.expander("Input and preprocessing summary"):
            st.write(f"Input features: **{len(artifacts['features'])} / {len(artifacts['features'])}** in trained order")
            supplied = {name: value for name, value in values.items()
                        if value is not None and value != "__USER_UNKNOWN__"}
            st.write(f"Patient-entered values: **{len(supplied)}** · Median-imputed values: **{len(audit['imputed_features'])}**")
            if supplied:
                summary = pd.DataFrame(
                    [{"Feature": label_for(name), "Model field": name, "Entered value": value}
                     for name, value in supplied.items()]
                )
                st.dataframe(summary, hide_index=True, use_container_width=True, height=320)
            st.write(f"Numeric values imputed from saved training medians: **{len(audit['imputed_features'])}**")
            st.write(f"Numeric values clipped to saved training percentile limits: **{len(audit['clipped_features'])}**")
            if audit["imputed_features"]:
                st.caption("Imputed: " + ", ".join(label_for(n) for n in audit["imputed_features"][:20]) + (" …" if len(audit["imputed_features"]) > 20 else ""))
            if audit["clipped_features"]:
                st.caption("Clipped: " + ", ".join(label_for(n) for n in audit["clipped_features"][:20]) + (" …" if len(audit["clipped_features"]) > 20 else ""))
    except InputValidationError as exc:
        st.error(f"Input could not be analyzed: {exc}")

st.markdown("<div class='disclaimer'><b>Medical disclaimer</b><br>This application is an experimental AI-based clinical decision-support system developed for research and educational purposes. Predictions are not medical diagnoses and must not replace clinical judgment or established hospital protocols.</div>", unsafe_allow_html=True)
