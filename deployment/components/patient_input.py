from __future__ import annotations

import re
from typing import Any

import pandas as pd
import streamlit as st


def label_for(name: str) -> str:
    name = re.sub(r"__encoded$", "", name)
    name = re.sub(r"^(chart|lab|in|out|proc)_", "", name)
    return name.replace("_", " ").replace("mean", "hourly mean").replace("measured", "measured flag").replace("active", "active flag").title()


def blank_template(features: list[str]) -> bytes:
    return pd.DataFrame([{name: None for name in features}]).to_csv(index=False).encode("utf-8")


# Compact manual workflow. Other trained columns are intentionally left blank and
# receive the saved training median in the existing preprocessing pipeline.
FOCUS_FEATURES = [
    "chart_heart_rate_mean", "chart_non_invasive_blood_pressure_systolic_mean",
    "chart_non_invasive_blood_pressure_diastolic_mean", "chart_respiratory_rate_mean",
    "chart_o2_saturation_pulseoxymetry_mean", "chart_temperature_fahrenheit_mean",
    "chart_gcs_eye_opening_mean", "chart_gcs_verbal_response_mean", "chart_gcs_motor_response_mean",
    "lab_lactic_acid_mean", "lab_creatinine_mean", "lab_glucose_mean", "lab_hemoglobin_mean",
    "lab_white_blood_cells_mean", "lab_platelet_count_mean", "lab_sodium_mean", "lab_potassium_mean",
    "lab_bicarbonate_mean", "lab_urea_nitrogen_mean", "out_foley_ml", "age", "hours_hosp_to_icu",
]


def render_inputs(features: list[str], encoders: dict[str, Any]) -> dict[str, Any] | None:
    st.markdown('<div class="section-kicker">PATIENT WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown("### Enter patient snapshot")
    st.caption("Add the latest available measurements for one ICU stay. Leave unavailable values blank; the saved training medians will be used for omitted numeric features.")
    upload_tab, manual_tab = st.tabs(["Upload feature row", "Guided entry"])
    with upload_tab:
        up = st.file_uploader("One-row model input CSV", type=["csv"], help="Headers must match all 421 trained feature names exactly.")
        st.download_button("Download CSV template", blank_template(features), "model_1_input_template.csv", "text/csv")
        if up is not None:
            try:
                frame = pd.read_csv(up)
                if len(frame) != 1:
                    st.error("Upload exactly one patient-time row.")
                else:
                    missing, extra = sorted(set(features) - set(frame.columns)), sorted(set(frame.columns) - set(features))
                    if missing or extra:
                        st.error(f"Headers must match the trained feature list. Missing: {len(missing)} · unexpected: {len(extra)}.")
                    elif st.button("Analyze uploaded row", type="primary", use_container_width=True):
                        row = frame[features].iloc[0].to_dict()
                        return {name: None if pd.isna(value) else value for name, value in row.items()}
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
    with manual_tab:
        st.info("Guided entry asks for a focused set of vitals, labs, and context fields. The remaining model inputs use saved training medians. For a complete 421-feature row, use CSV upload.")
        cats = encoders["categorical"]["categorical"]
        allowed = set(features)
        available = [n for n in FOCUS_FEATURES if n in allowed]
        groups = {
            "Vital signs & neurological status": [n for n in available if n.startswith("chart_")],
            "Laboratory measurements": [n for n in available if n.startswith("lab_")],
            "Patient & admission context": [n for n in available if n in {"age", "hours_hosp_to_icu"}],
            "Admission categories": [n for n in features if n.endswith("__encoded")],
        }
        values = {name: None for name in features}
        with st.form("guided_patient_entry"):
            for group, names in groups.items():
                with st.expander(f"{group} · {len(names)} fields", expanded=group == "Vital signs & neurological status"):
                    columns = st.columns(2)
                    for idx, name in enumerate(names):
                        with columns[idx % 2]:
                            if name.endswith("__encoded"):
                                source = name[:-9]
                                options = sorted(cats[source]["mapping"].keys())
                                choice = st.selectbox(label_for(name), ["Use model fallback", *options], key=f"guided_{name}")
                                values[name] = "__USER_UNKNOWN__" if choice == "Use model fallback" else choice
                            else:
                                unit = "°F" if "temperature" in name else ("years" if name == "age" else ("hours" if name == "hours_hosp_to_icu" else ""))
                                step = 1.0 if name in {"age", "hours_hosp_to_icu"} else 0.1
                                values[name] = st.number_input(f"{label_for(name)}{f' ({unit})' if unit else ''}", value=None, step=step, key=f"guided_{name}", help=f"Trained field: {name}. For carried-forward features, enter the current or latest earlier value from the same stay.")
            submitted = st.form_submit_button("Run patient analysis", type="primary", use_container_width=True)
        if submitted:
            return values
    return None
