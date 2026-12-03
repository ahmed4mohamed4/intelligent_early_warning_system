from __future__ import annotations

import io
import re
from typing import Any

import pandas as pd
import streamlit as st


def label_for(name: str) -> str:
    name = re.sub(r"__encoded$", "", name)
    name = re.sub(r"^chart_", "", name)
    name = re.sub(r"^lab_", "", name)
    name = re.sub(r"^in_", "", name)
    name = re.sub(r"^out_", "", name)
    name = re.sub(r"^proc_", "", name)
    return name.replace("_", " ").replace("mean", "hourly mean").replace("measured", "measured flag").replace("active", "active flag").title()


def feature_group(name: str) -> str:
    if name.startswith("chart_") and not name.endswith("_measured"):
        return "Vital Signs & Clinical Measurements"
    if name.startswith("lab_") and not name.endswith("_measured"):
        return "Laboratory Measurements"
    if name.endswith("_measured"):
        return "Measurement Availability Flags"
    if name.startswith(("in_", "out_", "proc_")):
        return "Medication, Intake & Procedures"
    if name.endswith("__encoded") or name in {"age", "hours_hosp_to_icu", "icu_stay_number"}:
        return "Patient & Admission Information"
    return "Other Clinical Features"


# Features whose training pipeline carried the last observation forward within a stay.
# When entering one row manually, users supply its current value or latest prior value.
FORWARD_FILLED = {
    "chart_pain_level_response_mean", "chart_self_adl_mean", "chart_inspired_o2_fraction_mean",
    "chart_activity_mobility_jh_hlm_mean", "chart_pressure_ulcer_present_mean",
    "chart_20_gauge_placed_in_the_field_mean", "chart_home_tf_mean", "chart_o2_flow_mean",
    "chart_lactic_acid_mean", "chart_20_gauge_placed_in_outside_facility_mean",
    "chart_20_gauge_dressing_occlusive_mean", "chart_glucose_finger_stick_range_70_100_mean",
    "chart_admission_weight_lbs_mean", "chart_insulin_pump_mean",
    "chart_intravenous_iv_access_prior_to_admission_mean", "chart_strength_l_leg_mean",
    "chart_strength_r_leg_mean", "chart_strength_l_arm_mean", "chart_strength_r_arm_mean",
    "chart_pain_level_mean", "chart_st_segment_monitoring_on_mean",
    "chart_goal_richmond_ras_scale_mean", "chart_inr_mean", "chart_richmond_ras_scale_mean",
    "chart_non_invasive_blood_pressure_diastolic_mean",
    "chart_non_invasive_blood_pressure_systolic_mean", "chart_non_invasive_blood_pressure_mean_mean",
    "chart_history_of_falling_within_3_mnths_mean", "chart_mental_status_mean",
    "chart_secondary_diagnosis_mean", "chart_ambulatory_aid_mean", "chart_iv_saline_lock_mean",
    "chart_gait_transferring_mean", "chart_temperature_fahrenheit_mean",
    "chart_braden_friction_shear_mean", "chart_braden_nutrition_mean", "chart_braden_activity_mean",
    "chart_braden_mobility_mean", "chart_braden_moisture_mean", "chart_braden_sensory_perception_mean",
    "chart_parameters_checked_mean", "chart_gcs_motor_response_mean",
    "chart_gcs_verbal_response_mean", "chart_gcs_eye_opening_mean", "chart_respiratory_rate_mean",
    "chart_o2_saturation_pulseoxymetry_mean", "chart_heart_rate_mean",
}


def blank_template(features: list[str]) -> bytes:
    return pd.DataFrame([{name: None for name in features}]).to_csv(index=False).encode("utf-8")


def render_inputs(features: list[str], encoders: dict[str, Any]) -> dict[str, Any] | None:
    st.markdown("### Patient input")
    st.caption("Enter one feature row for a single ICU stay and prediction time. These are the model's trained hourly aggregate fields.")
    up = st.file_uploader("Upload one-row CSV", type=["csv"], help="CSV headers must match the 421 model feature names exactly. Leave unavailable numeric fields blank to use the saved training median.")
    if up is not None:
        try:
            frame = pd.read_csv(up)
            if len(frame) != 1:
                st.error("Upload a CSV containing exactly one patient-time row.")
                return None
            missing = sorted(set(features) - set(frame.columns))
            extra = sorted(set(frame.columns) - set(features))
            if missing or extra:
                st.error(f"CSV headers must match exactly. Missing: {len(missing)}; unexpected: {len(extra)}.")
                if missing:
                    st.caption("Missing examples: " + ", ".join(missing[:8]))
                if extra:
                    st.caption("Unexpected examples: " + ", ".join(extra[:8]))
                return None
            row = frame[features].iloc[0].to_dict()
            for name, value in row.items():
                if pd.isna(value):
                    row[name] = None
            st.success("One row loaded. Review its inputs in the uploaded CSV before analysis.")
            if st.button("Analyze Patient", type="primary", use_container_width=True, key="analyze_uploaded"):
                return row
            return None
        except Exception as exc:
            st.error(f"Could not read input CSV: {exc}")
            return None

    st.download_button("Download blank one-row CSV template", blank_template(features),
                       "model_1_input_template.csv", "text/csv")
    cats = encoders["categorical"]["categorical"]
    values: dict[str, Any] = {}
    with st.form("patient_features"):
        groups: dict[str, list[str]] = {}
        for name in features:
            groups.setdefault(feature_group(name), []).append(name)
        for group, names in groups.items():
            with st.expander(f"{group} · {len(names)} fields", expanded=group == "Vital Signs & Clinical Measurements"):
                for name in names:
                    if name.endswith("__encoded"):
                        source = name[:-9]
                        item = cats[source]
                        options = sorted(item["mapping"].keys())
                        choices = ["— Select —", *options, "Other / unknown"]
                        selected = st.selectbox(label_for(name), choices, key=f"input_{name}")
                        values[name] = None if selected == "— Select —" else ("__USER_UNKNOWN__" if selected == "Other / unknown" else selected)
                    else:
                        temporal_help = " Enter the current value, or the latest earlier value from this same stay if no current measurement exists. Leave blank only if no current or earlier measurement exists; training then used its saved median fallback." if name in FORWARD_FILLED else ""
                        values[name] = st.number_input(label_for(name), value=None, step=1.0 if name.endswith(("_measured", "_active")) else 0.1,
                                                       key=f"input_{name}", help=f"Trained feature: {name}.{temporal_help}")
        submitted = st.form_submit_button("Analyze Patient", type="primary", use_container_width=True)
    if submitted:
        return values
    return None
