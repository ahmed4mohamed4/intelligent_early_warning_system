import streamlit as st


def render_sidebar(report: dict, feature_count: int) -> None:
    with st.sidebar:
        st.markdown("## Model 1")
        st.caption("XGBoost · binary classifier")
        st.divider()
        st.markdown("**Prediction horizon**")
        st.write("Next 6 hours")
        st.markdown("**Model inputs**")
        st.write(f"{feature_count} trained features")
        st.markdown("**Training cohort**")
        st.write(f"{report.get('splits', {}).get('train', {}).get('rows', 0):,} training rows")
        st.divider()
        st.caption("Research and educational use only. Use clinical judgment and established protocols.")
