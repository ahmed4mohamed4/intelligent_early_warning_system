import streamlit as st


PAGES = ["Overview", "Patient Analysis", "Model Information", "About Project"]


def render_sidebar(report: dict, feature_count: int) -> str:
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-mark">✳</div><div><b>Emergency AI</b><small>Clinical intelligence</small></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="nav-label">WORKSPACE</div>', unsafe_allow_html=True)
        current = st.session_state.get("page", "Overview")
        for page, icon in zip(PAGES, ["⌂", "＋", "◈", "ⓘ"]):
            if st.button(f"{icon}   {page}", key=f"nav_{page}", use_container_width=True,
                         type="primary" if current == page else "secondary"):
                st.session_state.page = page
                st.rerun()
        st.markdown('<div class="sidebar-spacer"></div>', unsafe_allow_html=True)
        st.markdown('<div class="model-status"><span class="status-dot"></span><div><b>Model operational</b><small>XGBoost · binary classifier</small></div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="sidebar-foot">MODEL 01 <span>·</span> {feature_count} FEATURES<br><small>Research build · v1.0</small></div>', unsafe_allow_html=True)
    return st.session_state.get("page", "Overview")
