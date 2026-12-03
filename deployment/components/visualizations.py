import plotly.graph_objects as go
import streamlit as st


def render_probability(probability: float) -> None:
    color = "#EF4444" if probability >= 0.5 else "#22C55E"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100,
        number={"suffix": "%", "font": {"color": "#F8FAFC", "size": 38}},
        gauge={"axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": "#94A3B8"},
                "bar": {"color": color}, "bgcolor": "#1E293B", "bordercolor": "#334155",
                "steps": [{"range": [0, 100], "color": "#111827"}],
                "threshold": {"line": {"color": "#F8FAFC", "width": 2}, "value": 50}},
        title={"text": "Model output probability", "font": {"color": "#CBD5E1", "size": 16}},
    ))
    fig.update_layout(height=280, margin={"l": 22, "r": 22, "t": 48, "b": 10},
                      paper_bgcolor="rgba(0,0,0,0)", font={"color": "#CBD5E1"})
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
