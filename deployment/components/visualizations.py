import plotly.graph_objects as go
import streamlit as st


def render_probability(probability: float) -> None:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100,
        number={"suffix": "%", "font": {"color": "#F1F5F9", "size": 42, "family": "Inter, sans-serif"}},
        gauge={"axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": "#64748B", "tickfont": {"color": "#94A3B8", "size": 11}},
               "bar": {"color": "#F87171" if probability >= .5 else "#38BDF8", "thickness": .22},
               "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
               "steps": [{"range": [0, 100], "color": "#172338"}],
               "threshold": {"line": {"color": "#CBD5E1", "width": 2}, "thickness": .85, "value": 50}},
        title={"text": "Deterioration probability · next 6 hours", "font": {"color": "#94A3B8", "size": 13}},
    ))
    fig.update_layout(height=270, margin={"l": 32, "r": 32, "t": 50, "b": 12},
                      paper_bgcolor="rgba(0,0,0,0)", font={"color": "#CBD5E1", "family": "Inter, sans-serif"},
                      hoverlabel={"bgcolor": "#172338", "bordercolor": "#263449", "font": {"color": "#F1F5F9"}})
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
