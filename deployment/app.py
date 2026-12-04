from __future__ import annotations
from datetime import datetime
import pandas as pd
import streamlit as st
from components.patient_input import label_for, render_inputs
from components.sidebar import render_sidebar
from components.visualizations import render_probability
from config import HORIZON_HOURS
from model_loader import ArtifactError, load_artifacts
from prediction import predict
from preprocessing import InputValidationError, transform_row

st.set_page_config(page_title="Emergency AI | Clinical Intelligence", page_icon="✳", layout="wide", initial_sidebar_state="expanded")
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#080D18;--side:#0B1220;--surface:#111B2D;--elev:#172338;--line:#223149;--text:#F1F5F9;--muted:#94A3B8;--blue:#38BDF8;--teal:#2DD4BF;--red:#F87171;--yellow:#FBBF24;--green:#34D399}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--text)}.stApp{background:var(--bg);color:var(--text)}
[data-testid="stSidebar"]{background:var(--side);border-right:1px solid #172338}[data-testid="stSidebar"]>div:first-child{padding:1.35rem .95rem}.block-container{max-width:1480px;padding:1.4rem 2.7rem 4rem}
h1,h2,h3{font-family:'Manrope',sans-serif!important;color:var(--text)!important;letter-spacing:-.035em}h1{font-weight:700!important;font-size:2.15rem!important}h2{font-size:1.45rem!important}h3{font-size:1.1rem!important}p,[data-testid="stCaptionContainer"]{color:var(--muted)}
.brand{display:flex;align-items:center;gap:11px;padding:.35rem .45rem 1.6rem}.brand-mark{width:38px;height:38px;display:grid;place-items:center;background:linear-gradient(145deg,#123651,#0f2738);border:1px solid #1e5069;border-radius:12px;color:var(--blue);font-size:22px}.brand b{display:block;font:700 15px Manrope;color:var(--text)}.brand small{display:block;color:#74859d;font-size:11px;margin-top:2px}.nav-label,.section-kicker{font-size:10px;font-weight:700;letter-spacing:.13em;color:#70819a;margin:0 0 10px 7px}
[data-testid="stSidebar"] .stButton button{border:0;background:transparent;color:#9AABC0;text-align:left;font-size:13px;font-weight:500;padding:.65rem .8rem;border-radius:8px;transition:all .16s ease}[data-testid="stSidebar"] .stButton button:hover{background:#111B2D;color:#F1F5F9;transform:translateX(2px)}[data-testid="stSidebar"] .stButton button[kind="primary"]{background:#13253a;color:#EAF8FF;box-shadow:inset 2px 0 #38BDF8}
.sidebar-spacer{height:28vh}.model-status{display:flex;align-items:center;gap:10px;background:#0f1b2c;border:1px solid #1d2b40;border-radius:9px;padding:11px 10px;margin:10px 2px}.model-status b{font-size:12px;color:#dce8f6}.model-status small{display:block;font-size:10px;color:#7f91a9;margin-top:3px}.status-dot{width:7px;height:7px;background:var(--green);box-shadow:0 0 10px #34D39966;border-radius:50%}.sidebar-foot{font-size:9px;letter-spacing:.09em;color:#718199;padding:13px 5px}.sidebar-foot span{color:#42536a}.sidebar-foot small{display:inline-block;margin-top:7px;font-size:10px;letter-spacing:0;color:#65758b}
.topline{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #172338;padding:0 0 14px;margin:0 0 26px;color:#70819a;font-size:12px}.topline strong{color:#bcc9d9;font-weight:500}.top-right{display:flex;align-items:center;gap:9px}.pill{border:1px solid #234034;color:#77d9ae;background:#10221f;padding:5px 9px;border-radius:20px;font-size:10px}.page-intro{margin-bottom:22px}.page-intro p{margin:.25rem 0 0;max-width:700px;font-size:14px;line-height:1.6}
.hero{position:relative;overflow:hidden;background:linear-gradient(112deg,#101b2c 0%,#11263a 62%,#102a37 100%);border:1px solid #1e344a;border-radius:14px;padding:36px 40px;margin-bottom:18px;min-height:245px}.hero:after{content:"";position:absolute;width:300px;height:300px;right:-95px;top:-150px;background:radial-gradient(circle,#38BDF81a,transparent 68%);pointer-events:none}.hero-label{font-size:10px;letter-spacing:.16em;color:#68c9ea;font-weight:700}.hero h1{max-width:730px;line-height:1.13;margin:12px 0;font-size:2.45rem!important}.hero p{max-width:650px;line-height:1.65;margin:0 0 22px;color:#a6b6c9}.card{background:var(--surface);border:1px solid #1d2b40;border-radius:11px;padding:18px 19px;height:100%}.metric-label{font-size:11px;color:#8fa0b6}.metric-value{font:700 20px Manrope;color:#edf4fc;margin:8px 0 4px}.metric-note{font-size:11px;color:#6f8199}.metric-accent{width:24px;height:2px;background:var(--blue);margin-bottom:15px;border-radius:2px}.info-panel{background:#101a2a;border:1px solid #1d2b40;border-radius:11px;padding:19px 21px;line-height:1.6;color:#a8b6c8;font-size:13px}.info-panel strong{color:#eaf2fa}.result-card{background:linear-gradient(145deg,#142237,#101a2b);border:1px solid #283b53;border-radius:12px;padding:22px}.result-state{font:700 27px Manrope;margin:8px 0 5px;letter-spacing:-.03em}.result-meta{color:#91a2b8;font-size:12px}.disclaimer{background:#211d17;border:1px solid #4b3a21;border-radius:9px;padding:14px 16px;color:#dec88f;font-size:12px;line-height:1.6;margin-top:25px}.disclaimer b{color:#f3d58e}
div[data-testid="stForm"]{background:#0d1625;border:1px solid #1d2b40;border-radius:11px;padding:17px}.stButton button[kind="primary"],.stFormSubmitButton button[kind="primary"]{background:var(--blue);color:#06111c;border:0;font-weight:700;border-radius:7px;transition:filter .15s,transform .15s}.stButton button[kind="primary"]:hover,.stFormSubmitButton button[kind="primary"]:hover{filter:brightness(1.08);transform:translateY(-1px)}.stButton button[kind="secondary"]{background:#111b2d;border:1px solid #26364d;color:#d9e5f2;border-radius:7px}.stButton button[kind="secondary"]:hover{border-color:#38BDF8;color:white}div[data-testid="stExpander"]{background:#0d1625;border:1px solid #1e2b3d;border-radius:8px}div[data-testid="stExpander"] summary{color:#d9e4f0;font-size:13px}input,textarea{background:#0a1220!important}[data-baseweb="select"]>div{background:#0a1220;border-color:#27364b}[data-testid="stNumberInput"] button{background:#172338;color:#dce8f6}[data-testid="stDataFrame"]{border:1px solid #25344a;border-radius:8px;overflow:hidden}
@media(max-width:800px){.block-container{padding:1rem 1rem 3rem}.hero{padding:25px 22px;min-height:auto}.hero h1{font-size:1.8rem!important}.topline{font-size:10px}.sidebar-spacer{height:5vh}}
</style>''', unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_artifacts(): return load_artifacts()

def header(page: str, description: str) -> None:
    now=datetime.now().astimezone().strftime("%b %d, %Y · %H:%M %Z")
    st.markdown(f'<div class="topline"><div>Emergency AI <span style="color:#40536c"> / </span> <strong>{page}</strong></div><div class="top-right"><span class="pill">● Model ready</span><span>{now}</span></div></div><div class="page-intro"><h1>{page}</h1><p>{description}</p></div>',unsafe_allow_html=True)

try: artifacts=get_artifacts()
except ArtifactError as exc: st.error(str(exc)); st.stop()
page=render_sidebar(artifacts["report"],len(artifacts["features"]))

if page=="Overview":
    now=datetime.now().astimezone().strftime("%b %d, %Y · %H:%M %Z")
    st.markdown(f'<div class="topline"><div>Emergency AI <span style="color:#40536c"> / </span> <strong>Overview</strong></div><div class="top-right"><span class="pill">● Model ready</span><span>{now}</span></div></div><section class="hero"><div class="hero-label">CLINICAL DECISION SUPPORT · MODEL 01</div><h1>Earlier signal.<br>More informed decisions.</h1><p>AI-assisted deterioration prediction for ICU care. Review a patient feature snapshot and estimate the model output probability over the next {HORIZON_HOURS} hours.</p></section>',unsafe_allow_html=True)
    a,b=st.columns([1,1.5]);
    with a:
        if st.button("＋  Start patient analysis",type="primary",use_container_width=True): st.session_state.page="Patient Analysis";st.rerun()
    with b: st.markdown('<div style="padding:10px 4px;color:#8193aa;font-size:12px">Research build · Model 1</div>',unsafe_allow_html=True)
    metrics=[("MODEL TYPE","XGBoost","Binary classifier"),("PREDICTION HORIZON",f"{HORIZON_HOURS} hours","Next ICU window"),("INPUT FEATURES",str(len(artifacts["features"])),"Trained feature columns"),("MODEL STATUS","Ready","Artifacts loaded")]
    cols=st.columns(4,gap="medium")
    for col,(label,value,note) in zip(cols,metrics):
        with col: st.markdown(f'<div class="card"><div class="metric-accent"></div><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',unsafe_allow_html=True)
    st.write("");left,right=st.columns([1.15,.85],gap="large")
    with left: st.markdown('### Designed for an earlier signal\n<div class="info-panel">The system estimates whether an ICU feature row is associated with a deterioration label in the following six-hour horizon. Its output supports research and educational review; it is not a diagnosis or a substitute for clinical judgment.</div>',unsafe_allow_html=True)
    with right: st.markdown(f'### Model at a glance\n<div class="info-panel"><strong>Algorithm</strong> &nbsp; XGBoost binary classifier<br><strong>Input schema</strong> &nbsp; {len(artifacts["features"])} trained columns<br><strong>Classification cutoff</strong> &nbsp; 0.50<br><strong>Probability</strong> &nbsp; Model output; calibration is not established</div>',unsafe_allow_html=True)
elif page=="Patient Analysis":
    header(page,"Build a patient-time snapshot, then review the model output and preprocessing audit.")
    left,right=st.columns([1.2,.8],gap="large")
    with left: values=render_inputs(artifacts["features"],artifacts["encoders"])
    with right:
        st.markdown('<div class="section-kicker">MODEL CONTEXT</div>',unsafe_allow_html=True);st.markdown(f'### Before you analyze\n<div class="info-panel"><strong>Prediction window</strong><br>Next {HORIZON_HOURS} hours<br><br><strong>Output</strong><br>Model probability and default class at saved 0.50 cutoff.<br><br><strong>Missing numeric fields</strong><br>Filled using saved training medians; outliers follow saved preprocessing limits.<br><br><strong>Feature order</strong><br>Validated against all {len(artifacts["features"])} trained columns before inference.</div>',unsafe_allow_html=True)
    if values is not None:
        try:
            with st.spinner("Running the trained model…"):
                scaled,audit=transform_row(values,artifacts);result=predict(scaled,artifacts)
            st.markdown('<div class="section-kicker" style="margin-top:30px">ANALYSIS OUTPUT</div>',unsafe_allow_html=True);st.markdown("### Patient assessment")
            result_col,chart_col=st.columns([.8,1.2],gap="large");positive=result["prediction"]==1
            with result_col:
                title="Deterioration classification" if positive else "No deterioration classification";color="#F87171" if positive else "#34D399"
                st.markdown(f'<div class="result-card"><div class="metric-label">MODEL CLASSIFICATION · NEXT {HORIZON_HOURS} HOURS</div><div class="result-state" style="color:{color}">{title}</div><div class="result-meta">Default model cutoff · {result["threshold"]:.2f}</div><div style="margin-top:19px;border-top:1px solid #2a3b51;padding-top:13px" class="result-meta">Generated {datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")}</div></div>',unsafe_allow_html=True);st.caption("Model output only. Not a diagnosis or definitive clinical assessment.")
            with chart_col: st.markdown('<div class="card">',unsafe_allow_html=True);render_probability(result["probability"]);st.markdown('</div>',unsafe_allow_html=True)
            with st.expander("Input & preprocessing audit"):
                supplied={n:v for n,v in values.items() if v is not None and v!="__USER_UNKNOWN__"}
                m1,m2,m3=st.columns(3);m1.metric("Patient-entered",len(supplied));m2.metric("Median-imputed",len(audit["imputed_features"]));m3.metric("Clipped",len(audit["clipped_features"]))
                st.caption(f"All {len(artifacts['features'])} features passed in trained order. Numeric inputs missing from the snapshot use saved training medians.")
                if supplied: st.dataframe(pd.DataFrame([{"Feature":label_for(n),"Model field":n,"Entered value":v} for n,v in supplied.items()]),hide_index=True,use_container_width=True,height=300)
                if audit["imputed_features"]: st.caption("Imputed fields: "+", ".join(label_for(n) for n in audit["imputed_features"][:24])+(" …" if len(audit["imputed_features"])>24 else ""))
                if audit["clipped_features"]: st.caption("Clipped fields: "+", ".join(label_for(n) for n in audit["clipped_features"][:24])+(" …" if len(audit["clipped_features"])>24 else ""))
        except InputValidationError as exc: st.error(f"Input could not be analyzed: {exc}")
elif page=="Model Information":
    header(page,"Verified details about the loaded model and its fitted input pipeline.")
    cols=st.columns(3)
    for col,label,value,note in zip(cols,["ALGORITHM","FEATURE SCHEMA","HORIZON"],["XGBoost",str(len(artifacts["features"])),f"{HORIZON_HOURS} hours"],["Binary classification","Trained input columns","Prediction label window"]):
        with col: st.markdown(f'<div class="card"><div class="metric-accent"></div><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',unsafe_allow_html=True)
    st.write("");st.markdown('### Inference pipeline\n<div class="info-panel">Input row → fitted categorical encoders and saved numeric medians → saved outlier handling → fitted scaler → existing XGBoost booster.<br><br>The application validates feature count and trained order before prediction. The model probability is shown as returned by the booster; calibrated clinical risk has not been established.</div>',unsafe_allow_html=True)
    with st.expander("Trained feature schema"):
        st.caption("Full schema used for CSV template validation and inference ordering.");st.dataframe(pd.DataFrame({"Position":range(1,len(artifacts["features"])+1),"Model field":artifacts["features"]}),hide_index=True,use_container_width=True,height=500)
else:
    header(page,"Purpose, scope, and responsible use of Emergency AI.")
    st.markdown('### AI Emergency Decision Support System\n<div class="info-panel">Emergency AI is a research and educational interface for an ICU deterioration prediction model. It applies the existing trained Model 1 artifacts to a single patient-time feature row and presents the model class and probability for the next six-hour horizon.</div>\n### Scope & limitations\n<div class="info-panel">This application does not diagnose, recommend treatment, or replace clinical judgment or established hospital protocols. A displayed probability is a model output and should not be interpreted as a calibrated clinical risk. The guided workflow leaves unentered numeric fields missing for the saved preprocessing pipeline to handle.</div>\n<div class="disclaimer"><b>Research and educational use only</b><br>Predictions are not medical diagnoses and must not replace clinical judgment or established hospital protocols.</div>',unsafe_allow_html=True)
