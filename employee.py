# ============================================================
#   AI Employee Performance Predictor — Neural Network
#   Developed by: ANUSHKA DALE
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Employee Performance Predictor | ANN",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@400;500;600;700&family=Fira+Code:wght@400;500&display=swap');

html, body, [class*="css"], [class*="st-"] {
    font-family: 'Rajdhani', sans-serif !important;
}

#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }

.stApp {
    background: linear-gradient(135deg, #050d1a 0%, #0a1628 25%, #0d1f0a 50%, #0a1628 75%, #050d1a 100%);
    background-size: 400% 400%;
    animation: gradShift 14s ease infinite;
    min-height: 100vh;
}

@keyframes gradShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background-image:
        linear-gradient(rgba(0,200,80,0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,200,80,0.04) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
}

.block-container {
    padding: 2rem 2.5rem !important;
    position: relative;
    z-index: 1;
}

[data-testid="metric-container"] {
    background: linear-gradient(135deg, rgba(0,200,80,0.1) 0%, rgba(0,180,255,0.06) 100%);
    border: 1px solid rgba(0,200,80,0.3);
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 0 20px rgba(0,200,80,0.12), inset 0 1px 0 rgba(255,255,255,0.04);
    position: relative;
    overflow: hidden;
}

[data-testid="metric-container"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00c850, #00b4ff, transparent);
}

[data-testid="metric-container"] label {
    font-family: 'Fira Code', monospace !important;
    font-size: 10px !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: rgba(0,200,80,0.85) !important;
}

[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Orbitron', monospace !important;
    font-size: 26px !important;
    font-weight: 700 !important;
    color: #ffffff !important;
    text-shadow: 0 0 20px rgba(0,200,80,0.5);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #040d08 0%, #071a10 50%, #040d08 100%) !important;
    border-right: 1px solid rgba(0,200,80,0.2);
    box-shadow: 4px 0 30px rgba(0,0,0,0.6);
}

[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] label {
    font-family: 'Fira Code', monospace !important;
    font-size: 12px !important;
    color: rgba(0,200,80,0.9) !important;
    letter-spacing: 0.5px;
}

.stButton > button {
    background: linear-gradient(135deg, #00c850 0%, #00b4ff 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 1px;
    padding: 12px 28px !important;
    width: 100% !important;
    text-transform: uppercase;
    box-shadow: 0 0 25px rgba(0,200,80,0.45), 0 0 50px rgba(0,180,255,0.2);
    transition: all 0.3s ease !important;
}

.stButton > button:hover {
    box-shadow: 0 0 45px rgba(0,200,80,0.75), 0 0 80px rgba(0,180,255,0.35) !important;
    transform: translateY(-2px);
}

/* ── Result Boxes ── */
.result-stay {
    background: linear-gradient(135deg, rgba(0,255,120,0.1) 0%, rgba(0,200,80,0.05) 100%);
    border: 1px solid rgba(0,255,120,0.4);
    border-radius: 16px; padding: 24px 28px; margin-top: 16px;
    box-shadow: 0 0 35px rgba(0,255,120,0.18);
    position: relative; overflow: hidden;
}
.result-stay::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, #00ff78, transparent);
}
.result-left {
    background: linear-gradient(135deg, rgba(255,60,60,0.1) 0%, rgba(200,0,50,0.05) 100%);
    border: 1px solid rgba(255,60,60,0.4);
    border-radius: 16px; padding: 24px 28px; margin-top: 16px;
    box-shadow: 0 0 35px rgba(255,60,60,0.18);
    position: relative; overflow: hidden;
}
.result-left::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, #ff3c3c, transparent);
}
.result-settle {
    background: linear-gradient(135deg, rgba(255,200,0,0.1) 0%, rgba(255,140,0,0.05) 100%);
    border: 1px solid rgba(255,200,0,0.4);
    border-radius: 16px; padding: 24px 28px; margin-top: 16px;
    box-shadow: 0 0 35px rgba(255,200,0,0.18);
    position: relative; overflow: hidden;
}
.result-settle::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, #ffc800, transparent);
}

.result-title {
    font-family: 'Orbitron', monospace !important;
    font-size: 20px; font-weight: 700; margin-bottom: 6px; letter-spacing: 1px;
}
.result-desc {
    font-family: 'Fira Code', monospace;
    font-size: 13px; margin-top: 4px; opacity: 0.85;
}
.section-title {
    font-family: 'Orbitron', monospace !important;
    font-size: 11px; font-weight: 700;
    color: rgba(0,200,80,0.9); text-transform: uppercase;
    letter-spacing: 3px; margin-bottom: 14px; margin-top: 8px;
    padding-bottom: 10px;
    border-bottom: 1px solid rgba(0,200,80,0.18);
    position: relative;
}
.section-title::after {
    content: ''; position: absolute; bottom: -1px; left: 0;
    width: 60px; height: 1px;
    background: linear-gradient(90deg, #00c850, transparent);
}

.page-header {
    display: flex; justify-content: space-between; align-items: flex-start;
    margin-bottom: 28px; padding-bottom: 24px;
    border-bottom: 1px solid rgba(0,200,80,0.18); position: relative;
}
.page-header::after {
    content: ''; position: absolute; bottom: -1px; left: 0;
    width: 220px; height: 1px;
    background: linear-gradient(90deg, #00c850, #00b4ff, transparent);
}
.page-title {
    font-family: 'Orbitron', monospace !important;
    font-size: 25px; font-weight: 900; color: #ffffff; line-height: 1.35;
    text-shadow: 0 0 30px rgba(0,200,80,0.55), 0 0 60px rgba(0,180,255,0.25);
    letter-spacing: 1px;
}
.page-subtitle {
    font-family: 'Fira Code', monospace;
    font-size: 12px; color: rgba(0,200,80,0.65);
    margin-top: 6px; letter-spacing: 1px;
}
.status-badge {
    background: linear-gradient(135deg, rgba(0,200,80,0.18), rgba(0,180,255,0.07));
    color: #00c850; border: 1px solid rgba(0,200,80,0.45);
    border-radius: 20px; font-family: 'Fira Code', monospace;
    font-size: 11px; font-weight: 500; padding: 6px 14px;
    display: inline-block; box-shadow: 0 0 20px rgba(0,200,80,0.28);
    letter-spacing: 1px; animation: pulse-badge 2.2s ease-in-out infinite;
}
@keyframes pulse-badge {
    0%, 100% { box-shadow: 0 0 20px rgba(0,200,80,0.28); }
    50%       { box-shadow: 0 0 38px rgba(0,200,80,0.6); }
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px; background: rgba(0,200,80,0.04);
    border: 1px solid rgba(0,200,80,0.13);
    padding: 6px; border-radius: 12px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px; font-family: 'Rajdhani', sans-serif !important;
    font-size: 14px; font-weight: 600; padding: 8px 20px;
    color: rgba(0,200,80,0.65); letter-spacing: 0.5px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0,200,80,0.22), rgba(0,180,255,0.12)) !important;
    color: #ffffff !important;
    border: 1px solid rgba(0,200,80,0.38) !important;
    box-shadow: 0 0 18px rgba(0,200,80,0.28) !important;
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
    border: 1px solid rgba(0,200,80,0.18) !important;
    overflow: hidden; box-shadow: 0 0 20px rgba(0,0,0,0.4);
}
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: rgba(0,0,0,0.2); }
::-webkit-scrollbar-thumb {
    background: linear-gradient(#00c850, #00b4ff); border-radius: 2px;
}

.footer {
    margin-top: 50px; padding-top: 20px;
    border-top: 1px solid rgba(0,200,80,0.18);
    display: flex; justify-content: space-between; align-items: center;
    position: relative;
}
.footer::before {
    content: ''; position: absolute; top: -1px; left: 0;
    width: 160px; height: 1px;
    background: linear-gradient(90deg, #00c850, #00b4ff, transparent);
}
.footer-note {
    font-family: 'Fira Code', monospace; font-size: 11px;
    color: rgba(0,200,80,0.38); letter-spacing: 0.5px;
}
.footer-author {
    font-family: 'Orbitron', monospace; font-size: 13px; font-weight: 700;
    background: linear-gradient(90deg, #00c850, #00b4ff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; letter-spacing: 3px;
    filter: drop-shadow(0 0 10px rgba(0,200,80,0.55));
}

p, span, div, label { color: rgba(255,255,255,0.85); }
.stMarkdown p       { color: rgba(255,255,255,0.75); }
</style>
""", unsafe_allow_html=True)


# ── Chart defaults ───────────────────────────────────────────
PAPER_BG     = "rgba(0,0,0,0)"
GRID_COLOR   = "rgba(0,200,80,0.09)"
TICK_COLOR   = "rgba(0,200,80,0.6)"
FONT_FAM     = "Rajdhani"
CHART_COLORS = ["#00c850","#00b4ff","#ffc800","#ff6b35","#ff3c8e","#c850ff"]

def base_layout(height=300, **kw):
    return dict(
        paper_bgcolor=PAPER_BG, plot_bgcolor=PAPER_BG,
        margin=dict(t=20, b=20, l=10, r=10),
        height=height, font=dict(family=FONT_FAM, color=TICK_COLOR), **kw
    )


# ── Dataset ──────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.DataFrame({
        "name": [
            "Arjun S.","Priya M.","Rahul K.","Sneha T.","Vikram D.",
            "Ananya R.","Rohit B.","Meera P.","Suresh N.","Divya G.",
            "Kiran J.","Neha V.","Aditya C.","Pooja L.","Sameer H.",
            "Tanya K.","Dev M.","Riya S.","Manoj N.","Kavya A.",
            "Arun P.","Lakshmi D.","Nikhil R.","Shruti V.","Deepak T.",
        ],
        # Work Quality: output volume, accuracy, task completion
        "work_quality":     [88,42,91,55,78,62,95,48,83,70,86,50,93,60,80,45,88,58,76,65,90,38,72,55,84],
        # Team Contribution: teamwork, collaboration, knowledge sharing
        "contribution":     [82,38,87,50,72,55,90,40,76,65,80,45,88,54,74,38,84,50,70,58,86,35,68,52,80],
        # Behaviour / Attitude: discipline, professionalism, communication
        "behaviour":        [90,48,85,52,80,60,92,44,80,68,88,42,90,58,78,40,86,52,74,62,92,40,70,50,82],
        # Leadership: initiative, mentoring, decision-making
        "leadership":       [75,30,80,35,70,45,85,28,72,55,78,35,84,48,68,30,78,42,65,50,82,28,64,44,76],
        # Joining Time (months since joining — lower means newer, could be flight risk)
        "joining_months":   [36,6,48,8,24,12,60,4,30,18,42,7,54,10,28,5,40,9,22,16,50,3,20,11,32],
        # Overall performance score (composite)
        "perf_score":       [84,38,87,48,75,54,92,40,78,63,83,42,90,54,76,38,84,50,71,60,88,35,68,48,80],
        # Target
        "retention": [
            "Stay","Left","Stay","Settle","Stay","Settle","Stay","Left","Stay","Stay",
            "Stay","Left","Stay","Settle","Stay","Left","Stay","Settle","Stay","Stay",
            "Stay","Left","Settle","Left","Stay"
        ]
    })


# ── Train ANN ────────────────────────────────────────────────
@st.cache_resource
def train_ann(df):
    dm = df.copy()
    dm["label"] = dm["retention"].map({"Stay": 2, "Settle": 1, "Left": 0})
    FEAT = ["work_quality","contribution","behaviour","leadership","joining_months","perf_score"]
    X = dm[FEAT]; y = dm["label"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr); Xte_s = scaler.transform(Xte)
    ann = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu", solver="adam",
        max_iter=1000, random_state=42,
        learning_rate_init=0.01,
    )
    ann.fit(Xtr_s, ytr)
    acc = accuracy_score(yte, ann.predict(Xte_s))
    return ann, scaler, acc, Xte_s, yte


FEAT_COLS = ["work_quality","contribution","behaviour","leadership","joining_months","perf_score"]
df = load_data()
ann_model, scaler, ann_accuracy, X_test_s, y_test = train_ann(df)

stay_count   = (df["retention"] == "Stay").sum()
left_count   = (df["retention"] == "Left").sum()
settle_count = (df["retention"] == "Settle").sum()
stay_rate    = round(stay_count / len(df) * 100)


# ── Page Header ──────────────────────────────────────────────
st.markdown("""
<div class="page-header">
  <div>
    <div class="page-title">💼 Employee Performance<br>&nbsp;&nbsp;&nbsp;&nbsp;Predictor</div>
    <div class="page-subtitle">// Powered by Artificial Neural Network (ANN)</div>
  </div>
  <span class="status-badge">● ANN ONLINE</span>
</div>
""", unsafe_allow_html=True)


# ── Metric Cards ─────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1: st.metric("ANN Accuracy",   f"{round(ann_accuracy*100,1)}%")
with c2: st.metric("Total Employees", len(df))
with c3: st.metric("Retention Rate", f"{stay_rate}%")
with c4: st.metric("ANN Layers",     "3 Hidden")

st.markdown("<br>", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:20px 0 10px;">
      <div style="font-family:'Orbitron',monospace;font-size:15px;font-weight:900;
        color:#00c850;text-shadow:0 0 20px rgba(0,200,80,0.7);letter-spacing:2px;">
        🧠 ANN INPUT
      </div>
      <div style="font-family:'Fira Code',monospace;font-size:10px;
        color:rgba(0,200,80,0.6);margin-top:4px;letter-spacing:1px;">
        // feed the neural network
      </div>
    </div>
    <hr style="border:none;border-top:1px solid rgba(0,200,80,0.18);margin:8px 0 20px;">
    """, unsafe_allow_html=True)

    work_quality  = st.slider("⚙️  WORK QUALITY",        0, 100, 75,
        help="Output volume, accuracy, and task completion rate")
    contribution  = st.slider("🤝  TEAM CONTRIBUTION",   0, 100, 70,
        help="Collaboration, knowledge sharing, and teamwork")
    behaviour     = st.slider("🧭  BEHAVIOUR / ATTITUDE", 0, 100, 78,
        help="Discipline, professionalism, and communication")
    leadership    = st.slider("👑  LEADERSHIP SCORE",    0, 100, 60,
        help="Initiative, mentoring juniors, and decision-making")
    joining_months = st.slider("📅  MONTHS AT COMPANY",  1, 72,  24,
        help="How long the employee has been working here")

    perf_score = round((work_quality + contribution + behaviour + leadership) / 4)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(0,200,80,0.08),rgba(0,180,255,0.04));
      border:1px solid rgba(0,200,80,0.22);border-radius:12px;padding:16px 18px;">
      <div style="font-family:'Orbitron',monospace;font-size:9px;font-weight:700;
        color:rgba(0,200,80,0.7);text-transform:uppercase;letter-spacing:2px;
        margin-bottom:12px;">// Input Summary</div>
      <div style="display:flex;justify-content:space-between;
        font-family:'Fira Code',monospace;font-size:13px;margin-bottom:8px;">
        <span style="color:rgba(255,255,255,0.5);">Perf Score</span>
        <span style="color:#00c850;font-weight:700;
          text-shadow:0 0 10px rgba(0,200,80,0.5);">{perf_score}/100</span>
      </div>
      <div style="display:flex;justify-content:space-between;
        font-family:'Fira Code',monospace;font-size:13px;">
        <span style="color:rgba(255,255,255,0.5);">Tenure</span>
        <span style="color:#00b4ff;font-weight:700;
          text-shadow:0 0 10px rgba(0,180,255,0.5);">
          {joining_months} {"month" if joining_months==1 else "months"}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("🧠 RUN ANN PREDICTION")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:'Fira Code',monospace;font-size:10px;
      color:rgba(0,200,80,0.32);line-height:1.8;text-align:center;letter-spacing:0.5px;">
      // ANN supports HR decisions<br>// not a replacement for judgment
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center;">
      <div style="font-family:'Orbitron',monospace;font-size:11px;font-weight:700;
        background:linear-gradient(90deg,#00c850,#00b4ff);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
        background-clip:text;letter-spacing:3px;
        filter:drop-shadow(0 0 8px rgba(0,200,80,0.5));">
        ANUSHKA DALE
      </div>
    </div>
    """, unsafe_allow_html=True)


# ── ANN Prediction ───────────────────────────────────────────
input_arr    = np.array([[work_quality, contribution, behaviour, leadership, joining_months, perf_score]])
input_scaled = scaler.transform(input_arr)
ann_proba    = ann_model.predict_proba(input_scaled)[0]   # [Left, Settle, Stay]
ann_pred     = ann_model.predict(input_scaled)[0]         # 0=Left, 1=Settle, 2=Stay
label_map    = {0: "Left", 1: "Settle", 2: "Stay"}
ann_label    = label_map[ann_pred]
ann_conf     = round(max(ann_proba) * 100)

prob_left   = round(ann_proba[0] * 100)
prob_settle = round(ann_proba[1] * 100)
prob_stay   = round(ann_proba[2] * 100)


# ── Prediction Result ────────────────────────────────────────
if predict_clicked:
    if ann_label == "Stay":
        st.markdown(f"""
        <div class="result-stay">
          <div style="font-family:'Fira Code',monospace;font-size:10px;
            color:rgba(0,255,120,0.5);letter-spacing:2px;margin-bottom:6px;">
            // NEURAL NETWORK OUTPUT — RETENTION ANALYSIS</div>
          <div class="result-title" style="color:#00ff78;">✅ LIKELY TO STAY</div>
          <div class="result-desc" style="color:rgba(0,255,120,0.85);">
            ANN Confidence: <strong>{ann_conf}%</strong> — Employee shows strong retention signals.<br>
            Stay: <strong>{prob_stay}%</strong> &nbsp;|&nbsp;
            Settle: <strong>{prob_settle}%</strong> &nbsp;|&nbsp;
            Left: <strong>{prob_left}%</strong><br>
            Input → [Work:{work_quality}, Contrib:{contribution}, Behav:{behaviour}, Lead:{leadership}, Tenure:{joining_months}mo]
          </div>
          <div style="margin-top:14px;height:8px;background:rgba(0,255,120,0.08);
            border-radius:4px;overflow:hidden;">
            <div style="width:{prob_stay}%;height:100%;
              background:linear-gradient(90deg,#00ff78,#00c8ff);
              border-radius:4px;box-shadow:0 0 12px rgba(0,255,120,0.6);"></div>
          </div>
          <div style="font-family:'Fira Code',monospace;font-size:11px;
            color:rgba(0,255,120,0.45);margin-top:6px;text-align:right;">
            {prob_stay}% retention probability</div>
          <div style="margin-top:12px;font-family:'Fira Code',monospace;font-size:11px;
            color:rgba(0,255,120,0.6);line-height:1.8;">
            💡 <strong>HR Recommendation:</strong> Recognize achievements, offer growth opportunities.
            Consider mentorship roles or leadership tracks to deepen engagement.
          </div>
        </div>
        """, unsafe_allow_html=True)

    elif ann_label == "Left":
        st.markdown(f"""
        <div class="result-left">
          <div style="font-family:'Fira Code',monospace;font-size:10px;
            color:rgba(255,60,60,0.5);letter-spacing:2px;margin-bottom:6px;">
            // NEURAL NETWORK OUTPUT — ATTRITION RISK</div>
          <div class="result-title" style="color:#ff3c3c;">🚨 HIGH FLIGHT RISK — ACT NOW</div>
          <div class="result-desc" style="color:rgba(255,60,60,0.85);">
            ANN Confidence: <strong>{ann_conf}%</strong> — Employee likely to leave the organisation.<br>
            Left: <strong>{prob_left}%</strong> &nbsp;|&nbsp;
            Settle: <strong>{prob_settle}%</strong> &nbsp;|&nbsp;
            Stay: <strong>{prob_stay}%</strong><br>
            Input → [Work:{work_quality}, Contrib:{contribution}, Behav:{behaviour}, Lead:{leadership}, Tenure:{joining_months}mo]
          </div>
          <div style="margin-top:14px;height:8px;background:rgba(255,60,60,0.08);
            border-radius:4px;overflow:hidden;">
            <div style="width:{prob_left}%;height:100%;
              background:linear-gradient(90deg,#ff3c3c,#ff6b35);
              border-radius:4px;box-shadow:0 0 12px rgba(255,60,60,0.6);"></div>
          </div>
          <div style="font-family:'Fira Code',monospace;font-size:11px;
            color:rgba(255,60,60,0.45);margin-top:6px;text-align:right;">
            {prob_left}% attrition probability</div>
          <div style="margin-top:12px;font-family:'Fira Code',monospace;font-size:11px;
            color:rgba(255,100,100,0.7);line-height:1.8;">
            ⚠️ <strong>HR Recommendation:</strong> Schedule urgent 1-on-1 meeting. Review compensation,
            workload, and growth path. Consider role change, skill development, or flexibility benefits.
          </div>
        </div>
        """, unsafe_allow_html=True)

    else:  # Settle
        st.markdown(f"""
        <div class="result-settle">
          <div style="font-family:'Fira Code',monospace;font-size:10px;
            color:rgba(255,200,0,0.5);letter-spacing:2px;margin-bottom:6px;">
            // NEURAL NETWORK OUTPUT — BORDERLINE SIGNAL</div>
          <div class="result-title" style="color:#ffc800;">⏳ NEEDS MORE TIME TO SETTLE</div>
          <div class="result-desc" style="color:rgba(255,200,0,0.85);">
            ANN Confidence: <strong>{ann_conf}%</strong> — Employee is adjusting; outcome uncertain.<br>
            Settle: <strong>{prob_settle}%</strong> &nbsp;|&nbsp;
            Stay: <strong>{prob_stay}%</strong> &nbsp;|&nbsp;
            Left: <strong>{prob_left}%</strong><br>
            Input → [Work:{work_quality}, Contrib:{contribution}, Behav:{behaviour}, Lead:{leadership}, Tenure:{joining_months}mo]
          </div>
          <div style="margin-top:14px;height:8px;background:rgba(255,200,0,0.08);
            border-radius:4px;overflow:hidden;">
            <div style="width:{prob_settle}%;height:100%;
              background:linear-gradient(90deg,#ffc800,#ff6b35);
              border-radius:4px;box-shadow:0 0 12px rgba(255,200,0,0.6);"></div>
          </div>
          <div style="font-family:'Fira Code',monospace;font-size:11px;
            color:rgba(255,200,0,0.45);margin-top:6px;text-align:right;">
            {prob_settle}% settling probability</div>
          <div style="margin-top:12px;font-family:'Fira Code',monospace;font-size:11px;
            color:rgba(255,200,0,0.65);line-height:1.8;">
            🔁 <strong>HR Recommendation:</strong> Assign a buddy/mentor, give structured onboarding goals.
            Monitor performance monthly. Provide feedback loops and team integration activities.
          </div>
        </div>
        """, unsafe_allow_html=True)


# ── Tabs ─────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs([
    "📊  Performance Charts",
    "📋  Employee Records",
    "📈  Analytics",
    "🧠  Neural Network"
])


# ── Tab 1: Charts ─────────────────────────────────────────────
with tab1:
    cl, cr = st.columns(2)

    with cl:
        st.markdown('<div class="section-title">Input Score Analysis</div>', unsafe_allow_html=True)
        labels = ["Work Quality","Contribution","Behaviour","Leadership","Perf Score"]
        values = [work_quality, contribution, behaviour, leadership, perf_score]
        bf = go.Figure(go.Bar(
            x=labels, y=values,
            marker=dict(color=["#00c850","#00b4ff","#ffc800","#ff6b35","#c850ff"],
                        line=dict(color="rgba(0,0,0,0)", width=0)),
            text=values, textposition="outside",
            textfont=dict(family="Fira Code", size=13, color="#ffffff"),
        ))
        bf.update_layout(
            **base_layout(290), showlegend=False,
            yaxis=dict(range=[0,120], showgrid=True, gridcolor=GRID_COLOR,
                       tickfont=dict(size=11, color=TICK_COLOR), zeroline=False),
            xaxis=dict(tickfont=dict(size=11, color="#ffffff"), showgrid=False),
        )
        st.plotly_chart(bf, use_container_width=True)

    with cr:
        st.markdown('<div class="section-title">Radar vs Team Average</div>', unsafe_allow_html=True)
        cats = ["Work Quality","Contribution","Behaviour","Leadership","Perf Score"]
        sv   = [work_quality, contribution, behaviour, leadership, perf_score]
        ta   = [73, 68, 74, 60, 69]   # team average
        rf   = go.Figure()
        rf.add_trace(go.Scatterpolar(
            r=sv+[sv[0]], theta=cats+[cats[0]], fill="toself", name="Employee",
            line=dict(color="#00c850", width=2), fillcolor="rgba(0,200,80,0.12)"
        ))
        rf.add_trace(go.Scatterpolar(
            r=ta+[ta[0]], theta=cats+[cats[0]], fill="toself", name="Team Avg",
            line=dict(color="#00b4ff", width=2, dash="dot"),
            fillcolor="rgba(0,180,255,0.07)"
        ))
        rf.update_layout(
            **base_layout(290),
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0,100],
                                tickfont=dict(size=9, color=TICK_COLOR),
                                gridcolor=GRID_COLOR, linecolor=GRID_COLOR),
                angularaxis=dict(tickfont=dict(size=11, color="#ffffff"),
                                 linecolor=GRID_COLOR, gridcolor=GRID_COLOR)
            ),
            legend=dict(font=dict(size=12, color="#ffffff"),
                        orientation="h", yanchor="bottom", y=-0.18,
                        bgcolor="rgba(0,0,0,0)")
        )
        st.plotly_chart(rf, use_container_width=True)

    st.markdown('<div class="section-title">Tenure vs Performance Score</div>', unsafe_allow_html=True)
    sdf = df.copy()
    scf = go.Figure()
    color_map = {"Stay": "#00ff78", "Settle": "#ffc800", "Left": "#ff3c3c"}
    for ret, col in color_map.items():
        sub = sdf[sdf["retention"] == ret]
        scf.add_trace(go.Scatter(
            x=sub["joining_months"], y=sub["perf_score"], mode="markers", name=ret,
            marker=dict(color=col, size=11, opacity=0.85,
                        line=dict(color="rgba(255,255,255,0.2)", width=1)),
            text=sub["name"],
            hovertemplate="<b>%{text}</b><br>Tenure: %{x}mo<br>Score: %{y}<extra></extra>"
        ))
    scf.add_trace(go.Scatter(
        x=[joining_months], y=[perf_score], mode="markers", name="Your Input",
        marker=dict(color="#ffd700", size=16, symbol="star",
                    line=dict(color="white", width=1.5)),
        hovertemplate=f"<b>Input</b><br>Tenure:{joining_months}mo<br>Score:{perf_score}<extra></extra>"
    ))
    scf.update_layout(
        **base_layout(280),
        xaxis=dict(title="Tenure (Months)", range=[0,75],
                   tickfont=dict(size=11, color=TICK_COLOR),
                   showgrid=True, gridcolor=GRID_COLOR,
                   title_font=dict(color=TICK_COLOR)),
        yaxis=dict(title="Performance Score", range=[20,105],
                   tickfont=dict(size=11, color=TICK_COLOR),
                   showgrid=True, gridcolor=GRID_COLOR,
                   title_font=dict(color=TICK_COLOR)),
        legend=dict(font=dict(size=12, color="#ffffff"),
                    orientation="h", yanchor="bottom", y=-0.2,
                    bgcolor="rgba(0,0,0,0)")
    )
    st.plotly_chart(scf, use_container_width=True)


# ── Tab 2: Employee Records ────────────────────────────────────
with tab2:
    st.markdown('<div class="section-title">Full Employee Dataset</div>', unsafe_allow_html=True)
    ddf = df.copy()
    ddf["avg_score"] = ddf["perf_score"]
    ddf["risk"] = ddf.apply(
        lambda r: "🔴 High" if r["retention"]=="Left" else (
            "🟡 Medium" if r["retention"]=="Settle" else "🟢 Low"),
        axis=1
    )

    cf1, cf2 = st.columns([1,3])
    with cf1: fr    = st.selectbox("Filter Retention", ["All","Stay","Settle","Left"])
    with cf2: frisk = st.multiselect("Filter Risk", ["🔴 High","🟡 Medium","🟢 Low"],
                                     default=["🔴 High","🟡 Medium","🟢 Low"])

    filt = ddf.copy()
    if fr != "All": filt = filt[filt["retention"]==fr]
    if frisk:       filt = filt[filt["risk"].isin(frisk)]

    sc  = ["name","work_quality","contribution","behaviour","leadership",
           "joining_months","perf_score","retention","risk"]
    lbl = {"name":"Employee","work_quality":"Work Q.","contribution":"Contrib.",
           "behaviour":"Behaviour","leadership":"Leadership",
           "joining_months":"Tenure(mo)","perf_score":"Perf Score",
           "retention":"Outcome","risk":"Risk"}
    st.dataframe(filt[sc].rename(columns=lbl).reset_index(drop=True),
                 use_container_width=True, height=420)
    st.caption(f"Showing {len(filt)} of {len(df)} employees")


# ── Tab 3: Analytics ──────────────────────────────────────────
with tab3:
    ca2, cb2 = st.columns(2)

    with ca2:
        st.markdown('<div class="section-title">Retention Distribution</div>', unsafe_allow_html=True)
        pf = go.Figure(go.Pie(
            labels=["Stay","Settle","Left"],
            values=[stay_count, settle_count, left_count],
            marker=dict(colors=["#00ff78","#ffc800","#ff3c3c"],
                        line=dict(color=["rgba(0,255,120,0.3)",
                                         "rgba(255,200,0,0.3)",
                                         "rgba(255,60,60,0.3)"], width=2)),
            hole=0.6,
            textfont=dict(size=14, family=FONT_FAM, color="#ffffff"),
            hovertemplate="%{label}: %{value} employees (%{percent})<extra></extra>"
        ))
        pf.update_layout(
            **base_layout(270),
            legend=dict(font=dict(size=13, color="#ffffff"),
                        orientation="h", yanchor="bottom", y=-0.1,
                        bgcolor="rgba(0,0,0,0)")
        )
        st.plotly_chart(pf, use_container_width=True)

    with cb2:
        st.markdown('<div class="section-title">Perf Score by Outcome</div>', unsafe_allow_html=True)
        bxf = go.Figure()
        for ret, lc, fc in [("Stay","#00ff78","rgba(0,255,120,0.13)"),
                             ("Settle","#ffc800","rgba(255,200,0,0.13)"),
                             ("Left","#ff3c3c","rgba(255,60,60,0.13)")]:
            sub = df[df["retention"]==ret]
            bxf.add_trace(go.Box(y=sub["perf_score"], name=ret,
                                 marker_color=lc, line_color=lc,
                                 fillcolor=fc, boxmean=True))
        bxf.update_layout(
            **base_layout(270), showlegend=False,
            yaxis=dict(title="Perf Score", tickfont=dict(size=11, color=TICK_COLOR),
                       showgrid=True, gridcolor=GRID_COLOR,
                       title_font=dict(color=TICK_COLOR)),
            xaxis=dict(tickfont=dict(size=13, color="#ffffff"), showgrid=False)
        )
        st.plotly_chart(bxf, use_container_width=True)

    st.markdown('<div class="section-title">Feature Correlation Heatmap</div>', unsafe_allow_html=True)
    cc  = ["work_quality","contribution","behaviour","leadership","perf_score"]
    cl_ = ["Work Q.","Contrib.","Behaviour","Leadership","Perf Score"]
    cm  = df[cc].corr().round(2)
    hf  = go.Figure(go.Heatmap(
        z=cm.values, x=cl_, y=cl_,
        colorscale=[[0,"#ff3c3c"],[0.5,"#071a10"],[1,"#00c850"]],
        text=cm.values, texttemplate="%{text}",
        textfont=dict(size=14, family="Fira Code", color="#ffffff"),
        showscale=True, zmin=-1, zmax=1
    ))
    hf.update_layout(
        **base_layout(290),
        xaxis=dict(tickfont=dict(size=13, color="#ffffff")),
        yaxis=dict(tickfont=dict(size=13, color="#ffffff"))
    )
    st.plotly_chart(hf, use_container_width=True)


# ── Tab 4: Neural Network ─────────────────────────────────────
with tab4:
    st.markdown("""
    <div style="background:linear-gradient(135deg,rgba(0,200,80,0.12),rgba(0,180,255,0.06));
      border:1px solid rgba(0,200,80,0.32);border-radius:16px;padding:22px 28px;
      margin-bottom:22px;position:relative;overflow:hidden;">
      <div style="position:absolute;top:0;left:0;right:0;height:2px;
        background:linear-gradient(90deg,transparent,#00c850,#00b4ff,transparent);"></div>
      <div style="font-family:'Orbitron',monospace;font-size:14px;font-weight:700;
        color:#00c850;letter-spacing:2px;margin-bottom:8px;">🧠 ARTIFICIAL NEURAL NETWORK</div>
      <div style="font-family:'Fira Code',monospace;font-size:12px;
        color:rgba(255,255,255,0.52);line-height:1.9;">
        Architecture &nbsp;: Input(6) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(16, ReLU) → Output(Softmax 3-class)<br>
        Optimizer &nbsp;&nbsp;&nbsp;: Adam &nbsp;|&nbsp; Max Epochs: 1000 &nbsp;|&nbsp; Features: StandardScaled<br>
        Task &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: Multi-class Classification — Stay / Settle / Left
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">ANN Performance Metrics</div>', unsafe_allow_html=True)
    a1, a2, a3, a4 = st.columns(4)
    with a1: st.metric("Test Accuracy",  f"{round(ann_accuracy*100,1)}%")
    with a2: st.metric("Hidden Layers",  "3")
    with a3: st.metric("Neurons",        "64+32+16")
    with a4: st.metric("Activation",     "ReLU")

    st.markdown("<br>", unsafe_allow_html=True)

    # Architecture diagram
    st.markdown('<div class="section-title">Network Architecture Diagram</div>', unsafe_allow_html=True)
    layers = [
        {"label":"INPUT",    "nodes":6, "names":["Work Q.","Contrib.","Behav.","Lead.","Tenure","Score"], "color":"#00b4ff","x":0.04},
        {"label":"HIDDEN 1", "nodes":5, "names":["N1","N2","N3","N4","N5"],                               "color":"#00c850","x":0.29},
        {"label":"HIDDEN 2", "nodes":4, "names":["N1","N2","N3","N4"],                                    "color":"#ffc800","x":0.55},
        {"label":"HIDDEN 3", "nodes":3, "names":["N1","N2","N3"],                                         "color":"#ff6b35","x":0.76},
        {"label":"OUTPUT",   "nodes":3, "names":["Stay","Settle","Left"],                                  "color":"#00ff78","x":0.96},
    ]
    conn_colors = ["rgba(0,180,255,0.1)","rgba(0,200,80,0.1)","rgba(255,200,0,0.1)","rgba(255,107,53,0.1)"]
    arch = go.Figure()
    for li in range(len(layers)-1):
        src = layers[li]; dst = layers[li+1]
        sy = [0.5+(i-(src["nodes"]-1)/2)*0.15 for i in range(src["nodes"])]
        dy = [0.5+(i-(dst["nodes"]-1)/2)*0.15 for i in range(dst["nodes"])]
        for sy_ in sy:
            for dy_ in dy:
                arch.add_shape(type="line",
                    x0=src["x"]+0.035, y0=sy_, x1=dst["x"]-0.035, y1=dy_,
                    line=dict(color=conn_colors[li], width=1.2))
    for lyr in layers:
        n = lyr["nodes"]
        ys = [0.5+(i-(n-1)/2)*0.15 for i in range(n)]
        col = lyr["color"]
        for i, y in enumerate(ys):
            arch.add_shape(type="circle",
                x0=lyr["x"]-0.032, y0=y-0.044,
                x1=lyr["x"]+0.032, y1=y+0.044,
                fillcolor="rgba(0,0,0,0)",
                line=dict(color=col, width=2.2))
            arch.add_annotation(x=lyr["x"], y=y,
                text=lyr["names"][i],
                font=dict(size=9, color="#ffffff", family="Fira Code"),
                showarrow=False)
        arch.add_annotation(x=lyr["x"], y=0.06,
            text=lyr["label"],
            font=dict(size=10, color=col, family="Orbitron"),
            showarrow=False)
    arch.update_layout(
        **base_layout(310),
        xaxis=dict(visible=False, range=[0,1]),
        yaxis=dict(visible=False, range=[0,1]),
        showlegend=False,
    )
    st.plotly_chart(arch, use_container_width=True)

    # Classification Report
    st.markdown('<div class="section-title">ANN Classification Report</div>', unsafe_allow_html=True)
    ann_pred_all = ann_model.predict(X_test_s)
    ann_rpt = classification_report(y_test, ann_pred_all,
                                    target_names=["Left","Settle","Stay"], output_dict=True)
    st.dataframe(pd.DataFrame(ann_rpt).transpose().round(2), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Metrics bar chart
    st.markdown('<div class="section-title">ANN Precision / Recall / F1 by Class</div>', unsafe_allow_html=True)
    metrics = ["Precision","Recall","F1-Score"]
    stay_vals   = [round(ann_rpt["Stay"][k]*100,1)   for k in ["precision","recall","f1-score"]]
    settle_vals = [round(ann_rpt["Settle"][k]*100,1) for k in ["precision","recall","f1-score"]]
    left_vals   = [round(ann_rpt["Left"][k]*100,1)   for k in ["precision","recall","f1-score"]]
    mf = go.Figure()
    for name, vals, color in [("Stay",stay_vals,"#00ff78"),
                               ("Settle",settle_vals,"#ffc800"),
                               ("Left",left_vals,"#ff3c3c")]:
        mf.add_trace(go.Bar(
            name=name, x=metrics, y=vals,
            marker=dict(color=color, line=dict(color="rgba(0,0,0,0)", width=0)),
            text=vals, textposition="outside",
            textfont=dict(family="Fira Code", size=12, color="#ffffff")
        ))
    mf.update_layout(
        **base_layout(290), barmode="group",
        yaxis=dict(range=[0,130], showgrid=True, gridcolor=GRID_COLOR,
                   tickfont=dict(size=11, color=TICK_COLOR)),
        xaxis=dict(tickfont=dict(size=13, color="#ffffff"), showgrid=False),
        legend=dict(font=dict(size=12, color="#ffffff"),
                    orientation="h", yanchor="bottom", y=-0.22,
                    bgcolor="rgba(0,0,0,0)")
    )
    st.plotly_chart(mf, use_container_width=True)

    # Training Loss Curve
    st.markdown('<div class="section-title">ANN Training Loss Curve</div>', unsafe_allow_html=True)
    loss_vals = ann_model.loss_curve_
    lf = go.Figure(go.Scatter(
        x=list(range(1, len(loss_vals)+1)), y=loss_vals,
        mode="lines", line=dict(color="#00c850", width=2.5),
        fill="tozeroy", fillcolor="rgba(0,200,80,0.07)"
    ))
    lf.update_layout(
        **base_layout(250),
        xaxis=dict(title="Epoch", tickfont=dict(size=11, color=TICK_COLOR),
                   showgrid=True, gridcolor=GRID_COLOR, title_font=dict(color=TICK_COLOR)),
        yaxis=dict(title="Loss", tickfont=dict(size=11, color=TICK_COLOR),
                   showgrid=True, gridcolor=GRID_COLOR, title_font=dict(color=TICK_COLOR)),
        showlegend=False,
    )
    st.plotly_chart(lf, use_container_width=True)

    # Live ANN result
    st.markdown('<div class="section-title">Live ANN Prediction Output</div>', unsafe_allow_html=True)
    if ann_label == "Stay":
        ac = "#00ff78"; ab = "rgba(0,255,120,0.07)"; ab2 = "rgba(0,255,120,0.28)"
        live_label = "✅ STAY"; bar_w = prob_stay
        bar_g = "linear-gradient(90deg,#00ff78,#00c8ff)"
    elif ann_label == "Left":
        ac = "#ff3c3c"; ab = "rgba(255,60,60,0.07)"; ab2 = "rgba(255,60,60,0.28)"
        live_label = "🚨 LEFT"; bar_w = prob_left
        bar_g = "linear-gradient(90deg,#ff3c3c,#ff6b35)"
    else:
        ac = "#ffc800"; ab = "rgba(255,200,0,0.07)"; ab2 = "rgba(255,200,0,0.28)"
        live_label = "⏳ SETTLE"; bar_w = prob_settle
        bar_g = "linear-gradient(90deg,#ffc800,#ff6b35)"

    st.markdown(f"""
    <div style="background:{ab};border:1px solid {ab2};
      border-radius:16px;padding:24px 28px;position:relative;overflow:hidden;">
      <div style="position:absolute;top:0;left:0;right:0;height:2px;
        background:linear-gradient(90deg,transparent,{ac},transparent);"></div>
      <div style="font-family:'Fira Code',monospace;font-size:10px;
        color:{ac};opacity:0.6;letter-spacing:2px;margin-bottom:6px;">
        // ANN OUTPUT — REAL-TIME</div>
      <div style="font-family:'Orbitron',monospace;font-size:21px;font-weight:700;
        color:{ac};letter-spacing:1px;margin-bottom:8px;">{live_label}</div>
      <div style="font-family:'Fira Code',monospace;font-size:13px;
        color:rgba(255,255,255,0.6);line-height:1.8;">
        Confidence &nbsp;&nbsp;: <strong style="color:{ac};">{ann_conf}%</strong><br>
        Stay Prob &nbsp;&nbsp;&nbsp;: <strong style="color:#00ff78;">{prob_stay}%</strong> &nbsp;|&nbsp;
        Settle Prob : <strong style="color:#ffc800;">{prob_settle}%</strong> &nbsp;|&nbsp;
        Left Prob &nbsp;&nbsp;: <strong style="color:#ff3c3c;">{prob_left}%</strong><br>
        Input Vector : [{work_quality}, {contribution}, {behaviour}, {leadership}, {joining_months}, {perf_score}]<br>
        Scaled Input : {[round(v,3) for v in input_scaled[0].tolist()]}
      </div>
      <div style="margin-top:16px;height:8px;background:rgba(255,255,255,0.04);
        border-radius:4px;overflow:hidden;">
        <div style="width:{bar_w}%;height:100%;background:{bar_g};
          border-radius:4px;box-shadow:0 0 12px {ac}80;"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ── Footer ───────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  <div class="footer-note">
    // ANN-powered system supports HR decision-making — does not replace human judgment
  </div>
  <div class="footer-author">TECH TITANS</div>
</div>
""", unsafe_allow_html=True)
