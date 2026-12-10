from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "gold_stock.csv"

config_dir = BASE_DIR / ".streamlit"
config_dir.mkdir(exist_ok=True)
config_file = config_dir / "config.toml"

config_content = """[theme]
base = "dark"
backgroundColor = "#0f172a"
secondaryBackgroundColor = "#111827"
textColor = "#f1f5f9"
primaryColor = "#3b82f6"
"""

if not config_file.exists() or config_file.read_text(encoding="utf-8") != config_content:
    config_file.write_text(config_content, encoding="utf-8")

import streamlit as st
from ml import load_clean_gold_df
from risk_engine import evaluate_gold_session

st.set_page_config(
    page_title="GoldPulse | Gold Stock Forecast & Risk Console",
    page_icon="🥇",
    layout="wide",
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    .main {
        background-color: #0f172a !important;
        color: #f1f5f9 !important;
    }

    [data-testid="stHeader"],
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"] {
        background-color: #0f172a !important;
        color: #f1f5f9 !important;
    }
    [data-testid="stHeader"] a,
    [data-testid="stHeader"] button,
    [data-testid="stHeader"] span,
    [data-testid="stToolbar"] button,
    [data-testid="stToolbar"] span {
        color: #f1f5f9 !important;
        -webkit-text-fill-color: #f1f5f9 !important;
    }

    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child,
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1f2937 !important;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: #f1f5f9 !important;
        -webkit-text-fill-color: #f1f5f9 !important;
    }

    [data-testid="stMain"] label,
    [data-testid="stMain"] label p,
    [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    [data-testid="stMain"] [data-testid="stWidgetLabel"] span,
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p,
    [data-testid="stMain"] .stMarkdown p {
        color: #e2e8f0 !important;
    }
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4 {
        color: #f8fafc !important;
    }

    [data-baseweb="tab-list"] {
        background-color: #111827 !important;
        border-bottom: 1px solid #334155 !important;
    }
    button[data-baseweb="tab"],
    button[data-baseweb="tab"] p,
    button[data-baseweb="tab"] span {
        color: #cbd5e1 !important;
        -webkit-text-fill-color: #cbd5e1 !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"],
    button[data-baseweb="tab"][aria-selected="true"] p,
    button[data-baseweb="tab"][aria-selected="true"] span {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    .stButton > button {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid #475569 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }
    .stButton > button:hover {
        background-color: #334155 !important;
        border-color: #64748b !important;
    }
    .stButton > button > div,
    .stButton > button p,
    .stButton > button span {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        color: #f8fafc !important;
        -webkit-text-fill-color: #f8fafc !important;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="input"] input {
        background-color: #ffffff !important;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        caret-color: #000000 !important;
        border-radius: 6px !important;
    }

    .panel {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .panel-title {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        font-weight: 600;
    }
    .panel-val {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 4px;
    }
    .panel-sub {
        font-size: 0.8rem;
        color: #cbd5e1;
        margin-top: 4px;
    }

    .verdict-box {
        border-radius: 8px;
        padding: 14px 16px;
        margin-top: 10px;
        border: 1px solid #334155;
        background-color: #111827;
    }
    .v-low { border-left: 4px solid #22c55e; }
    .v-watch { border-left: 4px solid #eab308; }
    .v-high { border-left: 4px solid #ef4444; }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESETS = {
    "Calm Session": {
        "Open": 33.4852,
        "High": 33.6042,
        "Low": 32.8606,
        "Close": 33.1679,
        "Volume": 478900.0,
        "return_1d": 0.0009,
        "ma_5": 33.25,
        "ma_20": 32.80,
        "vol_ma_5": 460000.0,
    },
    "Wide Range Day": {
        "Open": 33.4654,
        "High": 33.7659,
        "Low": 32.4838,
        "Close": 33.1382,
        "Volume": 543700.0,
        "return_1d": -0.025,
        "ma_5": 33.40,
        "ma_20": 32.90,
        "vol_ma_5": 430000.0,
    },
    "High Volume Spike": {
        "Open": 33.8521,
        "High": 34.0703,
        "Low": 33.2671,
        "Close": 33.7629,
        "Volume": 950000.0,
        "return_1d": 0.042,
        "ma_5": 33.50,
        "ma_20": 32.75,
        "vol_ma_5": 450000.0,
    },
}

for k, v in PRESETS["Calm Session"].items():
    st.session_state.setdefault(k, v)


@st.cache_data
def get_gold_data():
    if CSV_FILE.exists():
        return load_clean_gold_df(CSV_FILE)
    return None


st.markdown("# GoldPulse")
st.caption("Gold Stock (`gold_stock.csv`) Next-Close Regressor & Volatility Risk Engine")

with st.sidebar:
    st.markdown("### Risk Thresholds")
    low_pct = st.slider("LOW_RISK Ceiling (%)", 5, 50, 30)
    high_pct = st.slider("HIGH_VOLATILITY_RISK Floor (%)", 55, 95, 75)

tab_sim, tab_hist = st.tabs(["Session Scorer", "Historical Series"])

with tab_sim:
    p1, p2, p3, _ = st.columns([1, 1, 1, 1.5])
    for idx, (label, vals) in enumerate(PRESETS.items()):
        col = [p1, p2, p3][idx]
        if col.button(label, use_container_width=True):
            for k, v in vals.items():
                st.session_state[k] = v

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        c1, c2 = st.columns(2)
        with c1:
            st.number_input("Open", step=0.1, format="%.4f", key="Open")
            st.number_input("High", step=0.1, format="%.4f", key="High")
            st.number_input("Low", step=0.1, format="%.4f", key="Low")
            st.number_input("Close", step=0.1, format="%.4f", key="Close")
        with c2:
            st.number_input("Volume", step=10000.0, format="%.0f", key="Volume")
            st.number_input("1D Return (decimal)", step=0.005, format="%.4f", key="return_1d")
            st.number_input("MA 5", step=0.1, format="%.4f", key="ma_5")
            st.number_input("MA 20", step=0.1, format="%.4f", key="ma_20")
            st.number_input("Volume MA 5", step=10000.0, format="%.0f", key="vol_ma_5")

    with right:
        payload = {k: st.session_state[k] for k in PRESETS["Calm Session"]}
        res = evaluate_gold_session(payload, low_cutoff=low_pct / 100.0, high_cutoff=high_pct / 100.0)
        v_cls = (
            "v-low"
            if res["verdict"] == "LOW_RISK"
            else ("v-watch" if res["verdict"] == "WATCH_VOLATILITY" else "v-high")
        )

        st.markdown(
            f"""
            <div class="panel">
                <div class="panel-title">Predicted Next Close</div>
                <div class="panel-val">${res['predicted_next_close']:.4f}</div>
                <div class="panel-sub">Expected Move: {res['expected_move_pct']:+.2f}% · {res['tier']}</div>
            </div>
            <div class="panel">
                <div class="panel-title">Volatility Risk Score</div>
                <div class="panel-val">{res['risk_probability']*100:.2f}%</div>
                <div class="panel-sub">Cutoffs: &lt;{low_pct}% Low · &gt;{high_pct}% High</div>
            </div>
            <div class="verdict-box {v_cls}">
                <div style="font-size:1.05rem; font-weight:700; color:#f8fafc;">Verdict: {res['verdict']}</div>
                <div style="font-size:0.9rem; color:#e2e8f0; margin-top:4px;"><b>Action:</b> {res['action']}</div>
                <div style="font-size:0.86rem; color:#cbd5e1; margin-top:6px;">{res['reasoning']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_hist:
    gold_df = get_gold_data()
    if gold_df is not None and len(gold_df) > 0:
        m1, m2, m3 = st.columns(3)
        m1.metric("Trading Days", f"{len(gold_df):,}")
        m2.metric("Min Close", f"{gold_df['Close'].min():.4f}")
        m3.metric("Max Close", f"{gold_df['Close'].max():.4f}")

        st.line_chart(gold_df.set_index("Date")[["Close", "ma_20"]])
        st.dataframe(
            gold_df[["Date", "Open", "High", "Low", "Close", "Volume"]].tail(25),
            use_container_width=True,
        )
    else:
        st.warning("`gold_stock.csv` not found in project directory.")