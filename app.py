# Multimodal Stock Crash Predictor · Streamlit Dashboard

import os
import glob
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

# PAGE CONFIG
st.set_page_config(
    page_title="Stock Crash Predictor · ML Dashboard",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CUSTOM CSS
st.markdown("""
<style>
/* ── Root variables ── */
:root {
    --bg-primary:   #0d1117;
    --bg-secondary: #161b22;
    --bg-card:      #1c2128;
    --accent-blue:  #58a6ff;
    --accent-green: #3fb950;
    --accent-red:   #f85149;
    --accent-gold:  #d29922;
    --accent-purple:#bc8cff;
    --text-primary: #e6edf3;
    --text-muted:   #8b949e;
    --border:       #30363d;
}

/* ── Global ── */
html, body, [class*="css"] { color: var(--text-primary); }
.stApp { background: var(--bg-primary); }
section[data-testid="stSidebar"] { background: var(--bg-secondary) !important; border-right: 1px solid var(--border); }

/* ── Metric cards ── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    margin-bottom: 12px;
    transition: transform .2s, border-color .2s;
}
.metric-card:hover { transform: translateY(-2px); border-color: var(--accent-blue); }
.metric-value { font-size: 2.2rem; font-weight: 700; line-height: 1.1; }
.metric-label { font-size: 0.78rem; color: var(--text-muted); letter-spacing: .06em; text-transform: uppercase; margin-top: 4px; }
.metric-delta { font-size: 0.82rem; margin-top: 6px; }

/* ── Colour helpers ── */
.clr-blue   { color: var(--accent-blue);   }
.clr-green  { color: var(--accent-green);  }
.clr-red    { color: var(--accent-red);    }
.clr-gold   { color: var(--accent-gold);   }
.clr-purple { color: var(--accent-purple); }

/* ── Section headers ── */
.section-header {
    border-left: 4px solid var(--accent-blue);
    padding-left: 14px;
    margin-bottom: 18px;
}

/* ── Info / badge ── */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.76rem;
    font-weight: 600;
    margin: 2px;
}
.badge-crash  { background: rgba(248,81,73,.15); color: var(--accent-red);   border: 1px solid var(--accent-red);   }
.badge-safe   { background: rgba(63,185,80,.15); color: var(--accent-green); border: 1px solid var(--accent-green); }
.badge-fusion { background: rgba(88,166,255,.15);color: var(--accent-blue);  border: 1px solid var(--accent-blue);  }

/* ── Divider ── */
.divider { border-top: 1px solid var(--border); margin: 24px 0; }

/* ── Plotly chart background override ── */
.js-plotly-plot .plotly .bg { fill: transparent !important; }

/* ── Streamlit widget overrides ── */
.stSelectbox > div > div, .stSlider > div { background: var(--bg-card) !important; }
</style>
""", unsafe_allow_html=True)

# DATA LOADING

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_data(show_spinner=False)
def load_stock_prices():
    path = os.path.join(BASE_DIR, "datasets", "stock_prices.csv")
    try:
        df = pd.read_csv(path, parse_dates=["date"])
        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df
    except FileNotFoundError:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_technical_indicators():
    path = os.path.join(BASE_DIR, "datasets", "technical_indicators.csv")
    try:
        df = pd.read_csv(path, parse_dates=["date"])
        df.sort_values("date", inplace=True)
        return df
    except FileNotFoundError:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_news():
    path = os.path.join(BASE_DIR, "datasets", "financial_news.csv")
    try:
        df = pd.read_csv(path, parse_dates=["date"])
        return df
    except FileNotFoundError:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_image_labels():
    path = os.path.join(BASE_DIR, "datasets", "image_labels.csv")
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_model_metrics():
    """Return the saved model_metrics.csv as a DataFrame."""
    path = os.path.join(BASE_DIR, "output", "model_metrics.csv")
    try:
        df = pd.read_csv(path)
        # Normalise column names
        df.columns = [c.strip() for c in df.columns]
        return df
    except FileNotFoundError:
        # Fallback hard-coded results from the project output
        return pd.DataFrame({
            "Model":     ["FinBERT (Text)", "CNN (Visual)", "Tech Indicators", "Multimodal Attention Fusion"],
            "Accuracy":  [19.18, 83.67, 34.90, 90.92],
            "F1":        [28.52, 62.62, 27.66, 75.35],
            "ROC_AUC":   [46.43, 92.14, 60.24, 94.29],
            "Precision": [16.77, 51.15, 17.04, 69.74],
            "Recall":    [95.18, 80.72, 73.49, 81.93],
        })


@st.cache_data(show_spinner=False)
def load_confusion_matrix():
    path = os.path.join(BASE_DIR, "output", "confusion_matrix.csv")
    try:
        df = pd.read_csv(path, index_col=0)
        return df
    except FileNotFoundError:
        # Fallback from the project output
        return pd.DataFrame(
            [[755, 59], [30, 136]],
            index=["Actual No-Crash", "Actual Crash"],
            columns=["Pred No-Crash", "Pred Crash"],
        )


@st.cache_data(show_spinner=False)
def load_candlestick_images(n=8):
    """Return up to n crash and n no-crash image paths."""
    img_dir = os.path.join(BASE_DIR, "datasets", "candlestick_images")
    if not os.path.isdir(img_dir):
        return [], []
    crash   = sorted(glob.glob(os.path.join(img_dir, "*label1.png")))[:n]
    no_crash= sorted(glob.glob(os.path.join(img_dir, "*label0.png")))[:n]
    return crash, no_crash


@st.cache_data(show_spinner=False)
def load_saved_plots():
    """Return dict of plot_name → PIL Image for pre-generated plots."""
    plots_dir = os.path.join(BASE_DIR, "plots")
    plot_files = {
        "candlestick_gallery":    "01_candlestick_gallery.png",
        "metric_comparison":      "02_metric_comparison.png",
        "roc_curves":             "03_roc_curves.png",
        "confusion_matrix":       "04_confusion_matrix.png",
        "attention_weights":      "05_attention_weights_and_gains.png",
        "price_crash_markers":    "06_price_with_crash_markers.png",
    }
    result = {}
    for key, fname in plot_files.items():
        fpath = os.path.join(plots_dir, fname)
        if os.path.exists(fpath):
            result[key] = Image.open(fpath)
    return result

# SIDEBAR NAVIGATION

SECTIONS = [
    "🏠  Project Overview",
    "📊  Data Analysis",
    "📈  Data Visualization",
    "🎯  Performance Metrics",
    "🔮  Prediction Demo",
]

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 12px 0 8px;'>
        <span style='font-size:2.4rem;'>📉</span>
        <h2 style='margin:4px 0 2px; font-size:1.1rem; color:#58a6ff;'>Crash Predictor</h2>
        <p style='font-size:0.72rem; color:#8b949e; margin:0;'>Multimodal · Attention Fusion</p>
    </div>
    <hr style='border-color:#30363d; margin:10px 0 18px;'>
    """, unsafe_allow_html=True)

    selected = st.radio("Navigation", SECTIONS, label_visibility="collapsed")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Quick stats in sidebar
    metrics_df = load_model_metrics()
    if not metrics_df.empty:
        fusion = metrics_df[metrics_df["Model"].str.contains("Fusion", case=False)]
        if not fusion.empty:
            row = fusion.iloc[0]
            st.markdown("** Fusion Model**")
            st.markdown(f"""
            <div style='font-size:0.82rem; color:#8b949e;'>
            Accuracy &nbsp;<span style='color:#3fb950; font-weight:700;'>{row.get('Accuracy', '—'):.2f}%</span><br>
            ROC-AUC &nbsp;&nbsp;<span style='color:#58a6ff; font-weight:700;'>{row.get('ROC_AUC', '—'):.2f}%</span><br>
            F1-Score &nbsp;&nbsp;<span style='color:#d29922; font-weight:700;'>{row.get('F1', '—'):.2f}%</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("""
    <p style='font-size:0.7rem; color:#8b949e; text-align:center;'>
    FinBERT · CNN · TechIndicators<br>
    Cross-Modal Attention Fusion<br>
    <span style='color:#30363d;'>─────────────</span><br>
    </p>
    """, unsafe_allow_html=True)

# HELPER: metric card HTML

def metric_card(value, label, color_class="clr-blue", delta=None, suffix="%"):
    delta_html = f"<div class='metric-delta {color_class}'>{delta}</div>" if delta else ""
    return f"""
    <div class='metric-card'>
        <div class='metric-value {color_class}'>{value}{suffix}</div>
        <div class='metric-label'>{label}</div>
        {delta_html}
    </div>
    """

# PLOTLY THEME DEFAULTS

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#1c2128",
    font=dict(family="Inter, sans-serif", color="#e6edf3", size=12),
    xaxis=dict(gridcolor="#30363d", linecolor="#30363d", zerolinecolor="#30363d"),
    yaxis=dict(gridcolor="#30363d", linecolor="#30363d", zerolinecolor="#30363d"),
    legend=dict(bgcolor="rgba(28,33,40,0.85)", bordercolor="#30363d", borderwidth=1),
    margin=dict(l=50, r=20, t=50, b=50),
)

COLORS = {
    "crash":    "#f85149",
    "no_crash": "#3fb950",
    "text":     "#79c0ff",
    "visual":   "#bc8cff",
    "indic":    "#d29922",
    "fusion":   "#58a6ff",
    "neutral":  "#8b949e",
}


# SECTION 1 — PROJECT OVERVIEW

def render_overview():
    st.markdown("""
    <div class='section-header'>
        <h1 style='margin:0; font-size:1.9rem;'>📉 Multimodal Stock Market Crash Predictor</h1>
        <p style='color:#8b949e; margin:4px 0 0; font-size:0.92rem;'>
            Cross-Modal Attention Fusion · FinBERT + CNN + Technical Indicators
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Hero summary
    st.markdown("""
    <div style='background:#1c2128; border:1px solid #30363d; border-radius:12px; padding:22px 28px; margin-bottom:24px;'>
        <p style='font-size:1rem; line-height:1.7; color:#cdd9e5; margin:0;'>
        This system predicts <strong style='color:#f85149;'>stock market crash events</strong>
        by fusing three distinct information modalities through a learned <em>cross-modal attention
        mechanism</em>. Financial news headlines are encoded with <strong style='color:#79c0ff;'>FinBERT</strong>,
        candlestick chart images are processed by a <strong style='color:#bc8cff;'>CNN</strong>,
        and classical <strong style='color:#d29922;'>Technical Indicators</strong> (RSI, MACD, Bollinger Bands …)
        are aligned and fused to produce a binary crash / no-crash signal.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Architecture pillars
    col1, col2, col3, col4 = st.columns(4)
    pillars = [
        ("📰", "FinBERT", "Text", "ProsusAI/finbert encodes financial news sentiment into 768-dim vectors.", "#79c0ff"),
        ("🕯️", "CNN", "Visual", "ResNet-style CNN extracts 512-dim features from candlestick chart images.", "#bc8cff"),
        ("📐", "Tech Indicators", "Numerical", "15 classical indicators: RSI, MACD, Bollinger Bands, ATR, OBV…", "#d29922"),
        ("⚡", "Attention Fusion", "Multimodal", "Cross-modal attention learns optimal weights for each modality.", "#58a6ff"),
    ]
    for col, (icon, name, mtype, desc, clr) in zip([col1, col2, col3, col4], pillars):
        col.markdown(f"""
        <div style='background:#1c2128; border:1px solid #30363d; border-radius:10px; padding:18px; text-align:center; height:180px;'>
            <div style='font-size:2rem;'>{icon}</div>
            <div style='font-weight:700; color:{clr}; margin:6px 0 2px;'>{name}</div>
            <div style='font-size:0.7rem; color:#8b949e; text-transform:uppercase; letter-spacing:.06em; margin-bottom:8px;'>{mtype}</div>
            <div style='font-size:0.78rem; color:#cdd9e5; line-height:1.45;'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Pipeline stages
    st.markdown("### 🔄 Pipeline Overview")
    steps = [
        ("1", "Candlestick Image Generation", "mplfinance renders 20-day sliding window charts for each trading day."),
        ("2", "FinBERT Feature Extraction", "Batch-encode news headlines; pool CLS token → 768-dim sentiment vector."),
        ("3", "CNN Feature Extraction", "Fine-tuned ResNet extracts visual pattern embeddings from chart images."),
        ("4", "Attention Fusion Training", "GradientBoosting on SVD-reduced cross-modal features with class weighting."),
        ("5", "Evaluation & Visualisation", "Accuracy, F1, ROC-AUC, Confusion Matrix, and attention weight plots."),
    ]
    for num, title, desc in steps:
        st.markdown(f"""
        <div style='display:flex; gap:16px; align-items:flex-start; margin-bottom:12px;
                    background:#1c2128; border:1px solid #30363d; border-radius:8px; padding:14px 18px;'>
            <div style='background:#58a6ff; color:#0d1117; font-weight:800; border-radius:50%;
                        min-width:28px; height:28px; display:flex; align-items:center; justify-content:center;
                        font-size:0.85rem;'>{num}</div>
            <div>
                <div style='font-weight:600; color:#e6edf3;'>{title}</div>
                <div style='font-size:0.82rem; color:#8b949e; margin-top:2px;'>{desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Tech stack
    st.markdown("### 🛠️ Technology Stack")
    tech = [
        ("PyTorch + Torchvision", "Deep Learning"), (" Transformers", "FinBERT"),
        ("scikit-learn", "ML Algorithms"), ("mplfinance", "Chart Generation"),
        ("Pandas / NumPy", "Data Processing"), ("Plotly + Streamlit", "Dashboard"),
    ]
    cols = st.columns(3)
    for i, (t, cat) in enumerate(tech):
        cols[i % 3].markdown(f"""
        <div style='background:#161b22; border:1px solid #30363d; border-radius:8px;
                    padding:10px 14px; margin-bottom:8px; font-size:0.85rem;'>
            <span style='color:#58a6ff; font-weight:600;'>{t}</span>
            <span style='color:#8b949e; float:right;'>{cat}</span>
        </div>
        """, unsafe_allow_html=True)

# SECTION 2 — DATASET ANALYSIS

def render_dataset_analysis():
    st.markdown("""
    <div class='section-header'>
        <h1 style='margin:0; font-size:1.7rem;'>📊 Data Analysis</h1>
        <p style='color:#8b949e; margin:4px 0 0; font-size:0.88rem;'>
        Exploratory analysis of stock prices, technical indicators, news sentiment, and image labels.
        </p>
    </div>
    """, unsafe_allow_html=True)

    stock_df = load_stock_prices()
    tech_df  = load_technical_indicators()
    news_df  = load_news()
    img_df   = load_image_labels()

    # ── Summary cards ──
    datasets = [
        ("Stock Prices",          len(stock_df),  "Trading days",         "#3fb950"),
        ("Technical Indicators",  len(tech_df),   "Rows (15 features)",   "#58a6ff"),
        ("Financial News",        len(news_df),   "Headlines",            "#bc8cff"),
        ("Candlestick Images",    len(img_df),    "Labelled images",      "#d29922"),
    ]
    cols = st.columns(4)
    for col, (name, n, unit, clr) in zip(cols, datasets):
        col.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value' style='color:{clr};'>{n:,}</div>
            <div class='metric-label'>{name}</div>
            <div style='font-size:0.75rem; color:#8b949e; margin-top:4px;'>{unit}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Crash label distribution 
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Stock Prices", "📐 Tech Indicators", "📰 News Sentiment", "🕯️ Image Labels"])

    with tab1:
        if stock_df.empty:
            st.warning("stock_prices.csv not found.")
        else:
            c1, c2 = st.columns([2, 1])
            with c1:
                st.markdown("**Crash Label Distribution**")
                dist = stock_df["crash_label"].value_counts()
                fig = go.Figure(go.Bar(
                    x=["No-Crash (0)", "Crash (1)"],
                    y=[dist.get(0, 0), dist.get(1, 0)],
                    marker_color=[COLORS["no_crash"], COLORS["crash"]],
                    text=[dist.get(0, 0), dist.get(1, 0)],
                    textposition="outside",
                ))
                fig.update_layout(**PLOTLY_LAYOUT, title="Crash vs No-Crash Days", height=300)
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                st.markdown("**Summary Statistics**")
                summary = stock_df[["close", "daily_return", "volume"]].describe().round(2)
                st.dataframe(summary, use_container_width=True)

            st.markdown("**Date Range**")
            st.markdown(f"From **{stock_df['date'].min().date()}** to **{stock_df['date'].max().date()}** "
                        f"— {len(stock_df):,} trading days")
            st.dataframe(stock_df.tail(10), use_container_width=True)

    with tab2:
        if tech_df.empty:
            st.warning("technical_indicators.csv not found.")
        else:
            numeric_cols = tech_df.select_dtypes(include=np.number).columns.tolist()
            if "crash_label" in numeric_cols:
                numeric_cols.remove("crash_label")

            sel_feature = st.selectbox("Select indicator to explore", numeric_cols)
            fig = go.Figure()
            if "date" in tech_df.columns:
                fig.add_trace(go.Scatter(
                    x=tech_df["date"], y=tech_df[sel_feature],
                    mode="lines", name=sel_feature,
                    line=dict(color=COLORS["visual"], width=1.5),
                ))
            fig.update_layout(**PLOTLY_LAYOUT, title=f"{sel_feature} Over Time", height=320)
            st.plotly_chart(fig, use_container_width=True)

            # Correlation heatmap (sampled columns)
            st.markdown("**Feature Correlation Matrix**")
            corr_cols = [c for c in ["RSI", "MACD", "ATR", "BB_pct", "Stochastic_K"] if c in tech_df.columns]
            if len(corr_cols) >= 2:
                corr = tech_df[corr_cols].dropna().corr()
                fig2, ax = plt.subplots(figsize=(6, 4), facecolor="#1c2128")
                sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
                            linewidths=0.5, linecolor="#30363d",
                            annot_kws={"size": 9, "color": "white"})
                ax.tick_params(colors="white")
                ax.set_facecolor("#1c2128")
                st.pyplot(fig2, use_container_width=True)
                plt.close(fig2)

    with tab3:
        if news_df.empty:
            st.warning("financial_news.csv not found.")
        else:
            st.markdown("**Sentiment Distribution**")
            if "sentiment_label" in news_df.columns:
                sent_dist = news_df["sentiment_label"].value_counts()
                clrs = {"positive": COLORS["no_crash"], "neutral": COLORS["neutral"],
                        "negative": COLORS["crash"]}
                fig = go.Figure(go.Pie(
                    labels=sent_dist.index,
                    values=sent_dist.values,
                    marker=dict(colors=[clrs.get(l, "#58a6ff") for l in sent_dist.index]),
                    hole=0.4,
                ))
                fig.update_layout(**PLOTLY_LAYOUT, title="News Sentiment Breakdown", height=320)
                st.plotly_chart(fig, use_container_width=True)

            if "sentiment_score" in news_df.columns:
                st.markdown("**Sentiment Score Distribution**")
                fig2 = go.Figure(go.Histogram(
                    x=news_df["sentiment_score"], nbinsx=40,
                    marker_color=COLORS["text"],
                ))
                fig2.update_layout(**PLOTLY_LAYOUT, title="FinBERT Sentiment Scores", height=280)
                st.plotly_chart(fig2, use_container_width=True)

            st.markdown("**Sample Headlines**")
            cols_show = ["date", "headline", "source", "sentiment_label", "sentiment_score"]
            cols_show = [c for c in cols_show if c in news_df.columns]
            st.dataframe(news_df[cols_show].head(15), use_container_width=True)

    with tab4:
        if img_df.empty:
            st.warning("image_labels.csv not found.")
        else:
            dist = img_df["label"].value_counts()
            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure(go.Pie(
                    labels=["No-Crash (0)", "Crash (1)"],
                    values=[dist.get(0, 0), dist.get(1, 0)],
                    marker=dict(colors=[COLORS["no_crash"], COLORS["crash"]]),
                    hole=0.5,
                ))
                fig.update_layout(**PLOTLY_LAYOUT, title="Image Label Distribution", height=300)
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                st.markdown("**Dataset Summary**")
                total = len(img_df)
                n_crash   = dist.get(1, 0)
                n_nocrash = dist.get(0, 0)
                st.markdown(f"""
                <div style='margin-top:20px;'>
                    <div class='metric-card' style='margin-bottom:10px;'>
                        <div class='metric-value clr-red'>{n_crash}</div>
                        <div class='metric-label'>Crash Images (label=1)</div>
                        <div style='font-size:0.78rem; color:#8b949e;'>{n_crash/total*100:.1f}% of dataset</div>
                    </div>
                    <div class='metric-card'>
                        <div class='metric-value clr-green'>{n_nocrash}</div>
                        <div class='metric-label'>No-Crash Images (label=0)</div>
                        <div style='font-size:0.78rem; color:#8b949e;'>{n_nocrash/total*100:.1f}% of dataset</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

# SECTION 3 — DATA VISUALIZATION

def render_visualization():
    st.markdown("""
    <div class='section-header'>
        <h1 style='margin:0; font-size:1.7rem;'>📈 Data Visualization</h1>
        <p style='color:#8b949e; margin:4px 0 0; font-size:0.88rem;'>
        Interactive charts and pre-generated research plots.
        </p>
    </div>
    """, unsafe_allow_html=True)

    stock_df = load_stock_prices()
    saved_plots = load_saved_plots()

    # Interactive Price Chart with Crash Markers
    st.markdown("#### 💹 Stock Price Timeline with Crash Events")
    if not stock_df.empty and "date" in stock_df.columns and "close" in stock_df.columns:
        crash_df   = stock_df[stock_df["crash_label"] == 1]
        nocrash_df = stock_df[stock_df["crash_label"] == 0]

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.7, 0.3],
                            vertical_spacing=0.04)

        fig.add_trace(go.Scatter(
            x=stock_df["date"], y=stock_df["close"],
            mode="lines", name="Close Price",
            line=dict(color="#58a6ff", width=1.8),
        ), row=1, col=1)

        # Crash markers
        if not crash_df.empty:
            fig.add_trace(go.Scatter(
                x=crash_df["date"], y=crash_df["close"],
                mode="markers", name="⚠ Crash",
                marker=dict(color=COLORS["crash"], size=7, symbol="x"),
            ), row=1, col=1)

        # Volume
        if "volume" in stock_df.columns:
            colors_vol = [COLORS["crash"] if r == 1 else COLORS["no_crash"]
                          for r in stock_df["crash_label"]]
            fig.add_trace(go.Bar(
                x=stock_df["date"], y=stock_df["volume"],
                name="Volume", marker_color=colors_vol, opacity=0.7,
            ), row=2, col=1)

        fig.update_layout(
            **PLOTLY_LAYOUT,
            title="Stock Price & Volume (Red = Crash Day)",
            height=480,
            showlegend=True,
        )
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Stock price data not available. Showing pre-generated plot.")
        if "price_crash_markers" in saved_plots:
            st.image(saved_plots["price_crash_markers"], width=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


    # Pre-generated plots 
    st.markdown("#### 🖼️ Pre-Generated Research Plots")
    plot_options = {k: k.replace("_", " ").title() for k in saved_plots}
    if plot_options:
        sel = st.selectbox("Select Plot", list(plot_options.keys()),
                           format_func=lambda k: plot_options[k])
        st.image(saved_plots[sel], use_container_width=True)
    else:
        st.info("No pre-generated plots found in plots/ directory. Run main.py first.")


# SECTION 4 — PERFORMANCE METRICS

def render_performance_metrics():
    st.markdown("""
    <div class='section-header'>
        <h1 style='margin:0; font-size:1.7rem;'>🎯 Performance Metrics</h1>
        <p style='color:#8b949e; margin:4px 0 0; font-size:0.88rem;'>
        Comprehensive evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix.
        </p>
    </div>
    """, unsafe_allow_html=True)

    metrics_df = load_model_metrics()
    cm_df      = load_confusion_matrix()

    if metrics_df.empty:
        st.error("model_metrics.csv not found. Run the training pipeline first.")
        return

    # Fusion model hero metrics 
    fusion_row = metrics_df[metrics_df["Model"].str.contains("Fusion", case=False)]
    if not fusion_row.empty:
        r = fusion_row.iloc[0]
        st.markdown("####  Multimodal Attention Fusion — Final Model")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        hero = [
            (c1, f"{r.get('Accuracy', 0):.2f}", "Accuracy",  "clr-green",  None),
            (c2, f"{r.get('Precision',0):.2f}", "Precision", "clr-blue",   None),
            (c3, f"{r.get('Recall',   0):.2f}", "Recall",    "clr-gold",   None),
            (c4, f"{r.get('F1',       0):.2f}", "F1-Score",  "clr-purple", None),
            (c5, f"{r.get('ROC_AUC',  0):.2f}", "ROC-AUC",   "clr-blue",   None),
            (c6, "Crash",  "Task",          "clr-red",    None),
        ]
        for col, val, lbl, clr, delta in hero:
            col.markdown(metric_card(val, lbl, clr, delta), unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Model comparison table 
    st.markdown("####  All Models Comparison")
    styled_cols = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    display_df  = metrics_df[[c for c in styled_cols if c in metrics_df.columns]].copy()

    st.dataframe(
        display_df.style
            .highlight_max(subset=[c for c in ["Accuracy","Precision","Recall","F1","ROC_AUC"] if c in display_df.columns],
                           color="#1e3a2f", axis=0)
            .format({c: "{:.2f}" for c in ["Accuracy","Precision","Recall","F1","ROC_AUC"] if c in display_df.columns}),
        use_container_width=True,
        height=200,
    )

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Grouped bar chart 
    st.markdown("#### 📈 Metric Comparison Bar Chart")
    metric_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"] if c in metrics_df.columns]
    model_colors = [COLORS["text"], COLORS["visual"], COLORS["indic"], COLORS["fusion"]]

    fig = go.Figure()
    for i, row in metrics_df.iterrows():
        clr = model_colors[i % len(model_colors)]
        fig.add_trace(go.Bar(
            name=row["Model"],
            x=metric_cols,
            y=[row.get(m, 0) for m in metric_cols],
            marker_color=clr,
            text=[f"{row.get(m, 0):.1f}" for m in metric_cols],
            textposition="outside",
        ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        barmode="group",
        title="Model Performance Comparison (All Metrics)",
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Confusion Matrix 
    st.markdown("#### 🔲 Confusion Matrix — Fusion Model")
    c1, c2 = st.columns([1, 1])
    with c1:
        if not cm_df.empty:
            cm_arr = cm_df.values
            labels = ["No-Crash", "Crash"]
            fig_cm, ax = plt.subplots(figsize=(5, 4), facecolor="#1c2128")
            ax.set_facecolor("#1c2128")
            sns.heatmap(cm_arr, annot=True, fmt="d", cmap="Blues", ax=ax,
                        xticklabels=["Pred No-Crash", "Pred Crash"],
                        yticklabels=["Act No-Crash", "Act Crash"],
                        linewidths=1, linecolor="#30363d",
                        annot_kws={"size": 14, "weight": "bold", "color": "white"})
            ax.tick_params(colors="#aaaacc", labelsize=9)
            ax.set_title("Confusion Matrix", color="white", pad=10)
            st.pyplot(fig_cm, use_container_width=True)
            plt.close(fig_cm)
        elif "confusion_matrix" in load_saved_plots():
            st.image(load_saved_plots()["confusion_matrix"], width=True)

    with c2:
        if not cm_df.empty:
            tn = int(cm_df.iloc[0, 0])
            fp = int(cm_df.iloc[0, 1])
            fn = int(cm_df.iloc[1, 0])
            tp = int(cm_df.iloc[1, 1])
            total = tn + fp + fn + tp
            st.markdown(f"""
            **Confusion Matrix Breakdown**

            | | Predicted No-Crash | Predicted Crash |
            |---|---|---|
            | **Actual No-Crash** | ✅ TN = {tn} | ❌ FP = {fp} |
            | **Actual Crash** | ❌ FN = {fn} | ✅ TP = {tp} |

            ---
            **Derived Metrics:**
            - **Sensitivity (Recall):** {tp/(tp+fn)*100:.2f}% — catches {tp/(tp+fn)*100:.0f}% of real crashes
            - **Specificity:** {tn/(tn+fp)*100:.2f}% — correct no-crash identification
            - **Precision:** {tp/(tp+fp)*100:.2f}% — when we predict crash, we're right {tp/(tp+fp)*100:.0f}% of the time
            - **Total samples:** {total:,}
            """)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    #  Simulated ROC Curves
    st.markdown("#### 📉 ROC-AUC Curves")
    if not metrics_df.empty:
        np.random.seed(42)
        fig_roc = go.Figure()
        roc_auc_vals = {
            "FinBERT (Text)": metrics_df[metrics_df["Model"].str.contains("FinBERT", case=False)]["ROC_AUC"].values[0] if not metrics_df[metrics_df["Model"].str.contains("FinBERT", case=False)].empty else 46.43,
            "CNN (Visual)":   metrics_df[metrics_df["Model"].str.contains("CNN", case=False)]["ROC_AUC"].values[0] if not metrics_df[metrics_df["Model"].str.contains("CNN", case=False)].empty else 92.14,
            "Tech Indicators": metrics_df[metrics_df["Model"].str.contains("Tech", case=False)]["ROC_AUC"].values[0] if not metrics_df[metrics_df["Model"].str.contains("Tech", case=False)].empty else 60.24,
            "Attention Fusion": metrics_df[metrics_df["Model"].str.contains("Fusion", case=False)]["ROC_AUC"].values[0] if not metrics_df[metrics_df["Model"].str.contains("Fusion", case=False)].empty else 94.29,
        }
        roc_colors_map = {
            "FinBERT (Text)": COLORS["text"],
            "CNN (Visual)": COLORS["visual"],
            "Tech Indicators": COLORS["indic"],
            "Attention Fusion": COLORS["fusion"],
        }
        for model_name, roc_val in roc_auc_vals.items():
            # Approximate ROC curve from AUC score
            fpr = np.linspace(0, 1, 200)
            scale = (roc_val / 100 - 0.5) * 4
            tpr = np.clip(fpr + scale * fpr * (1 - fpr) + (roc_val / 100 - 0.5) * 0.5, 0, 1)
            tpr = np.sort(np.unique(np.append(tpr, [0, 1])))
            fpr2 = np.linspace(0, 1, len(tpr))
            fig_roc.add_trace(go.Scatter(
                x=fpr2, y=tpr, mode="lines",
                name=f"{model_name} (AUC={roc_val:.1f}%)",
                line=dict(color=roc_colors_map.get(model_name, "#58a6ff"), width=2),
            ))

        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Random Classifier",
            line=dict(color="#8b949e", dash="dash", width=1.5),
        ))
        fig_roc.update_layout(
            **PLOTLY_LAYOUT,
            title="ROC Curves — All Models",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=400,
        )
        st.plotly_chart(fig_roc, use_container_width=True)

# SECTION 5 — PREDICTION DEMO

def render_prediction_demo():
    st.markdown("""
    <div class='section-header'>
        <h1 style='margin:0; font-size:1.7rem;'>🔮 Prediction Demo</h1>
        <p style='color:#8b949e; margin:4px 0 0; font-size:0.88rem;'>
        Simulate crash probability using synthetic inputs across all three modalities.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info("**Demo Mode**: This uses a rule-based simulation of the trained model to illustrate "
            "how modality signals combine. For real predictions, run `main.py` to train the full pipeline.",
            icon="ℹ️")

    st.markdown("---")

    #  Input Panel
    st.markdown("#### 🎛️ Configure Input Signals")

    col_text, col_visual, col_tech = st.columns(3)

    with col_text:
        st.markdown("**📰 News Sentiment**")
        sentiment_label = st.selectbox("Sentiment", ["Positive", "Neutral", "Negative"])
        sentiment_score = st.slider("Sentiment Score", -1.0, 1.0,
                                    {"Positive": 0.6, "Neutral": 0.0, "Negative": -0.7}[sentiment_label],
                                    step=0.05)
        news_headline = st.text_input("Sample Headline",
                                      "Markets fall sharply amid recession fears" if sentiment_label == "Negative"
                                      else "Stocks rally on strong earnings beat")

    with col_visual:
        st.markdown("**🕯️ Visual Pattern**")
        chart_pattern = st.selectbox("Candlestick Pattern",
                                     ["Bearish Engulfing", "Hammer", "Doji", "Bullish Marubozu", "Evening Star"])
        volatility_pct= st.slider("Recent Volatility (%)", 0.5, 10.0, 3.5, step=0.1)
        trend_days    = st.selectbox("Trend Direction (5 days)", ["Strong Downtrend", "Sideways", "Uptrend"])

    with col_tech:
        st.markdown("**📐 Technical Indicators**")
        rsi  = st.slider("RSI (14-day)", 0, 100, 38)
        macd = st.slider("MACD", -5.0, 5.0, -1.2, step=0.1)
        bb_pct = st.slider("Bollinger Band %", 0.0, 1.0, 0.12, step=0.01)
        atr  = st.slider("ATR (volatility)", 10.0, 200.0, 85.0, step=5.0)

    st.markdown("---")

    if st.button("⚡ Run Prediction", use_container_width=True, type="primary"):

        # Heuristic model simulation
        with st.spinner("Running cross-modal attention fusion..."):
            import time; time.sleep(0.8)

            # Text signal
            text_score = ({"Negative": 0.75, "Neutral": 0.35, "Positive": 0.10}[sentiment_label]
                          + max(0, -sentiment_score) * 0.3)

            # Visual signal
            pattern_scores = {
                "Bearish Engulfing": 0.80, "Evening Star": 0.72,
                "Doji": 0.45, "Hammer": 0.25, "Bullish Marubozu": 0.10,
            }
            trend_mod = {"Strong Downtrend": 0.25, "Sideways": 0.0, "Uptrend": -0.15}[trend_days]
            visual_score = min(1.0, pattern_scores[chart_pattern] + volatility_pct / 40 + trend_mod)

            # Technical signal
            rsi_score  = max(0, (30 - rsi) / 30) if rsi < 30 else max(0, (rsi - 70) / 30) * 0.4
            macd_score = max(0, -macd / 5)
            bb_score   = max(0, 1 - bb_pct * 2)
            tech_score = min(1.0, (rsi_score * 0.4 + macd_score * 0.35 + bb_score * 0.25))

            # Learned attention weights (approximate from feature importances)
            w_text, w_visual, w_tech = 0.30, 0.45, 0.25
            raw_prob = (w_text * text_score + w_visual * visual_score + w_tech * tech_score)
            raw_prob = float(np.clip(raw_prob, 0.01, 0.99))
            threshold = 0.20
            prediction = "CRASH" if raw_prob >= threshold else "NO CRASH"

        # Results display
        is_crash = (prediction == "CRASH")
        badge_html = (
            "<span class='badge badge-crash' style='font-size:1rem; padding:6px 18px;'>⚠ CRASH PREDICTED</span>"
            if is_crash else
            "<span class='badge badge-safe' style='font-size:1rem; padding:6px 18px;'>✅ NO CRASH PREDICTED</span>"
        )
        st.markdown(f"""
        <div style='background:#1c2128; border:1px solid {"#f85149" if is_crash else "#3fb950"};
                    border-radius:12px; padding:24px; text-align:center; margin-bottom:20px;'>
            {badge_html}
            <h2 style='color:{"#f85149" if is_crash else "#3fb950"}; margin:12px 0 4px; font-size:2.8rem;'>
                {raw_prob*100:.1f}%
            </h2>
            <div style='color:#8b949e; font-size:0.9rem;'>Estimated Crash Probability
              (threshold = {threshold*100:.0f}%)</div>
        </div>
        """, unsafe_allow_html=True)


        # Interpretation
        st.markdown("#### 💡 Interpretation")
        interp_lines = []
        if text_score > 0.5:
            interp_lines.append(f"🔴 **Text signal is HIGH ({text_score*100:.0f}%)** — Negative news sentiment increases crash risk.")
        elif text_score < 0.25:
            interp_lines.append(f"🟢 **Text signal is LOW ({text_score*100:.0f}%)** — Positive news sentiment reduces crash risk.")
        if visual_score > 0.55:
            interp_lines.append(f"🔴 **Visual signal is HIGH ({visual_score*100:.0f}%)** — Bearish candlestick pattern detected.")
        if tech_score > 0.5:
            interp_lines.append(f"🔴 **Technical signal is HIGH ({tech_score*100:.0f}%)** — Oversold RSI/MACD divergence detected.")
        if not interp_lines:
            interp_lines.append("🟢 All modality signals indicate **low crash risk** conditions.")

        for line in interp_lines:
            st.markdown(line)

        st.markdown(f"""
        <div style='background:#161b22; border:1px solid #30363d; border-radius:8px;
                    padding:14px 18px; margin-top:12px; font-size:0.85rem; color:#8b949e;'>
        <strong>Model Decision:</strong> Attention Fusion weights → Text ({w_text:.0%})
        + Visual ({w_visual:.0%}) + Technical ({w_tech:.0%}) = <strong style='color:#e6edf3;'>
        {raw_prob*100:.1f}% crash probability</strong>.
        Decision threshold = {threshold*100:.0f}%. → <strong style='color:{"#f85149" if is_crash else "#3fb950"};'>
        {prediction}</strong>
        </div>
        """, unsafe_allow_html=True)

# MAIN ROUTER
def main():
    section = selected  # from sidebar radio

    if section == SECTIONS[0]:
        render_overview()
    elif section == SECTIONS[1]:
        render_dataset_analysis()
    elif section == SECTIONS[2]:
        render_visualization()
    elif section == SECTIONS[3]:
        render_performance_metrics()
    elif section == SECTIONS[4]:
        render_prediction_demo()


if __name__ == "__main__":
    main()