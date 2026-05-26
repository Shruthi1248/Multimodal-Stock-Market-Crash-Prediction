# Helper Functions for Streamlit Dashboard
import os
import glob
import pandas as pd
import numpy as np
from PIL import Image
import streamlit as st

# BASE DIRECTORY
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# DATA LOADING FUNCTIONS
@st.cache_data(show_spinner=False)
def load_csv_file(folder, filename, parse_dates=None):
    """
    Generic CSV Loader
    """
    path = os.path.join(BASE_DIR, folder, filename)

    try:
        df = pd.read_csv(path, parse_dates=parse_dates)
        return df

    except FileNotFoundError:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_stock_prices():
    return load_csv_file(
        "datasets",
        "stock_prices.csv",
        parse_dates=["date"]
    )


@st.cache_data(show_spinner=False)
def load_technical_indicators():
    return load_csv_file(
        "datasets",
        "technical_indicators.csv",
        parse_dates=["date"]
    )


@st.cache_data(show_spinner=False)
def load_news():
    return load_csv_file(
        "datasets",
        "financial_news.csv",
        parse_dates=["date"]
    )


@st.cache_data(show_spinner=False)
def load_image_labels():
    return load_csv_file(
        "datasets",
        "image_labels.csv"
    )


@st.cache_data(show_spinner=False)
def load_model_metrics():
    """
    Load saved model metrics
    """

    path = os.path.join(BASE_DIR, "output", "model_metrics.csv")

    try:
        df = pd.read_csv(path)

        df.columns = [c.strip() for c in df.columns]

        return df

    except FileNotFoundError:

        return pd.DataFrame({
            "Model": [
                "FinBERT",
                "CNN",
                "Technical Indicators",
                "Fusion Model"
            ],
            "Accuracy": [19.18, 83.67, 34.90, 90.92],
            "F1": [28.52, 62.62, 27.66, 75.35],
            "ROC_AUC": [46.43, 92.14, 60.24, 94.29],
            "Precision": [16.77, 51.15, 17.04, 69.74],
            "Recall": [95.18, 80.72, 73.49, 81.93],
        })


@st.cache_data(show_spinner=False)
def load_confusion_matrix():

    path = os.path.join(BASE_DIR, "output", "confusion_matrix.csv")

    try:
        df = pd.read_csv(path, index_col=0)
        return df

    except FileNotFoundError:

        return pd.DataFrame(
            [[755, 59],
             [30, 136]],

            index=[
                "Actual No-Crash",
                "Actual Crash"
            ],

            columns=[
                "Pred No-Crash",
                "Pred Crash"
            ]
        )

# IMAGE LOADING FUNCTIONS

@st.cache_data(show_spinner=False)
def load_candlestick_images(n=8):

    img_dir = os.path.join(
        BASE_DIR,
        "datasets",
        "candlestick_images"
    )

    if not os.path.isdir(img_dir):
        return [], []

    crash_images = sorted(
        glob.glob(
            os.path.join(img_dir, "*label1.png")
        )
    )[:n]

    no_crash_images = sorted(
        glob.glob(
            os.path.join(img_dir, "*label0.png")
        )
    )[:n]

    return crash_images, no_crash_images


@st.cache_data(show_spinner=False)
def load_saved_plots():

    plots_dir = os.path.join(BASE_DIR, "plots")

    plot_files = {
        "candlestick_gallery":
            "01_candlestick_gallery.png",

        "metric_comparison":
            "02_metric_comparison.png",

        "roc_curves":
            "03_roc_curves.png",

        "confusion_matrix":
            "04_confusion_matrix.png",

        "attention_weights":
            "05_attention_weights_and_gains.png",

        "price_crash_markers":
            "06_price_with_crash_markers.png",
    }

    result = {}

    for key, filename in plot_files.items():

        filepath = os.path.join(
            plots_dir,
            filename
        )

        if os.path.exists(filepath):

            result[key] = Image.open(filepath)

    return result

# METRIC CARD HTML

def metric_card(
    value,
    label,
    color_class="clr-blue",
    delta=None,
    suffix="%"
):

    delta_html = ""

    if delta:
        delta_html = f"""
        <div class='metric-delta {color_class}'>
            {delta}
        </div>
        """

    return f"""
    <div class='metric-card'>

        <div class='metric-value {color_class}'>
            {value}{suffix}
        </div>

        <div class='metric-label'>
            {label}
        </div>

        {delta_html}

    </div>
    """

# PLOTLY THEME

PLOTLY_LAYOUT = dict(

    paper_bgcolor="rgba(0,0,0,0)",

    plot_bgcolor="#1c2128",

    font=dict(
        family="Inter, sans-serif",
        color="#e6edf3",
        size=12
    ),

    xaxis=dict(
        gridcolor="#30363d",
        linecolor="#30363d",
        zerolinecolor="#30363d"
    ),

    yaxis=dict(
        gridcolor="#30363d",
        linecolor="#30363d",
        zerolinecolor="#30363d"
    ),

    legend=dict(
        bgcolor="rgba(28,33,40,0.85)",
        bordercolor="#30363d",
        borderwidth=1
    ),

    margin=dict(
        l=50,
        r=20,
        t=50,
        b=50
    ),
)

# COLOR PALETTE

COLORS = {

    "crash": "#f85149",

    "no_crash": "#3fb950",

    "text": "#79c0ff",

    "visual": "#bc8cff",

    "indic": "#d29922",

    "fusion": "#58a6ff",

    "neutral": "#8b949e",
}