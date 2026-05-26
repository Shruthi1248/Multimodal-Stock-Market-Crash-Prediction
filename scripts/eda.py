# IMPORT LIBRARIES

import os
import re
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    LabelEncoder
)

sns.set_style("darkgrid")


# CREATE OUTPUT FOLDERS

os.makedirs("plots", exist_ok=True)

os.makedirs("processed_data", exist_ok=True)

# LOAD DATASETS

stock_df = pd.read_csv(
    "./datasets/stock_prices.csv"
)

news_df = pd.read_csv(
    "./datasets/financial_news.csv"
)

technical_df = pd.read_csv(
    "./datasets/technical_indicators.csv"
)

# STOCK DATA EDA

print(" STOCK DATA EDA ")

print(stock_df.head())

print("\nDataset Info:")
print(stock_df.info())

print("\nMissing Values:")
print(stock_df.isnull().sum())

print("\nStatistical Summary:")
print(stock_df.describe())

# Convert Date

stock_df['date'] = pd.to_datetime(
    stock_df['date']
)

# Closing Price Trend

plt.figure(figsize=(12,6))

plt.plot(
    stock_df['date'],
    stock_df['close']
)

plt.title("Stock Closing Price Trend")

plt.xlabel("Date")

plt.ylabel("Close Price")

plt.tight_layout()

plt.savefig(
    "plots/stock_closing_price_trend.png"
)

plt.close()

# Daily Return Distribution

plt.figure(figsize=(8,5))

sns.histplot(
    stock_df['daily_return'],
    bins=30,
    kde=True
)

plt.title("Daily Return Distribution")

plt.tight_layout()

plt.savefig(
    "plots/daily_return_distribution.png"
)

plt.close()

# Correlation Heatmap

plt.figure(figsize=(10,7))

sns.heatmap(
    stock_df.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm'
)

plt.title("Stock Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    "plots/stock_correlation_heatmap.png"
)

plt.close()

# Outlier Detection

for col in ['close', 'volume']:

    plt.figure(figsize=(8,4))

    sns.boxplot(
        x=stock_df[col]
    )

    plt.title(f"{col} Outlier Detection")

    plt.tight_layout()

    plt.savefig(
        f"plots/{col}_outliers.png"
    )

    plt.close()

# NEWS DATA EDA

print(" NEWS DATA EDA ")

print(news_df.head())

print("\nMissing Values:")
print(news_df.isnull().sum())

# Sentiment Distribution

if 'sentiment_label' in news_df.columns:

    plt.figure(figsize=(6,4))

    sns.countplot(
        x=news_df['sentiment_label']
    )

    plt.title("Sentiment Distribution")

    plt.tight_layout()

    plt.savefig(
        "plots/news_sentiment_distribution.png"
    )

    plt.close()

# TECHNICAL DATA EDA

print(" TECHNICAL DATA EDA ")

print(technical_df.head())

print("\nMissing Values:")
print(technical_df.isnull().sum())

# RSI Distribution

if 'RSI' in technical_df.columns:

    plt.figure(figsize=(8,5))

    sns.histplot(
        technical_df['RSI'],
        bins=30,
        kde=True
    )

    plt.title("RSI Distribution")

    plt.tight_layout()

    plt.savefig(
        "plots/rsi_distribution.png"
    )

    plt.close()

# MACD Trend

if 'MACD' in technical_df.columns:

    plt.figure(figsize=(12,6))

    plt.plot(
        technical_df['MACD'],
        label='MACD'
    )

    plt.plot(
        technical_df['MACD_signal'],
        label='Signal'
    )

    plt.legend()

    plt.title("MACD Trend")

    plt.tight_layout()

    plt.savefig(
        "plots/macd_trend.png"
    )

    plt.close()

# STOCK DATA PREPROCESSING
print("\n STOCK DATA PREPROCESSED ")

# Missing Value Handling

stock_df = stock_df.ffill()

# FEATURE ENGINEERING

stock_df['price_change_pct'] = (
    (stock_df['close'] - stock_df['open'])
    / stock_df['open']
) * 100

stock_df['volatility'] = (
    (stock_df['high'] - stock_df['low'])
    / stock_df['open']
)

stock_df['ma_5'] = (
    stock_df['close']
    .rolling(5)
    .mean()
)

stock_df['momentum'] = (
    stock_df['close']
    - stock_df['close'].shift(5)
)

stock_df.dropna(inplace=True)

# OUTLIER REMOVAL

features = [
    'close',
    'volume',
    'volatility',
    'momentum'
]

for col in features:

    Q1 = stock_df[col].quantile(0.25)

    Q3 = stock_df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - (1.5 * IQR)

    upper = Q3 + (1.5 * IQR)

    stock_df = stock_df[
        (stock_df[col] >= lower)
        & (stock_df[col] <= upper)
    ]

# SCALING

scaler = StandardScaler()

scale_features = [
    'open',
    'high',
    'low',
    'close',
    'volume',
    'daily_return',
    'price_change_pct',
    'volatility',
    'ma_5',
    'momentum'
]

stock_df[scale_features] = scaler.fit_transform(
    stock_df[scale_features]
)

# NEWS DATA PREPROCESSING
print(" NEWS DATA PREPROCESSED ")

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'http\\S+', '', text)

    text = re.sub(r'[^a-zA-Z ]', '', text)

    text = re.sub(r'\\s+', ' ', text)

    return text.strip()

if 'headline' in news_df.columns:

    news_df['clean_headline'] = (
        news_df['headline']
        .apply(clean_text)
    )

if 'sentiment_label' in news_df.columns:

    encoder = LabelEncoder()

    news_df['sentiment_encoded'] = (
        encoder.fit_transform(
            news_df['sentiment_label']
        )
    )

# TECHNICAL DATA PREPROCESSING

print(" TECHNICAL DATA PREPROCESSED ")

technical_df = technical_df.bfill()

# Feature Engineering

if 'RSI' in technical_df.columns:

    technical_df['RSI_signal'] = (
        technical_df['RSI'].apply(
            lambda x:
            1 if x > 70
            else -1 if x < 30
            else 0
        )
    )

if 'MACD' in technical_df.columns:

    technical_df['MACD_trend'] = (
        technical_df['MACD']
        - technical_df['MACD_signal']
    )

# Scaling

numeric_cols = technical_df.select_dtypes(
    include=np.number
).columns

minmax = MinMaxScaler()

technical_df[numeric_cols] = (
    minmax.fit_transform(
        technical_df[numeric_cols]
    )
)

# SAVE PROCESSED FILES

stock_df.to_csv(
    "processed_data/stock_prices.csv",
    index=False
)

news_df.to_csv(
    "processed_data/financial_news.csv",
    index=False
)

technical_df.to_csv(
    "processed_data/technical_indicators.csv",
    index=False
)
print("\n EDA AND PREPROCESSING COMPLETED")