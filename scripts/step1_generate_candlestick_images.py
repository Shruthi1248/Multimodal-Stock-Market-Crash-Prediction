"""
Step 1 — Generate Candlestick Chart Images from OHLCV CSV
Each 20-day sliding window → one 224x224 PNG image.
Label: crash(1) or no-crash(0) based on crash_label column.

"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(BASE_DIR, "datasets", "candlestick_images")
os.makedirs(IMG_DIR, exist_ok=True)

WINDOW = 20       # days per chart image
IMG_SIZE = 224    # pixels (standard CNN input)


def draw_candlestick(ohlcv_window: pd.DataFrame, save_path: str, label: int):
    """Draw a candlestick chart for a window of OHLCV data and save as PNG."""
    fig, axes = plt.subplots(
        2, 1, figsize=(3.5, 3.5),
        gridspec_kw={'height_ratios': [3, 1]},
        dpi=64
    )
    ax_price, ax_vol = axes

    opens  = ohlcv_window['open'].values
    highs  = ohlcv_window['high'].values
    lows   = ohlcv_window['low'].values
    closes = ohlcv_window['close'].values
    vols   = ohlcv_window['volume'].values
    xs     = np.arange(len(ohlcv_window))

    # Candlestick bodies
    for i, (o, h, l, c) in enumerate(zip(opens, highs, lows, closes)):
        color = '#e74c3c' if c < o else '#2ecc71'
        body_bot = min(o, c)
        body_h   = abs(c - o) if abs(c - o) > 0 else (h - l) * 0.01

        # Wick
        ax_price.plot([i, i], [l, h], color=color, linewidth=0.8, zorder=1)
        # Body
        rect = plt.Rectangle(
            (i - 0.35, body_bot), 0.7, body_h,
            color=color, zorder=2
        )
        ax_price.add_patch(rect)

    # Volume bars 
    vol_colors = ['#e74c3c' if closes[i] < opens[i] else '#2ecc71'
                  for i in range(len(xs))]
    ax_vol.bar(xs, vols, color=vol_colors, width=0.7, alpha=0.8)

    # Styling 
    for ax in axes:
        ax.set_facecolor('#1a1a2e')
        ax.tick_params(colors='#aaaaaa', labelsize=5)
        for spine in ax.spines.values():
            spine.set_edgecolor('#444444')

    fig.patch.set_facecolor('#1a1a2e')
    ax_price.set_xlim(-1, len(xs))
    ax_price.set_ylabel('Price', color='#aaaaaa', fontsize=5)
    ax_vol.set_ylabel('Vol', color='#aaaaaa', fontsize=5)
    ax_vol.set_xlim(-1, len(xs))

    title_color = '#e74c3c' if label == 1 else '#2ecc71'
    title_text  = '⚠ CRASH' if label == 1 else '✓ STABLE'
    ax_price.set_title(title_text, color=title_color, fontsize=7, fontweight='bold')

    plt.tight_layout(pad=0.3)
    plt.savefig(save_path, dpi=64, bbox_inches='tight',
                facecolor='#1a1a2e')
    plt.close(fig)


def generate_images(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=['date'])
    df = df.dropna(subset=['open', 'high', 'low', 'close', 'volume'])
    df = df.reset_index(drop=True)

    records = []
    n = len(df)

    print(f"Generating candlestick images (window={WINDOW}, total rows={n})")

    for i in range(n - WINDOW):
        label = int(df.iloc[i + WINDOW]['crash_label'])
        img_name = f"img_{i:05d}_label{label}.png"
        img_path = os.path.join(IMG_DIR, img_name)

        if os.path.exists(img_path):
            records.append({'image_path': img_path, 'label': label, 'window_start': i})
            continue

        window = df.iloc[i: i + WINDOW]
        draw_candlestick(window, img_path, label)

        records.append({'image_path': img_path, 'label': label, 'window_start': i})

    labels_df = pd.DataFrame(records)
    labels_csv = os.path.join(BASE_DIR, "datasets", "image_labels.csv")
    labels_df.to_csv(labels_csv, index=False)

    print(f" Images ready: {len(labels_df)}")
    return labels_df


if __name__ == "__main__":
    csv_path = os.path.join(BASE_DIR, "datasets", "stock_prices.csv")
    labels_df = generate_images(csv_path)
    print("\nStep 1 complete. Run step2 next.")

def main():
    csv_path = os.path.join(BASE_DIR, "datasets", "stock_prices.csv")
    labels_df = generate_images(csv_path)
    print("\nStep 1 completed")
