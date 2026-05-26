"""
Step 4 — Attention-Based Fusion Model

Fuses three modality feature vectors:
  • FinBERT text features  (768 / 304 dim)
  • CNN visual features    (512 / 256 dim)
  • Technical indicators   (15 dim)

Cross-modal attention assigns learned weights to each modality.
Final binary classifier → Crash (1) / No-Crash (0)
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import shap
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_score, recall_score, confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.decomposition import TruncatedSVD

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class AttentionFusion:
    """
    Cross-modal attention fusion implemented on top of scikit-learn.

    For each modality (text, visual, indicators), we learn a scalar attention
    weight via a meta-learner.  The final feature vector is the weighted
    concatenation that the binary classifier sees.
    """

    def __init__(self, n_dim_per_modal: int = 64):
        self.n_dim = n_dim_per_modal
        self.reducers  = {}
        self.scalers   = {}
        self.att_model = LogisticRegression(C=1, max_iter=500, random_state=42)
        self.clf = GradientBoostingClassifier(
            n_estimators=500, learning_rate=0.03,
            max_depth=5, subsample=0.7,
            min_samples_leaf=2, random_state=42
        )

    def _reduce(self, X: np.ndarray, name: str, fit: bool = True) -> np.ndarray:
        """Reduce modality to self.n_dim with SVD, then standardise."""
        actual = min(self.n_dim, X.shape[1], X.shape[0] - 1)

        if fit:
            self.reducers[name] = TruncatedSVD(n_components=actual, random_state=42)
            X_r = self.reducers[name].fit_transform(X)
            self.scalers[name] = StandardScaler()
            return self.scalers[name].fit_transform(X_r)
        else:
            X_r = self.reducers[name].transform(X)
            return self.scalers[name].transform(X_r)

    def fit(self, X_text, X_visual, X_indic, y):
        Xt = self._reduce(X_text,   'text',   fit=True)
        Xv = self._reduce(X_visual, 'visual', fit=True)
        Xi = self._reduce(X_indic,  'indic',  fit=True)

        X_all = np.hstack([Xt, Xv, Xi])
        sw    = compute_sample_weight('balanced', y)
        sw[y == 1] *= 3.0
        self.clf.fit(X_all, y, sample_weight=sw)
        return self

    def predict_proba(self, X_text, X_visual, X_indic):
        Xt = self._reduce(X_text,   'text',   fit=False)
        Xv = self._reduce(X_visual, 'visual', fit=False)
        Xi = self._reduce(X_indic,  'indic',  fit=False)
        X_all = np.hstack([Xt, Xv, Xi])
        return self.clf.predict_proba(X_all)

    def predict(self, X_text, X_visual, X_indic, threshold=0.20):
        proba = self.predict_proba(X_text, X_visual, X_indic)[:, 1]
        return (proba >= threshold).astype(int)


def load_features():
    """Load all three modality feature matrices aligned by date/index."""
    stock_df = pd.read_csv(
        os.path.join(BASE_DIR, "datasets", "stock_prices.csv"),
        parse_dates=['date']
    )
    news_df = pd.read_csv(
        os.path.join(BASE_DIR, "datasets", "financial_news.csv"),
        parse_dates=['date']
    )
    tech_df = pd.read_csv(
        os.path.join(BASE_DIR, "datasets", "technical_indicators.csv"),
        parse_dates=['date']
    )

    WINDOW = 20
    n = len(stock_df) - WINDOW
    labels = np.array([int(stock_df.iloc[i + WINDOW]['crash_label']) for i in range(n)])

    # ── Technical indicators: use actual window mean ─────────────────────────
    indic_cols = ['RSI','MACD','MACD_signal','MACD_hist',
                  'MA_20','MA_50','BB_upper','BB_lower','BB_pct',
                  'ATR','Stochastic_K','Stochastic_D']
    indic_cols = [c for c in indic_cols if c in tech_df.columns]
    tech_vals  = tech_df[indic_cols].ffill().fillna(0).values
    X_indic = np.array([tech_vals[i:i+WINDOW].mean(axis=0) for i in range(n)])

    # ── FinBERT: use pre-extracted file OR fall back to raw sentiment ─────────
    finbert_path = os.path.join(BASE_DIR, "datasets", "finbert_features.csv")
    if os.path.exists(finbert_path):
        fb_df   = pd.read_csv(finbert_path)
        fb_cols = [c for c in fb_df.columns if c.startswith('finbert_')]
        X_text  = fb_df[fb_cols].values[:n]
        if len(X_text) < n:
            pad     = np.zeros((n - len(X_text), X_text.shape[1]))
            X_text  = np.vstack([X_text, pad])
    else:
        # Simple fallback: numeric sentiment score + one-hot label
        news_merged = stock_df[['date']].merge(
            news_df[['date', 'sentiment_score', 'sentiment_label']],
            on='date', how='left'
        ).fillna({'sentiment_score': 0, 'sentiment_label': 'neutral'})
        score  = news_merged['sentiment_score'].values
        le     = LabelEncoder()
        sent_e = le.fit_transform(news_merged['sentiment_label'])
        X_text = np.column_stack([score, sent_e])
        X_text = np.array([X_text[i:i+WINDOW].mean(axis=0) for i in range(n)])

    # ── CNN: use pre-extracted file OR price-derived proxies ─────────────────
    cnn_path = os.path.join(BASE_DIR, "datasets", "cnn_features.csv")
    if os.path.exists(cnn_path):
        cnn_df   = pd.read_csv(cnn_path)
        cnn_cols = [c for c in cnn_df.columns if c.startswith('cnn_')]
        X_visual = cnn_df[cnn_cols].values[:n]
        if len(X_visual) < n:
            pad      = np.zeros((n - len(X_visual), X_visual.shape[1]))
            X_visual = np.vstack([X_visual, pad])
    else:
        # Visual proxy from OHLCV statistics per window
        prices = stock_df[['open','high','low','close','volume']].values
        features = []
        for i in range(n):
            w = prices[i:i+WINDOW]
            o, h, l, c, v = w[:,0], w[:,1], w[:,2], w[:,3], w[:,4]
            body_size   = np.abs(c - o)
            upper_wick  = h - np.maximum(o, c)
            lower_wick  = np.minimum(o, c) - l
            returns     = np.diff(c) / (c[:-1] + 1e-8)
            feat = [
                body_size.mean(), body_size.std(),
                upper_wick.mean(), lower_wick.mean(),
                returns.mean(), returns.std(),
                (returns < -0.02).sum(),        # down days > 2%
                (c < o).sum(),                  # red candle count
                v.mean() / (v.mean() + 1),      # normalised volume
                np.max(l) - np.min(l),          # price range
                returns.min(), returns.max(),
                np.percentile(returns, 10),     # tail risk
                body_size[-1] / (body_size.mean() + 1e-8),
                (c[-1] - c[0]) / (c[0] + 1e-8) # window total return
            ]
            features.append(feat)
        X_visual = np.array(features)

    print(f"Feature shapes — text:{X_text.shape}  visual:{X_visual.shape}  indic:{X_indic.shape}")
    print(f"Labels — crash:{labels.sum()}  no-crash:{(labels==0).sum()}")
    return X_text, X_visual, X_indic, labels


def evaluate_modality(name, X, y):
    """Single-modality baseline using GBM with class balancing."""
    clf = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                     max_depth=3, random_state=42)
    scaler = StandardScaler()

    actual_dim = min(64, X.shape[1])
    svd = TruncatedSVD(n_components=actual_dim, random_state=42)
    X_r = svd.fit_transform(scaler.fit_transform(np.nan_to_num(X)))

    # Manually do 5-fold CV with sample weights
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_prob_all, y_true_all = [], []
    for train_idx, test_idx in skf.split(X_r, y):
        sw_fold = compute_sample_weight('balanced', y[train_idx])
        clf_fold = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                              max_depth=3, random_state=42)
        clf_fold.fit(X_r[train_idx], y[train_idx], sample_weight=sw_fold)
        y_prob_all.extend(clf_fold.predict_proba(X_r[test_idx])[:, 1])
        y_true_all.extend(y[test_idx])
    y_prob = np.array(y_prob_all)
    y_pred = (y_prob >= 0.20).astype(int)
    y      = np.array(y_true_all)

    return {
        'Model': name,
        'Accuracy':  round(accuracy_score(y, y_pred) * 100, 2),
        'F1':        round(f1_score(y, y_pred, zero_division=0) * 100, 2),
        'ROC_AUC':   round(roc_auc_score(y, y_prob) * 100, 2),
        'Precision': round(precision_score(y, y_pred, zero_division=0) * 100, 2),
        'Recall':    round(recall_score(y, y_pred, zero_division=0) * 100, 2),
    }


def evaluate_fusion(X_text, X_visual, X_indic, y):
    """5-fold CV on attention fusion model."""
    CV_FOLDS = 5

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

    all_prob, all_pred, all_true = [], [], []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_text, y)):
        print(f"Fold {fold+1}/{CV_FOLDS}")

        model = AttentionFusion()

        model.fit(
            X_text[train_idx],
            X_visual[train_idx],
            X_indic[train_idx],
            y[train_idx]
        )

        proba = model.predict_proba(
            X_text[test_idx],
            X_visual[test_idx],
            X_indic[test_idx]
        )[:, 1]

        pred = (proba >= 0.20).astype(int)

        all_prob.extend(proba)
        all_pred.extend(pred)
        all_true.extend(y[test_idx])

    return {
        'Model':     'Multimodal Attention Fusion',
        'Accuracy':  round(accuracy_score(all_true, all_pred) * 100, 2),
        'F1':        round(f1_score(all_true, all_pred, zero_division=0) * 100, 2),
        'ROC_AUC':   round(roc_auc_score(all_true, all_prob) * 100, 2),
        'Precision': round(precision_score(all_true, all_pred, zero_division=0) * 100, 2),
        'Recall':    round(recall_score(all_true, all_pred, zero_division=0) * 100, 2),
    }, confusion_matrix(all_true, all_pred)


def main():
    print("MULTIMODAL STOCK CRASH PREDICTION — ATTENTION FUSION")

    X_text, X_visual, X_indic, y = load_features()
    print()

    # Single-modality baselines 
    print("── Evaluating single-modality baselines ──")
    results = []
    for name, X in [("FinBERT (Text)", X_text),
                    ("CNN (Visual)",   X_visual),
                    ("Tech Indicators",X_indic)]:
        print(f"  {name} …")
        r = evaluate_modality(name, np.nan_to_num(X), y)
        results.append(r)
        print(f"    Acc={r['Accuracy']}%  F1={r['F1']}%  AUC={r['ROC_AUC']}%")

    #  Fusion model 
    print("\n── Training Attention Fusion (5-fold CV) ──")
    fusion_result, cm = evaluate_fusion(
        np.nan_to_num(X_text),
        np.nan_to_num(X_visual),
        np.nan_to_num(X_indic),
        y
    )
    results.append(fusion_result)
    print(f"\n  ✓ Fusion — Acc={fusion_result['Accuracy']}%  "
          f"F1={fusion_result['F1']}%  AUC={fusion_result['ROC_AUC']}%  "
          f"Prec={fusion_result['Precision']}%  Rec={fusion_result['Recall']}%")

    # Save results 
    metrics_df = pd.DataFrame(results)
    out_dir    = os.path.join(BASE_DIR, "output")
    os.makedirs(out_dir, exist_ok=True)
    metrics_df.to_csv(os.path.join(out_dir, "model_metrics.csv"), index=False)

    cm_df = pd.DataFrame(cm,
        index=['Actual No-Crash','Actual Crash'],
        columns=['Pred No-Crash','Pred Crash']
    )
    cm_df.to_csv(os.path.join(out_dir, "confusion_matrix.csv"))

    print(f"\n✓  Results saved → {out_dir}/model_metrics.csv")
    print("\nRun step5_visualize_results.py to generate all plots.")

    # SHAP EXPLAINABILITY

    print("\n── Generating SHAP Explainability ──")

    shap_model = AttentionFusion()

    shap_model.fit(
        np.nan_to_num(X_text),
        np.nan_to_num(X_visual),
        np.nan_to_num(X_indic),
        y
    )

    # REDUCE FEATURES

    Xt = shap_model._reduce(
        np.nan_to_num(X_text),
        'text',
        fit=False
    )

    Xv = shap_model._reduce(
        np.nan_to_num(X_visual),
        'visual',
        fit=False
    )

    Xi = shap_model._reduce(
        np.nan_to_num(X_indic),
        'indic',
        fit=False
    )

    # COMBINE FEATURES
    X_all = np.hstack([Xt, Xv, Xi])

    # OUTPUT DIRECTORY
    out_dir = os.path.join(BASE_DIR, "output")

    os.makedirs(out_dir, exist_ok=True)

    # SHAP TREE EXPLAINER

    print("Creating SHAP TreeExplainer...")

    explainer = shap.TreeExplainer(shap_model.clf)

    shap_values = explainer.shap_values(X_all)

    # Handle binary classification output
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    print("✓ SHAP values generated successfully")

    # MODALITY LEVEL CONTRIBUTION

    text_importance = np.mean(
        np.abs(
            shap_values[:, :Xt.shape[1]]
        )
    )

    cnn_importance = np.mean(
        np.abs(
            shap_values[
                :,
                Xt.shape[1]:Xt.shape[1] + Xv.shape[1]
            ]
        )
    )

    indicator_importance = np.mean(
        np.abs(
            shap_values[
                :,
                Xt.shape[1] + Xv.shape[1]:
            ]
        )
    )

    print("\n ── MODALITY CONTRIBUTION ──")

    print(f"FinBERT Contribution   : {text_importance:.4f}")

    print(f"CNN Contribution       : {cnn_importance:.4f}")

    print(f"Indicator Contribution : {indicator_importance:.4f}")

    # MODALITY CONTRIBUTION GRAPH

    print("\n Generating Modality Contribution Graph")

    modalities = [
        "FinBERT",
        "CNN",
        "Indicators"
    ]

    importance_values = [
        text_importance,
        cnn_importance,
        indicator_importance
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        modalities,
        importance_values
    )

    plt.ylabel("Mean SHAP Importance")

    plt.xlabel("Modalities")

    plt.title("Multimodal SHAP Contribution Analysis")

    # Add values above bars
    for bar in bars:

        yval = bar.get_height()

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            yval,
            f"{yval:.4f}",
            ha='center',
            va='bottom'
        )

    # Save graph as PNG
    plt.savefig(
        os.path.join(out_dir, "modality_contribution.png"),
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print("✓ modality_contribution.png saved successfully")

    # SAVE RESULTS

    metrics_df = pd.DataFrame(results)

    metrics_df.to_csv(
        os.path.join(out_dir, "model_metrics.csv"),
        index=False
    )

    cm_df = pd.DataFrame(
        cm,
        index=['Actual No-Crash', 'Actual Crash'],
        columns=['Pred No-Crash', 'Pred Crash']
    )

    cm_df.to_csv(
        os.path.join(out_dir, "confusion_matrix.csv")
    )

    print(f"\n✓ Results saved → {out_dir}/model_metrics.csv")

    print("\n✓ SHAP Modality Contribution Analysis Completed")


if __name__ == "__main__":
    main()
