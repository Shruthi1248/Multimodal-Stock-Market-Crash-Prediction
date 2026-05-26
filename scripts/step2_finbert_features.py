"""
Step 2 — FinBERT Sentiment Feature Extraction
Uses ProsusAI/finbert from HuggingFace to extract
768-dim sentiment embeddings from financial news headlines.

"""
import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(BASE_DIR, "datasets", "finbert_features.csv")

BATCH_SIZE = 16


def run_finbert(news_df: pd.DataFrame) -> pd.DataFrame:
    try:
        from transformers import BertTokenizer, BertModel
        import torch

        print(" Loading FinBERT (batched)...")
        tokenizer = BertTokenizer.from_pretrained("ProsusAI/finbert")
        model = BertModel.from_pretrained("ProsusAI/finbert")
        model.eval()

        texts = news_df['headline'].fillna('').tolist()
        embeddings = []

        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i+BATCH_SIZE]

            tokens = tokenizer(
                batch,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=128
            )

            with torch.no_grad():
                out = model(**tokens)

            cls = out.last_hidden_state[:, 0, :].numpy()
            embeddings.extend(cls)

        emb_arr = np.stack(embeddings)

        cols = [f'finbert_{i}' for i in range(emb_arr.shape[1])]
        emb_df = pd.DataFrame(emb_arr, columns=cols)
        emb_df.insert(0, 'date', news_df['date'].values)

        return emb_df

    except ImportError:
        print("Fallback TF-IDF mode...")
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD

        texts = news_df['headline'].fillna('').tolist()

        X = TfidfVectorizer(max_features=3000).fit_transform(texts)
        X = TruncatedSVD(n_components=100).fit_transform(X)

        df = pd.DataFrame(X)
        return df


def main():
    if os.path.exists(OUT_PATH):
        print(" FinBERT features exist — skipping")
        return

    news_path = os.path.join(BASE_DIR, "datasets", "financial_news.csv")
    news_df = pd.read_csv(news_path, parse_dates=['date'])

    feat_df = run_finbert(news_df)
    feat_df.to_csv(OUT_PATH, index=False)

    print(" FinBERT features saved")