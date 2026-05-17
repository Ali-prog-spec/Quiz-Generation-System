"""
PREPROCESSING MODULE
Data loading, cleaning, feature extraction for MCQ Question Generation.
"""

import os
import re
import time
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
import joblib

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(__file__) if "__file__" in globals() else os.getcwd()
DEFAULT_RAW = BASE_DIR
DEFAULT_PROCESSED = os.path.join(BASE_DIR, "processed")

# ── CONSTANTS ─────────────────────────────────────────────────────
STOPS = frozenset({
    "a", "an", "the", "is", "it", "its", "was", "are", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would", "can", "could",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "this", "that",
    "and", "but", "or", "not", "i", "you", "he", "she", "we", "they",
    "my", "your", "his", "our", "their", "s", "t"
})

_PUNCT = re.compile(r"[^a-z0-9\s]")
_SPACE = re.compile(r"\s+")


# ── TEXT UTILITIES ────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Lowercase, remove punctuation, normalize spaces."""
    text = str(text).lower()
    text = _PUNCT.sub(" ", text)
    text = _SPACE.sub(" ", text)
    return text.strip()


def split_sentences(text: str):
    """Split text into sentences with at least 4 words."""
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.split()) >= 4]


def tokenize(text: str):
    """Simple tokenizer used by Model B."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def remove_stopwords(tokens):
    """Remove common function words from a token list."""
    return [t for t in tokens if t not in STOPS and len(t) > 1]


def sentence_keyword_overlap(sentence: str, question: str) -> float:
    """Content-word overlap between a sentence and a question."""
    s_words = set(remove_stopwords(tokenize(sentence)))
    q_words = set(remove_stopwords(tokenize(question)))
    if not q_words:
        return 0.0
    return len(s_words & q_words) / len(q_words)


class FeatureEngineering:
    """One-hot/binary bag-of-words features for Model B compatibility."""

    def __init__(self, max_features=20000):
        self.vectorizer = CountVectorizer(max_features=max_features, binary=True)

    def fit(self, texts):
        self.vectorizer.fit([str(t) for t in texts])
        return self

    def transform_ohe(self, texts):
        return self.vectorizer.transform([str(t) for t in texts])

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        joblib.dump(self, os.path.join(path, "feature_engineering.pkl"))

    @staticmethod
    def load(path):
        return joblib.load(os.path.join(path, "feature_engineering.pkl"))


def load_race_dataset(data_dir=None):
    """
    Load RACE-format data.  Preference order:
      1. train.csv / val.csv / test.csv  (if all three exist)
      2. dev_cleaned.csv                 (produced by eda.py)
      3. dev.csv                         (raw fallback)
    If only a single file is available it is split reproducibly.
    """
    if data_dir is None:
        data_dir = DEFAULT_RAW
    candidates = {
        "train": os.path.join(data_dir, "train.csv"),
        "val":   os.path.join(data_dir, "val.csv"),
        "test":  os.path.join(data_dir, "test.csv"),
    }
    if all(os.path.exists(p) for p in candidates.values()):
        return tuple(pd.read_csv(candidates[k]) for k in ("train", "val", "test"))

    # Prefer EDA-cleaned file, fall back to raw
    cleaned_path = os.path.join(data_dir, "dev_cleaned.csv")
    raw_path     = os.path.join(data_dir, "dev.csv")
    csv_path     = cleaned_path if os.path.exists(cleaned_path) else raw_path
    if csv_path == cleaned_path:
        print("  [preprocessing] Using EDA-cleaned file: dev_cleaned.csv")
    else:
        print("  [preprocessing] dev_cleaned.csv not found — using dev.csv (run eda.py first)")

    df = pd.read_csv(csv_path)
    df["answer"] = df["answer"].astype(str).str.strip().str.upper()
    df = df[df["answer"].isin(list("ABCD"))].dropna(subset=["article", "question", "A", "B", "C", "D"])
    train_df, temp_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df["answer"])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df["answer"])
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def expand_options(df):
    """Expand each MCQ row into four option rows."""
    rows = []
    for _, row in df.iterrows():
        for opt in list("ABCD"):
            rows.append({
                "article": row["article"],
                "question": row["question"],
                "option": row[opt],
                "opt_letter": opt,
                "label": int(row["answer"] == opt),
            })
    return pd.DataFrame(rows)


def run_preprocessing_pipeline(data_dir=None, processed_dir=None):
    """Build Model B one-hot features and save processed expanded splits."""
    if processed_dir is None:
        processed_dir = DEFAULT_PROCESSED
    os.makedirs(processed_dir, exist_ok=True)

    train_df, val_df, test_df = load_race_dataset(data_dir)
    train_exp, val_exp, test_exp = expand_options(train_df), expand_options(val_df), expand_options(test_df)
    train_exp.to_csv(os.path.join(processed_dir, "train_expanded.csv"), index=False)
    val_exp.to_csv(os.path.join(processed_dir, "val_expanded.csv"), index=False)
    test_exp.to_csv(os.path.join(processed_dir, "test_expanded.csv"), index=False)

    fe = FeatureEngineering()
    fe.fit((train_df["article"].astype(str) + " " + train_df["question"].astype(str)).tolist())
    return train_exp, val_exp, test_exp, fe


# ── LEXICAL FEATURES ──────────────────────────────────────────────
def get_lexical_features(article: str, question: str, option: str) -> np.ndarray:
    """10 handcrafted lexical overlap features."""
    w_a = set(article.split()) - STOPS
    w_q = set(question.split()) - STOPS
    w_o = set(option.split()) - STOPS

    def jaccard(s1, s2):
        return len(s1 & s2) / (len(s1 | s2) + 1e-9)

    def containment(s1, s2):
        return len(s1 & s2) / (len(s1) + 1e-9)

    aq = jaccard(w_a, w_q)
    ao = jaccard(w_a, w_o)
    qo = jaccard(w_q, w_o)

    return np.array([
        aq, ao, qo,
        len(article.split()) / 200.0,
        len(question.split()) / 30.0,
        len(option.split()) / 30.0,
        containment(w_q, w_a),
        containment(w_o, w_a),
        containment(w_o, w_q),
        len(w_q ^ w_o) / (len(w_q | w_o) + 1e-9),
    ], dtype=np.float32)


# ── DATA PROCESSOR ────────────────────────────────────────────────
class DataProcessor:
    """Load, clean, split, and featurize the RACE-format CSV."""

    OPTIONS = list("ABCD")

    def __init__(self, csv_path: str, test_size=0.15, val_size=0.1, random_state=42):
        self.csv_path = csv_path
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.df = None
        self.tfidf = None

    # ── public API ────────────────────────────────────────────────
    def load_and_clean(self) -> pd.DataFrame:
        print("[1/4] Loading CSV ...", end=" ", flush=True)
        t0 = time.time()
        df = pd.read_csv(self.csv_path)
        print(f"[OK] {len(df):,} rows ({time.time()-t0:.1f}s)")

        print("[2/4] Cleaning text ...", end=" ", flush=True)
        t0 = time.time()
        for col in ["article", "question", "A", "B", "C", "D"]:
            if col in df.columns:
                df[col] = df[col].apply(clean_text)
        df["answer"] = df["answer"].astype(str).str.strip().str.upper()
        df = df[df["answer"].isin(self.OPTIONS)].dropna(
            subset=["article", "question", "A", "B", "C", "D"]
        ).reset_index(drop=True)
        self.df = df
        print(f"[OK] {len(df):,} rows ({time.time()-t0:.1f}s)")
        return df

    def split(self):
        """Return (train_df, val_df, test_df)."""
        print("[3/4] Splitting train/val/test ...", end=" ", flush=True)
        tr_tmp, te = train_test_split(
            self.df, test_size=self.test_size,
            random_state=self.random_state, stratify=self.df["answer"]
        )
        val_ratio = self.val_size / (1 - self.test_size)
        tr, va = train_test_split(
            tr_tmp, test_size=val_ratio,
            random_state=self.random_state, stratify=tr_tmp["answer"]
        )
        print(f"[OK] tr={len(tr):,}  va={len(va):,}  te={len(te):,}")
        return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)

    def build_features(self, tr_df, va_df, te_df, article_chars=400):
        """
        Build TF-IDF + lexical features.
        Returns (X_tr, y_tr), (X_va, y_va), (X_te, y_te), expanded test_df
        Each X has shape (N*4, features).
        """
        print("[4/4] Building features ...")

        def _expand(df):
            rows = []
            for _, row in df.iterrows():
                for opt in self.OPTIONS:
                    rows.append({
                        "article": row["article"][:article_chars],
                        "question": row["question"],
                        "option": row[opt],
                        "opt_letter": opt,
                        "label": int(row["answer"] == opt),
                        "orig_answer": row["answer"],
                    })
                    for c in self.OPTIONS:
                        rows[-1][c] = row[c]         # keep all options for generation
            return pd.DataFrame(rows)

        tr_exp = _expand(tr_df)
        va_exp = _expand(va_df)
        te_exp = _expand(te_df)

        # ── TF-IDF on (article + question + option) ───────────────
        def _concat(exp):
            return (exp["article"] + " " + exp["article"] + " " +
                    exp["question"] + " " + exp["option"]).tolist()

        print("  • Fitting TF-IDF ...", end=" ", flush=True)
        t0 = time.time()
        self.tfidf = TfidfVectorizer(
            max_features=15000,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            norm="l2",
        )
        X_tr_tfidf = self.tfidf.fit_transform(_concat(tr_exp))
        X_va_tfidf = self.tfidf.transform(_concat(va_exp))
        X_te_tfidf = self.tfidf.transform(_concat(te_exp))
        print(f"[OK] shape={X_tr_tfidf.shape}  ({time.time()-t0:.1f}s)")

        print("  â€¢ TF-IDF cosine features ...", end=" ", flush=True)
        t0 = time.time()

        def _row_cos(A, B):
            return np.asarray(A.multiply(B).sum(axis=1)).ravel()

        def _cos(exp):
            article = self.tfidf.transform(exp["article"].tolist())
            question = self.tfidf.transform(exp["question"].tolist())
            option = self.tfidf.transform(exp["option"].tolist())
            aq_text = self.tfidf.transform((exp["article"] + " " + exp["question"]).tolist())
            ao_text = self.tfidf.transform((exp["article"] + " " + exp["option"]).tolist())
            qo_text = self.tfidf.transform((exp["question"] + " " + exp["option"]).tolist())
            return np.vstack([
                _row_cos(article, question),
                _row_cos(article, option),
                _row_cos(question, option),
                _row_cos(aq_text, option),
                _row_cos(ao_text, question),
                _row_cos(article, qo_text),
            ]).T.astype(np.float32)

        cos_tr = _cos(tr_exp)
        cos_va = _cos(va_exp)
        cos_te = _cos(te_exp)
        print(f"[OK] ({time.time()-t0:.1f}s)")

        # ── Lexical features ──────────────────────────────────────
        print("  • Lexical features ...", end=" ", flush=True)
        t0 = time.time()

        def _lex(exp):
            return np.array([
                get_lexical_features(r["article"], r["question"], r["option"])
                for _, r in exp.iterrows()
            ], dtype=np.float32)

        lex_tr = _lex(tr_exp)
        lex_va = _lex(va_exp)
        lex_te = _lex(te_exp)
        print(f"[OK] ({time.time()-t0:.1f}s)")

        # ── Combine ───────────────────────────────────────────────
        X_tr = hstack([X_tr_tfidf, csr_matrix(lex_tr), csr_matrix(cos_tr)])
        X_va = hstack([X_va_tfidf, csr_matrix(lex_va), csr_matrix(cos_va)])
        X_te = hstack([X_te_tfidf, csr_matrix(lex_te), csr_matrix(cos_te)])

        y_tr = tr_exp["label"].values
        y_va = va_exp["label"].values
        y_te = te_exp["label"].values

        return (X_tr, y_tr), (X_va, y_va), (X_te, y_te), te_exp


# ══════════════════════════════════════════════════════════════════
# Standalone entry-point
# Run:  python preprocessing.py
# This pre-generates processed/ CSVs + feature_engineering.pkl so
# model_b.py can load them on subsequent runs without rebuilding.
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys
    print("=" * 55)
    print("  PREPROCESSING PIPELINE (standalone)")
    print("=" * 55)
    data_dir      = BASE_DIR
    processed_dir = DEFAULT_PROCESSED
    model_b_dir   = os.path.join(BASE_DIR, "models", "model_b", "traditional")
    os.makedirs(model_b_dir, exist_ok=True)

    print(f"\n  data_dir      : {data_dir}")
    print(f"  processed_dir : {processed_dir}")
    print(f"  model_b_dir   : {model_b_dir}\n")

    train_exp, val_exp, test_exp, fe = run_preprocessing_pipeline(data_dir, processed_dir)

    # Save FeatureEngineering to model_b dir so model_b.py can load it
    fe.save(model_b_dir)
    print(f"\n  [Saved] feature_engineering.pkl → {model_b_dir}")
    print(f"  train_expanded : {len(train_exp):,} rows")
    print(f"  val_expanded   : {len(val_exp):,} rows")
    print(f"  test_expanded  : {len(test_exp):,} rows")
    print("\n✅  Preprocessing complete. You can now run:")
    print("      python main.py")
    print("      python model_b.py")
