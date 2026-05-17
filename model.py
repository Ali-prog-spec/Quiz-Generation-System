"""
MODEL MODULE
SVM + NB + K-Means ensemble for MCQ answer selection.
No T5, transformer, or XGBoost dependencies.
"""

import time
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import f1_score, silhouette_score
import joblib


# ── LOGISTIC REGRESSION ───────────────────────────────────────────
class SVMClassifier:
    """Linear SVM on TF-IDF + lexical features."""

    def __init__(self, C=0.5, max_iter=3000):
        self.model = LinearSVC(
            C=C, max_iter=max_iter, random_state=42, dual="auto"
        )

    def fit(self, X, y):
        print("    [SVM] Training ...", end=" ", flush=True)
        t0 = time.time()
        self.model.fit(X, y)
        print(f"[OK] ({time.time()-t0:.1f}s)")
        return self

    def decision_function(self, X):
        return self.model.decision_function(X)

    def predict_proba(self, X):
        margins = np.asarray(self.decision_function(X), dtype=np.float64)
        margins = np.clip(margins, -30, 30)
        positive = 1.0 / (1.0 + np.exp(-margins))
        return np.vstack([1.0 - positive, positive]).T

    def predict(self, X):
        return self.model.predict(X)


# ── NAIVE BAYES ───────────────────────────────────────────────────
class NBClassifier:
    """Complement Naive Bayes (great for imbalanced text)."""

    def __init__(self, alpha=0.1):
        self.model = ComplementNB(alpha=alpha)

    def fit(self, X, y):
        print("    [NB] Training ...", end=" ", flush=True)
        t0 = time.time()
        self.model.fit(X, y)
        print(f"[OK] ({time.time()-t0:.1f}s)")
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        return self.model.predict(X)


# ── K-MEANS CLUSTERING ────────────────────────────────────────────
class KMeansCluster:
    """Mini-batch K-Means for question type clustering."""

    def __init__(self, n_clusters=8, random_state=42):
        self.n_clusters = n_clusters
        self.model = MiniBatchKMeans(
            n_clusters=n_clusters, n_init=5,
            random_state=random_state, batch_size=2048
        )

    def fit(self, X):
        print(f"    [K-Means] Fitting {self.n_clusters} clusters ...", end=" ", flush=True)
        t0 = time.time()
        self.labels_ = self.model.fit_predict(X)
        print(f"[OK] ({time.time()-t0:.1f}s)")
        return self

    def predict(self, X):
        return self.model.predict(X)


# ── ENSEMBLE ──────────────────────────────────────────────────────
class EnsemblePredictor:
    """Weighted SVM + NB ensemble for MCQ option scoring."""

    def __init__(self, svm_weight=0.85, nb_weight=0.15, lr_weight=None):
        if lr_weight is not None:
            svm_weight = lr_weight
        self.svm = SVMClassifier()
        self.nb = NBClassifier()
        self.svm_weight = svm_weight
        self.nb_weight = nb_weight

    def fit(self, X, y):
        print("  [Ensemble] Training SVM + NB ...")
        self.svm.fit(X, y)
        self.nb.fit(X, y)
        return self

    def predict_proba(self, X):
        w = self.svm_weight + self.nb_weight
        return (self.svm_weight / w) * self.svm.predict_proba(X) + \
               (self.nb_weight / w) * self.nb.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)

    # ── MCQ-level prediction ──────────────────────────────────────
    def predict_mcq(self, X, n_options=4):
        """
        Given X with rows in groups of n_options (one per A/B/C/D),
        return the predicted option index (0–3) for each question.
        """
        scores = self.predict_proba(X)[:, 1]           # positive-class probability
        n_questions = len(scores) // n_options
        preds = []
        for i in range(n_questions):
            group = scores[i * n_options: (i + 1) * n_options]
            preds.append(int(np.argmax(group)))
        return np.array(preds)


# ── UTILITIES ─────────────────────────────────────────────────────
def save_model(obj, path: str):
    joblib.dump(obj, path)
    print(f"    [Saved] {path}")


def load_model(path: str):
    return joblib.load(path)
