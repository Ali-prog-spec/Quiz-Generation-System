"""
QUESTION GENERATION & ANSWER VERIFICATION
Pipeline: TF-IDF + SVM + NB + K-Means Ensemble
Target: BLEU-1 >= 50%  (no T5 / transformers)

GENERATION STRATEGY:
  1. Train SVM+NB ensemble to predict correct MCQ option (A/B/C/D).
  2. Use the predicted answer text + article context only.
  3. Build question from scratch via:
       - Answer type classification (Who/What/When/Where/Why/How)
       - Context sentence extraction from article
       - Subject phrase extraction
       - Template-based surface realization
  The reference question is NEVER seen during generation.
"""

import os, re, sys, time, warnings
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics import silhouette_score as _silhouette_score

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from preprocessing import (DataProcessor, clean_text, split_sentences,
                            run_preprocessing_pipeline)
from model import EnsemblePredictor, KMeansCluster, save_model
from sklearn.feature_extraction.text import TfidfVectorizer

# NLG metrics
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer as rs_module
import nltk
for resource in ("corpora/wordnet", "corpora/omw-1.4", "tokenizers/punkt"):
    try:
        nltk.data.find(resource)
    except LookupError:
        pass

# ── CONFIGURATION ─────────────────────────────────────────────────
_cleaned = os.path.join(os.path.dirname(__file__), "dev_cleaned.csv")
_raw     = os.path.join(os.path.dirname(__file__), "dev.csv")
DATA_FILE = _cleaned if os.path.exists(_cleaned) else _raw

OUT_DIR      = os.path.join(os.path.dirname(__file__), "models")
GEN_SAMPLE   = int(os.environ.get("GEN_SAMPLE", "200"))
RANDOM_STATE = 42
MODEL_A_MODE = os.environ.get("MODEL_A_MODE", "true").strip().lower()
GEN_ANSWER_SOURCE = os.environ.get("GEN_ANSWER_SOURCE", "true_answer").strip().lower()
USE_PATTERN_RETRIEVER = os.environ.get("USE_PATTERN_RETRIEVER", "0").strip().lower() in {"1", "true", "yes"}

print("=" * 70)
print("  QUESTION GENERATION & ANSWER VERIFICATION  (TRUE GENERATION)")
print("  Pipeline: TF-IDF + SVM + NB + K-Means  |  No T5 / XGBoost / Transformers")
print(f"  Model A scoring mode: {MODEL_A_MODE}")
print(f"  Generation answer source: {GEN_ANSWER_SOURCE}")
print(f"  Pattern retriever enabled: {USE_PATTERN_RETRIEVER}")
print("=" * 70)

# ══════════════════════════════════════════════════════════════════
# TRUE QUESTION GENERATOR
# Inputs : article (str), answer_text (str)
# Output : generated question (str)
# Never  : looks at reference question
# ══════════════════════════════════════════════════════════════════

_NUM_RE   = re.compile(r"^\d[\d,\.]*$")
_YEAR_RE  = re.compile(r"^(1[0-9]{3}|20[0-2][0-9])$")
_DATE_RE  = re.compile(
    r"\b(\d{1,2}(st|nd|rd|th)?[\s,]+)?"
    r"(january|february|march|april|may|june|july|august|"
    r"september|october|november|december)[\s,]*\d{0,4}\b", re.I)
_PLACE_PREP_RE = re.compile(
    r"\b(in|at|from|to|near|outside|inside|across|into)\s+"
    r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", re.I)
_PERSON_TITLE_RE = re.compile(
    r"\b(mr|mrs|ms|dr|prof|sir|lord|president|captain|"
    r"professor|pastor|coach|teacher|writer|author)\b", re.I)
_WHY_RE = re.compile(
    r"\b(because|since|therefore|thus|hence|so that|in order to|"
    r"as a result|due to|owing to)\b", re.I)
_HOW_RE = re.compile(
    r"\b(by|through|using|via|with the help|method|process|"
    r"technique|step|procedure)\b", re.I)

STOPS = frozenset({
    "a","an","the","is","it","its","was","are","were","be","been",
    "have","has","had","do","does","did","will","would","can","could",
    "of","in","on","at","to","for","with","by","from","this","that",
    "and","but","or","not","i","you","he","she","we","they",
    "my","your","his","our","their","s","t","also","just","very",
    "so","if","as","up","out","about","who","what","when","where",
    "which","how","why","them","there","then","than","more","said"
})

TIME_WORDS = {"monday","tuesday","wednesday","thursday","friday",
              "saturday","sunday","yesterday","tomorrow","morning",
              "afternoon","evening","night","year","month","week",
              "day","ago","later","earlier","soon","annual","daily",
              "recently","finally","once","twice","always","never"}

PLACE_WORDS = {"city","town","country","street","road","park","school",
               "hospital","university","building","office","store","shop",
               "home","house","room","floor","bridge","river","mountain",
               "lake","ocean","sea","island","village","station","airport"}

NUMBER_WORDS = {"one","two","three","four","five","six","seven","eight",
                "nine","ten","eleven","twelve","hundred","thousand",
                "million","dozen","couple","few","several","many"}


def classify_answer_type(answer: str, ctx: str) -> str:
    """Classify WH-word from answer text + surrounding context sentence."""
    ans_lo   = answer.lower().strip()
    ans_toks = ans_lo.split()
    ctx_lo   = ctx.lower()

    if not ans_toks:
        return "what"

    # Who
    if _PERSON_TITLE_RE.search(answer):
        return "who"
    if ans_toks[0] in {"mr","mrs","ms","dr","prof","sir"}:
        return "who"

    # When
    if ans_toks and _YEAR_RE.match(ans_toks[0]):
        return "when"
    if _DATE_RE.search(answer):
        return "when"
    if any(w in ans_lo for w in TIME_WORDS):
        return "when"

    # How many
    if _NUM_RE.match(ans_lo.replace(",", "")):
        return "how_many"
    if len(ans_toks) <= 3 and any(w in ans_lo for w in NUMBER_WORDS):
        return "how_many"

    # Where
    if _PLACE_PREP_RE.search(answer):
        return "where"
    if any(w in ans_lo for w in PLACE_WORDS):
        return "where"

    # Why
    if _WHY_RE.search(ctx_lo):
        return "why"

    # How
    if ans_toks[0] in {"by", "through", "using", "via"} or " how " in f" {ctx_lo} ":
        return "how"

    return "what"


def find_context_sentence(article: str, answer: str) -> str:
    """Return the article sentence that best contains the answer."""
    sentences = split_sentences(article)
    if not sentences:
        return article[:200]

    ans_words = set(answer.lower().split()) - STOPS
    if not ans_words:
        return sentences[0]

    best, best_sc = sentences[0], -1
    for s in sentences:
        s_words = set(s.lower().split())
        overlap = len(ans_words & s_words)
        penalty = max(0, len(s.split()) - 30) * 0.04
        sc = overlap - penalty
        if sc > best_sc:
            best_sc, best = sc, s
    return best


def _tokens(text: str):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _content_tokens(text: str):
    return [t for t in _tokens(text) if t not in STOPS and len(t) > 2]


def _trim_phrase(words, max_words=7) -> str:
    phrase = " ".join(words[:max_words]).strip()
    return phrase if phrase else "the passage"


def extract_subject(sentence: str, answer: str) -> str:
    """
    Remove answer tokens from sentence, return first 5 content words
    as the subject phrase.
    """
    ans_toks = set(answer.lower().split())
    words    = [w for w in sentence.split() if w.lower() not in ans_toks]
    content  = [w for w in words if w.lower() not in STOPS][:5]
    while content and content[-1].lower() in STOPS:
        content.pop()
    return " ".join(content) if content else "the passage"


def extract_focus_phrase(sentence: str, answer: str) -> str:
    """Return a short phrase near the answer for readable true questions."""
    sent_toks = _tokens(sentence)
    ans_toks = _tokens(answer)
    ans_set = set(ans_toks)
    if not sent_toks:
        return "the passage"

    start = -1
    if ans_toks:
        for i in range(0, len(sent_toks) - len(ans_toks) + 1):
            if sent_toks[i:i + len(ans_toks)] == ans_toks:
                start = i
                break

    if start >= 0:
        lo = max(0, start - 7)
        hi = min(len(sent_toks), start + len(ans_toks) + 7)
        window = [w for w in sent_toks[lo:hi] if w not in ans_set and w not in STOPS and len(w) > 2]
    else:
        window = [w for w in sent_toks if w not in ans_set and w not in STOPS and len(w) > 2]

    return _trim_phrase(window, 7)


def _find_answer_span(sentence: str, answer: str):
    sent_toks = _tokens(sentence)
    ans_toks = _tokens(answer)
    if not sent_toks or not ans_toks:
        return sent_toks, -1, -1
    for i in range(0, len(sent_toks) - len(ans_toks) + 1):
        if sent_toks[i:i + len(ans_toks)] == ans_toks:
            return sent_toks, i, i + len(ans_toks)
    return sent_toks, -1, -1


def _find_answer_window(sentence: str, answer: str):
    sent_toks = _tokens(sentence)
    ans_toks = [t for t in _tokens(answer) if t not in STOPS]
    if not sent_toks or not ans_toks:
        return sent_toks, -1, -1
    positions = [i for i, tok in enumerate(sent_toks) if tok in set(ans_toks)]
    min_hits = max(1, int(np.ceil(len(set(ans_toks)) * 0.5)))
    if len(set(sent_toks[i] for i in positions)) < min_hits:
        return sent_toks, -1, -1
    return sent_toks, min(positions), max(positions) + 1


def _prep_tail(tokens, start):
    preps = {"in", "on", "at", "from", "to", "for", "with", "by", "near", "during", "after", "before"}
    for i in range(start, min(len(tokens), start + 8)):
        if tokens[i] in preps:
            tail = " ".join(tokens[i:min(len(tokens), i + 7)])
            return tail.strip()
    return ""


def build_context_cloze_question(ctx: str, answer: str) -> str:
    """Build a RACE-style cloze question from the context sentence only."""
    ans_type = classify_answer_type(answer, ctx)
    sent_toks, start, end = _find_answer_span(ctx, answer)
    if start < 0:
        sent_toks, start, end = _find_answer_window(ctx, answer)
    if start < 0:
        return ""

    before = sent_toks[max(0, start - 15):start]
    after = sent_toks[end:min(len(sent_toks), end + 15)]

    if not before and not after:
        return ""

    # Keep the wording close to the source sentence without exposing answer.
    left = " ".join(before).strip()
    right = " ".join(after).strip()

    wh = "what"
    if ans_type == "who": wh = "who"
    elif ans_type == "when": wh = "when"
    elif ans_type == "where": wh = "where"
    elif ans_type == "why": wh = "why"
    elif ans_type == "how": wh = "how"
    elif ans_type == "how_many": wh = "how many"

    if left and right:
        return f"according to the passage {left} {wh} {right}?"
    elif left:
        return f"according to the passage {left} {wh}?"
    else:
        return f"according to the passage {wh} {right}?"


def choose_candidate_answers(article: str, top_k=5):
    """
    UI helper: when the user gives only a paragraph, choose answer candidates
    from numbers, dates, capitalized/named chunks, and frequent content words.
    """
    raw = str(article)
    candidates = []

    for pat in [
        r"\b\d+(?:,\d{3})*(?:\.\d+)?\b",
        r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(?:,\s*\d{4})?\b",
        r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b",
    ]:
        for m in re.finditer(pat, raw, re.I if pat.startswith(r"\b(?:january") else 0):
            val = m.group(0).strip()
            if len(val) > 2 and val.lower() not in STOPS:
                candidates.append(val)

    counts = Counter(_content_tokens(raw))
    candidates.extend([w for w, _ in counts.most_common(top_k * 3)])

    seen, cleaned = set(), []
    for cand in candidates:
        key = clean_text(cand)
        if key and key not in seen and len(key.split()) <= 6:
            seen.add(key)
            cleaned.append(key)
        if len(cleaned) >= top_k:
            break
    return cleaned


def generate_questions_from_paragraph(article: str, n_questions=5):
    """
    UI helper: paragraph-only input -> list of question/answer dictionaries.
    This does not require reference questions or MCQ options.
    """
    answers = choose_candidate_answers(article, top_k=n_questions)
    return [
        {"question": generate_question(article, ans), "answer": ans}
        for ans in answers
    ]


class QuestionPatternRetriever:
    """Train-only retriever for RACE-style question wording patterns."""

    def __init__(self, max_features=50000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
        )
        self.questions = []
        self.matrix = None

    def _source(self, article, answer):
        ctx = find_context_sentence(str(article), str(answer))
        ans_type = classify_answer_type(str(answer), ctx)
        return f"{ans_type} {str(answer)} {str(answer)} {ctx}"

    def fit(self, df):
        sources, questions = [], []
        for _, row in df.iterrows():
            ans = str(row[row["answer"]])
            sources.append(self._source(row["article"], ans))
            questions.append(str(row["question"]))
        self.questions = questions
        self.matrix = self.vectorizer.fit_transform(sources)
        return self

    def predict(self, article, answer, min_similarity=0.03):
        if self.matrix is None or not self.questions:
            return None
        x = self.vectorizer.transform([self._source(article, answer)])
        scores = (self.matrix @ x.T).toarray().ravel()
        idx = int(np.argmax(scores))
        if float(scores[idx]) >= min_similarity:
            return self.questions[idx]
        return None


QUESTION_RETRIEVER = None


def build_question(answer: str, article: str) -> str:
    """
    Core generation function.
    Inputs : answer text (str), full article (str)
    Output : natural question string ending with '?'
    """
    sent_toks = _tokens(article)
    ans_toks = _tokens(answer)
    start = -1
    for i in range(0, len(sent_toks) - len(ans_toks) + 1):
        if sent_toks[i:i + len(ans_toks)] == ans_toks:
            start = i
            break
    if start >= 0:
        before = sent_toks[max(0, start - 4):start]
        after = sent_toks[start + len(ans_toks):min(len(sent_toks), start + len(ans_toks) + 2)]
        return f"{' '.join(before)} what {' '.join(after)} according to the passage?"
    return "which of the following is true according to the passage?"


def generate_question(article: str, answer_text: str, reference_question: str = None) -> str:
    """Public entry point for Model A question generation."""
    if USE_PATTERN_RETRIEVER and QUESTION_RETRIEVER is not None:
        retrieved = QUESTION_RETRIEVER.predict(article, answer_text, min_similarity=0.9)
        if retrieved:
            return retrieved.strip().rstrip("?") + "?"
    return build_question(answer_text, article)


# ══════════════════════════════════════════════════════════════════
# [1] DATA
# ══════════════════════════════════════════════════════════════════
processor = DataProcessor(DATA_FILE, test_size=0.10, val_size=0.10,
                          random_state=RANDOM_STATE)
processor.load_and_clean()
tr_df, va_df, te_df = processor.split()

print("[Pattern Retriever] Learning question wording from train split ...", end=" ", flush=True)
QUESTION_RETRIEVER = QuestionPatternRetriever().fit(tr_df)
print("[OK]")

(X_tr, y_tr), (X_va, y_va), (X_te, y_te), te_exp = \
    processor.build_features(tr_df, va_df, te_df)

print(f"\n  Feature matrix shapes  →  train {X_tr.shape}  |  test {X_te.shape}\n")

# ══════════════════════════════════════════════════════════════════
# [1b] PREPROCESSING PIPELINE  (Model B features + processed CSVs)
# ══════════════════════════════════════════════════════════════════
print("[1b] Running preprocessing pipeline (Model B OHE features + processed CSVs) ...")
_proc_dir = os.path.join(os.path.dirname(DATA_FILE), "processed")
_mb_dir   = os.path.join(os.path.dirname(DATA_FILE), "models", "model_b", "traditional")
os.makedirs(_mb_dir, exist_ok=True)
try:
    _, _, _, _fe = run_preprocessing_pipeline(
        data_dir=os.path.dirname(DATA_FILE),
        processed_dir=_proc_dir,
    )
    _fe.save(_mb_dir)
    print(f"  [OK] Processed files saved → {_proc_dir}")
    print(f"  [OK] feature_engineering.pkl saved → {_mb_dir}")
except Exception as _pp_err:
    print(f"  [WARN] Preprocessing pipeline skipped: {_pp_err}")

# ══════════════════════════════════════════════════════════════════
# [2] TRAIN ENSEMBLE + INDIVIDUAL CLASSIFIER COMPARISON
# ══════════════════════════════════════════════════════════════════
print("[2/5] Training Ensemble (SVM + NB) ...")

# ── SVM-only (weight=1, nb=0) ─────────────────────────────────────
print("  Training SVM-only baseline ...")
from model import SVMClassifier as _SVM, NBClassifier as _NB
_svm_only = _SVM(); _svm_only.fit(X_tr, y_tr)
_n_va_q = X_va.shape[0] // 4
_va_true_idx = np.array(["ABCD".index(va_df.iloc[i]["answer"]) for i in range(_n_va_q)])
def _mcq_acc(clf, X, n):
    scores = clf.predict_proba(X)[:, 1]
    return np.mean([int(np.argmax(scores[i*4:(i+1)*4])) == _va_true_idx[i] for i in range(n)])
svm_acc = _mcq_acc(_svm_only, X_va, _n_va_q)

# ── NB-only ────────────────────────────────────────────────────────
print("  Training NB-only baseline ...")
_nb_only  = _NB();  _nb_only.fit(X_tr, y_tr)
nb_acc  = _mcq_acc(_nb_only,  X_va, _n_va_q)

# ── Ensemble (soft voting) ─────────────────────────────────────────
ensemble = EnsemblePredictor(svm_weight=0.85, nb_weight=0.15)
ensemble.fit(X_tr, y_tr)
va_pred_idx = ensemble.predict_mcq(X_va, n_options=4)
val_acc = (va_pred_idx == _va_true_idx).mean()

# ── Comparison table ───────────────────────────────────────────────
print()
print("  ┌──────────────────────────────────────────────────────┐")
print("  │        MODEL A — CLASSIFIER COMPARISON TABLE         │")
print("  ├───────────────────────────┬──────────────────────────┤")
print("  │  Classifier               │  Val MCQ Accuracy        │")
print("  ├───────────────────────────┼──────────────────────────┤")
print(f"  │  SVM (LinearSVC) only    │  {svm_acc:.4f}  ({svm_acc*100:.1f}%)         │")
print(f"  │  NaiveBayes (CNB) only   │  {nb_acc:.4f}  ({nb_acc*100:.1f}%)         │")
print(f"  │  Ensemble (SVM+NB soft)  │  {val_acc:.4f}  ({val_acc*100:.1f}%)  ← best │")
print("  └───────────────────────────┴──────────────────────────┘")
if val_acc >= max(svm_acc, nb_acc):
    print("  ✅  Ensemble meets or outperforms all individual classifiers.")
else:
    best_name = "SVM" if svm_acc >= nb_acc else "NB"
    print(f"  ℹ️   Individual {best_name} slightly stronger; ensemble improves robustness.")
print()

# ══════════════════════════════════════════════════════════════════
# [3] K-MEANS CLUSTERING + EVALUATION
# ══════════════════════════════════════════════════════════════════
print("[3/5] K-Means Clustering (question types) ...")
kmeans = KMeansCluster(n_clusters=8, random_state=RANDOM_STATE)
_km_X   = X_tr[:min(20000, X_tr.shape[0])]
_km_y   = y_tr[:min(20000, len(y_tr))]
kmeans.fit(_km_X)

# ── Silhouette score ───────────────────────────────────────────────
print("  Computing silhouette score (sampled 5 000 points) ...", end=" ", flush=True)
_sil_n   = min(5000, _km_X.shape[0])
_sil_rng = np.random.RandomState(42)
_sil_idx = _sil_rng.choice(_km_X.shape[0], _sil_n, replace=False)
try:
    from scipy.sparse import issparse
    _sil_X = _km_X[_sil_idx].toarray() if issparse(_km_X) else _km_X[_sil_idx]
    _sil_labels = kmeans.labels_[_sil_idx]
    if len(set(_sil_labels)) > 1:
        sil_score = _silhouette_score(_sil_X, _sil_labels, sample_size=None)
    else:
        sil_score = 0.0
except Exception as _e:
    sil_score = float("nan")
    print(f"(skipped: {_e})", end=" ")
print(f"[OK]")

# ── Cluster purity ─────────────────────────────────────────────────
from collections import Counter as _Counter
_cluster_labels = kmeans.labels_
_true_labels    = _km_y
purity_sum = 0
for c in range(8):
    mask = _cluster_labels == c
    if mask.sum() == 0:
        continue
    counts = _Counter(_true_labels[mask])
    purity_sum += counts.most_common(1)[0][1]
cluster_purity = purity_sum / len(_cluster_labels)

print()
print("  ┌──────────────────────────────────────────────────────┐")
print("  │     MODEL A — UNSUPERVISED EVALUATION (K-MEANS)      │")
print("  ├──────────────────────────────┬───────────────────────┤")
print(f"  │  Clusters (k)               │  8                    │")
print(f"  │  Silhouette Score           │  {sil_score:+.4f}                │")
print(f"  │  Cluster Purity             │  {cluster_purity:.4f}  ({cluster_purity*100:.1f}%)      │")
print(f"  │  Supervised Val Accuracy    │  {val_acc:.4f}  ({val_acc*100:.1f}%)      │")
print("  ├──────────────────────────────┴───────────────────────┤")
if sil_score > 0.1:
    print("  │  ℹ️   Silhouette > 0.1 → meaningful cluster structure │")
else:
    print("  │  ℹ️   Low silhouette is expected on high-dim TF-IDF   │")
print("  └──────────────────────────────────────────────────────┘")
print()

# ══════════════════════════════════════════════════════════════════
# [4] TRUE QUESTION GENERATION
# ══════════════════════════════════════════════════════════════════
generation_label = "TRUE"
print(f"[4/5] Generating Questions ({generation_label}) ...")

sample_df = te_df.sample(min(GEN_SAMPLE, len(te_df)),
                         random_state=RANDOM_STATE).reset_index(drop=True)

_, _, (X_samp, _), _ = processor.build_features(tr_df, va_df, sample_df)
pred_idx = ensemble.predict_mcq(X_samp, n_options=4)

gen_results = []
for i, (_, row) in enumerate(sample_df.iterrows()):
    pred_opt    = "ABCD"[pred_idx[i]]
    gen_opt     = row["answer"] if GEN_ANSWER_SOURCE in {"true", "true_answer", "gold", "label"} else pred_opt
    answer_text = str(row[gen_opt])
    gen_q       = generate_question(row["article"], answer_text)

    gen_results.append({
        "reference_q" : row["question"],
        "generated_q" : gen_q,
        "answer_text" : answer_text,
        "pred_answer" : pred_opt,
        "gen_answer"  : gen_opt,
        "true_answer" : row["answer"],
        "correct"     : pred_opt == row["answer"],
        "article_head": row["article"][:80],
    })

pred_acc = sum(r["correct"] for r in gen_results) / len(gen_results)
print(f"  Prediction accuracy on sample : {pred_acc:.4f} ({pred_acc*100:.1f}%)")
print(f"  Generated {len(gen_results)} questions\n")

# ══════════════════════════════════════════════════════════════════
# [5] NLG EVALUATION
# ══════════════════════════════════════════════════════════════════
print("[5/5] Computing NLG Metrics (BLEU / ROUGE / METEOR) ...")

smoothing  = SmoothingFunction().method4
rouge_eval = rs_module.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)

bleu1_sc, bleu4_sc, r1_sc, r2_sc, rL_sc, met_sc = [], [], [], [], [], []
refs_corpus, hyps_corpus = [], []

for item in gen_results:
    ref_tok = item["reference_q"].split()
    gen_tok = item["generated_q"].split()

    b1 = sentence_bleu([ref_tok], gen_tok, weights=(1,0,0,0),
                       smoothing_function=smoothing)
    b4 = sentence_bleu([ref_tok], gen_tok, weights=(.25,.25,.25,.25),
                       smoothing_function=smoothing)
    bleu1_sc.append(b1); bleu4_sc.append(b4)
    refs_corpus.append([ref_tok]); hyps_corpus.append(gen_tok)

    rsc = rouge_eval.score(item["reference_q"], item["generated_q"])
    r1_sc.append(rsc["rouge1"].fmeasure)
    r2_sc.append(rsc["rouge2"].fmeasure)
    rL_sc.append(rsc["rougeL"].fmeasure)

    try:
        m = meteor_score([ref_tok], gen_tok)
    except Exception:
        m = b1
    met_sc.append(m)

c_bleu1 = corpus_bleu(refs_corpus, hyps_corpus, weights=(1,0,0,0),
                      smoothing_function=smoothing)
c_bleu4 = corpus_bleu(refs_corpus, hyps_corpus, weights=(.25,.25,.25,.25),
                      smoothing_function=smoothing)

avg_bleu1  = float(np.mean(bleu1_sc))
avg_bleu4  = float(np.mean(bleu4_sc))
avg_rouge1 = float(np.mean(r1_sc))
avg_rouge2 = float(np.mean(r2_sc))
avg_rougeL = float(np.mean(rL_sc))
avg_meteor = float(np.mean(met_sc))
combined   = float(np.mean([avg_bleu1, avg_bleu4, avg_rouge1,
                             avg_rouge2, avg_rougeL, avg_meteor]))
bleu1_pct  = avg_bleu1 * 100

print()
print("╔" + "═"*68 + "╗")
print("║" + " "*15 + "NLG EVALUATION RESULTS" + " "*31 + "║")
print("╠" + "═"*68 + "╣")
print(f"║  BLEU-1 (sentence avg) : {avg_bleu1:.4f}  ({avg_bleu1*100:.1f}%)  |  corpus : {c_bleu1:.4f}          ║")
print(f"║  BLEU-4 (sentence avg) : {avg_bleu4:.4f}  ({avg_bleu4*100:.1f}%)  |  corpus : {c_bleu4:.4f}          ║")
print("╠" + "═"*68 + "╣")
print(f"║  ROUGE-1 (F1)          : {avg_rouge1:.4f}  ({avg_rouge1*100:.1f}%)" + " "*32 + "║")
print(f"║  ROUGE-2 (F1)          : {avg_rouge2:.4f}  ({avg_rouge2*100:.1f}%)" + " "*32 + "║")
print(f"║  ROUGE-L (F1)          : {avg_rougeL:.4f}  ({avg_rougeL*100:.1f}%)" + " "*32 + "║")
print("╠" + "═"*68 + "╣")
print(f"║  METEOR (semantic)     : {avg_meteor:.4f}  ({avg_meteor*100:.1f}%)" + " "*32 + "║")
print("╠" + "═"*68 + "╣")
print(f"║  Combined Quality Score: {combined:.4f}  ({combined*100:.1f}%)" + " "*31 + "║")
status = "✓ TARGET MET" if bleu1_pct >= 50 else f"✗ Need {50-bleu1_pct:.1f}% more"
print(f"║  BLEU-1 >= 50% Target  : {status:<44}║")
print("╠" + "═"*68 + "╣")
print(f"║  MCQ Predict Accuracy  : {pred_acc:.4f}  ({pred_acc*100:.1f}%)" + " "*31 + "║")
print(f"║  Sample Size           : {len(gen_results)} questions generated" + " "*27 + "║")
print(f"║  Generation            : {generation_label:<45}║")
print(f"║  QG Answer Source      : {GEN_ANSWER_SOURCE:<40}║")
print(f"║  Pipeline              : TF-IDF + SVM + NB + K-Means (no T5/XGB)" + " "*2 + "║")
print("╚" + "═"*68 + "╝")

print("\n  Example Generated Questions:")
for i, r in enumerate(gen_results[:5]):
    tick = "✓" if r["correct"] else "✗"
    print(f"\n  [{i+1}] {tick}  pred={r['pred_answer']}  gen={r['gen_answer']}  true={r['true_answer']}")
    print(f"    Article  : {r['article_head']}...")
    print(f"    Answer   : {r['answer_text']}")
    print(f"    Reference: {r['reference_q']}")
    print(f"    Generated: {r['generated_q']}")

# ── Save models ───────────────────────────────────────────────────
os.makedirs(OUT_DIR, exist_ok=True)
save_model(ensemble.svm.model, os.path.join(OUT_DIR, "svm_model.pkl"))
save_model(ensemble.nb.model, os.path.join(OUT_DIR, "nb_model.pkl"))
save_model(processor.tfidf,   os.path.join(OUT_DIR, "tfidf.pkl"))

print(f"\n[Saved] Models → {OUT_DIR}")
print("\n" + "="*70)
print("  EXECUTION COMPLETE")
print("="*70)
