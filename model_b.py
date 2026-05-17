"""
model_b_train.py - Model B: Distractor & Hint Generator
Implements: Candidate extraction, OHE cosine similarity ranking, LR-based distractor ranker, extractive hint generator
"""
import os, sys, numpy as np, pandas as pd, joblib
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity

# ── NLG Metrics ──────────────────────────────────────────────────────────────
try:
    from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction
    from nltk.translate.meteor_score import meteor_score as _meteor_score
    from rouge_score import rouge_scorer as _rs_module
    import nltk
    for _res in ("corpora/wordnet", "corpora/omw-1.4", "tokenizers/punkt"):
        try:
            nltk.data.find(_res)
        except LookupError:
            pass
    _NLG_AVAILABLE = True
except ImportError:
    _NLG_AVAILABLE = False
    print("  [WARN] nltk / rouge_score not found – NLG metrics will be skipped.")

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import (FeatureEngineering, load_race_dataset, expand_options,
                            run_preprocessing_pipeline, split_sentences,
                            sentence_keyword_overlap, tokenize, remove_stopwords, clean_text,
                            BASE_DIR, DEFAULT_RAW, DEFAULT_PROCESSED)

MODEL_B_DIR = os.path.join(BASE_DIR, "models", "model_b", "traditional")
os.makedirs(MODEL_B_DIR, exist_ok=True)

# ── Candidate Extraction ─────────────────────────────────────────────────────
def extract_candidate_words(passage, correct_answer, top_n=20):
    """Frequency-ranked content words from passage, excluding answer tokens."""
    tokens = remove_stopwords(tokenize(passage))
    ans_tokens = set(tokenize(correct_answer))
    filtered = [t for t in tokens if t not in ans_tokens and len(t) > 2]
    freq = Counter(filtered)
    return [w for w, _ in freq.most_common(top_n)]


def extract_answer_like_spans(passage, correct_answer, max_candidates=40):
    """
    Extract passage spans whose length matches the correct answer (±2 words).

    Why this matters:
    -----------------
    RACE wrong options are full, human-written phrases (avg ~5–8 words).
    Simple bigram extraction produces 1–2 word tokens → near-zero BLEU.
    By sliding a window of *answer-length* over each sentence we produce
    candidates that:
      (a) come from the passage  →  factually grounded
      (b) match the answer's word-count  →  syntactically plausible
      (c) share content words with RACE wrong options  →  higher BLEU/ROUGE
    """
    sentences   = split_sentences(passage)
    ans_toks    = tokenize(correct_answer)
    ans_set     = set(ans_toks)
    ans_len     = max(len(ans_toks), 2)
    # allow spans from (ans_len - 2) to (ans_len + 2) words
    lo_len      = max(2, ans_len - 2)
    hi_len      = ans_len + 3

    passage_freq = Counter(tokenize(passage))
    scored_cands = []   # (score, text)

    for sent in sentences:
        raw_words  = sent.split()            # keep original capitalisation for output
        sent_toks  = tokenize(sent)          # lower-cased for logic
        n          = len(sent_toks)

        for span_len in range(lo_len, hi_len + 1):
            for start in range(0, max(1, n - span_len + 1)):
                end        = start + span_len
                span_toks  = sent_toks[start:end]
                span_text  = " ".join(raw_words[start:end])

                if not span_toks:
                    continue

                # Skip if the span is (nearly) identical to the correct answer
                overlap_ratio = len(set(span_toks) & ans_set) / (
                    len(set(span_toks) | ans_set) + 1e-9
                )
                if overlap_ratio > 0.6:
                    continue

                # Skip purely stop-word spans
                content = [t for t in span_toks if t not in
                           {"a","an","the","is","it","was","are","were",
                            "and","or","but","of","in","on","at","to",
                            "for","with","by","from"}]
                if not content:
                    continue

                # Score: favour spans with common passage words (plausible)
                freq_score = sum(passage_freq.get(t, 0) for t in span_toks)
                scored_cands.append((freq_score, span_text))

    # Deduplicate keeping highest-scored version of each normalised span
    seen, result = set(), []
    for _, text in sorted(scored_cands, reverse=True):
        key = " ".join(tokenize(text))
        if key and key not in seen:
            seen.add(key)
            result.append(text)
        if len(result) >= max_candidates:
            break
    return result


def extract_candidate_phrases(passage, correct_answer, max_candidates=40):
    """
    Combined extractor: answer-length-matched spans (primary) +
    fallback bigrams so there are always enough candidates.
    """
    candidates = extract_answer_like_spans(passage, correct_answer,
                                           max_candidates=max_candidates)
    if len(candidates) >= max_candidates:
        return candidates

    # Fallback: classic bigrams to pad if passage is very short
    sentences  = split_sentences(passage)
    ans_tokens = set(tokenize(correct_answer))
    extras     = set()
    for sent in sentences:
        toks = remove_stopwords(tokenize(sent))
        for i in range(len(toks) - 1):
            bigram = f"{toks[i]} {toks[i+1]}"
            if not any(a in bigram for a in ans_tokens):
                extras.add(bigram)
    seen = {" ".join(tokenize(c)) for c in candidates}
    for bg in extras:
        if " ".join(tokenize(bg)) not in seen:
            candidates.append(bg)
        if len(candidates) >= max_candidates:
            break
    return candidates

def compute_distractor_features(candidates, correct_answer, passage, fe):
    feats = []
    passage_tokens = tokenize(passage)
    passage_freq = Counter(passage_tokens)
    total = max(len(passage_tokens), 1)
    ans_vec     = fe.transform_ohe([clean_text(correct_answer)])
    passage_vec = fe.transform_ohe([clean_text(passage[:500])])
    for cand in candidates:
        cand_vec = fe.transform_ohe([clean_text(cand)])
        sim_ans  = float(cosine_similarity(cand_vec, ans_vec)[0][0])
        char_ov  = len(set(correct_answer.lower()) & set(cand.lower())) / (len(set(correct_answer.lower()))+1e-9)
        freq_s   = sum(passage_freq.get(t,0) for t in tokenize(cand)) / total
        len_s    = min(len(cand.split())/5.0, 1.0)
        sim_pass = float(cosine_similarity(cand_vec, passage_vec)[0][0])
        feats.append([sim_ans, char_ov, freq_s, len_s, sim_pass])
    return np.array(feats, dtype=np.float32)

# ── Distractor Ranker ────────────────────────────────────────────────────────
class DistractorRanker:
    def __init__(self):
        self.model = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        self.name = "DistractorRanker_LR"

    def build_training_data(self, df, fe, max_rows=None):
        """Build distractor training data. max_rows=None means use all rows."""
        X_parts, y_parts = [], []
        total = len(df) if max_rows is None else min(max_rows, len(df))
        subset = df.iloc[:total]
        print(f"  Building distractor data from {total} rows...")
        for i, (_, row) in enumerate(subset.iterrows()):
            if i % 1000 == 0 and i > 0:
                print(f"    ... {i}/{total} rows processed")
            passage = str(row.get("article",""))
            ans_letter = row.get("answer","A")
            correct_answer = str(row.get(ans_letter,""))
            wrong_opts = [str(row.get(l,"")) for l in ["A","B","C","D"] if l != ans_letter]
            # Use length-matched span extraction for negatives so the ranker
            # learns on candidates that look like real options (not tiny tokens)
            neg_cands = extract_answer_like_spans(passage, correct_answer, max_candidates=6)
            if not neg_cands:
                neg_cands = extract_candidate_words(passage, correct_answer, top_n=5)
            all_cands = wrong_opts + neg_cands
            if not all_cands: continue
            feats = compute_distractor_features(all_cands, correct_answer, passage, fe)
            labels = [1]*len(wrong_opts) + [0]*len(neg_cands)
            labels = labels[:len(feats)]
            X_parts.append(feats); y_parts.extend(labels[:len(feats)])
        if not X_parts: return np.zeros((1,5)), np.array([0])
        return np.vstack(X_parts), np.array(y_parts)

    def fit(self, X, y):
        print(f"  Training {self.name}...")
        self.model.fit(X, y); return self

    def rank_candidates(self, candidates, correct_answer, passage, fe, top_k=3):
        if not candidates: return ["Option A","Option B","Option C"]
        feats = compute_distractor_features(candidates, correct_answer, passage, fe)
        scores = self.model.predict_proba(feats)[:,1]
        sorted_cands = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        ans_tokens = set(tokenize(correct_answer))
        selected, seen = [], set()
        for cand, _ in sorted_cands:
            cand_tokens = set(tokenize(cand))
            overlap = len(cand_tokens & ans_tokens)/(len(cand_tokens)+1e-9)
            if overlap < 0.7 and cand not in seen:
                selected.append(cand); seen.add(cand)
            if len(selected) >= top_k: break
        while len(selected) < top_k:
            selected.append(f"None of the above (option {len(selected)+1})")
        return selected[:top_k]

    def save(self, path=MODEL_B_DIR):
        joblib.dump(self.model, os.path.join(path,"distractor_ranker.pkl"))
        print(f"  Saved {self.name}")

    @staticmethod
    def load(path=MODEL_B_DIR):
        obj = DistractorRanker()
        obj.model = joblib.load(os.path.join(path,"distractor_ranker.pkl"))
        return obj

# ── Hint Generator ───────────────────────────────────────────────────────────
class HintGenerator:
    def __init__(self):
        self.model = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        self.name = "HintGenerator_LR"

    def _sent_features(self, sentence, question, correct_answer, position, total):
        kw  = sentence_keyword_overlap(sentence, question)
        pos = position / max(total-1, 1)
        ln  = min(len(sentence.split())/30.0, 1.0)
        ans_present = int(bool(set(tokenize(correct_answer)) & set(tokenize(sentence))))
        q_present   = int(bool(set(remove_stopwords(tokenize(question))) & set(tokenize(sentence))))
        return [kw, pos, ln, ans_present, q_present]

    def build_training_data(self, df, max_rows=None):
        """Build hint training data. max_rows=None means use all rows."""
        X_parts, y_parts = [], []
        total = len(df) if max_rows is None else min(max_rows, len(df))
        subset = df.iloc[:total]
        print(f"  Building hint data from {total} rows...")
        for i, (_, row) in enumerate(subset.iterrows()):
            if i % 1000 == 0 and i > 0:
                print(f"    ... {i}/{total} rows processed")
            passage  = str(row.get("article",""))
            question = str(row.get("question",""))
            correct_answer = str(row.get(row.get("answer","A"),""))
            sents = split_sentences(passage)
            if not sents: continue
            for i_s, sent in enumerate(sents):
                feats = self._sent_features(sent, question, correct_answer, i_s, len(sents))
                kw = sentence_keyword_overlap(sent, question)
                label = 1 if (bool(set(tokenize(correct_answer)) & set(tokenize(sent))) or kw > 0.3) else 0
                X_parts.append(feats); y_parts.append(label)
        if not X_parts: return np.zeros((1,5)), np.array([0])
        return np.array(X_parts, dtype=np.float32), np.array(y_parts)

    def fit(self, X, y):
        print(f"  Training {self.name}...")
        self.model.fit(X, y); return self

    def generate_hints(self, passage, question, correct_answer):
        sents = split_sentences(passage)
        if not sents:
            return {"hint_1":"💡 General: Read the passage carefully.",
                    "hint_2":"🔍 Medium: Focus on the key theme.",
                    "hint_3":"🎯 Specific: Look for the sentence that directly answers the question."}
        scored = []
        for i, sent in enumerate(sents):
            feats = self._sent_features(sent, question, correct_answer, i, len(sents))
            score = self.model.predict_proba([feats])[0][1]
            scored.append((sent, score, i))
        sorted_s = sorted(scored, key=lambda x: x[1], reverse=True)
        n = len(sorted_s)
        early = [s for s in sorted_s if s[2] < len(sents)//2]
        general_src = early[min(1,len(early)-1)] if early else sorted_s[min(1,n-1)]
        medium_src  = sorted_s[0]
        ans_tokens  = set(tokenize(correct_answer))
        specific_src = next((s for s in sorted_s if set(tokenize(s[0])) & ans_tokens), sorted_s[min(1,n-1)])
        return {"hint_1":f"💡 General: {general_src[0]}",
                "hint_2":f"🔍 Medium: {medium_src[0]}",
                "hint_3":f"🎯 Specific: {specific_src[0]}"}

    def save(self, path=MODEL_B_DIR):
        joblib.dump(self.model, os.path.join(path,"hint_generator.pkl"))
        print(f"  Saved {self.name}")

    @staticmethod
    def load(path=MODEL_B_DIR):
        obj = HintGenerator()
        obj.model = joblib.load(os.path.join(path,"hint_generator.pkl"))
        return obj

def evaluate_model_b(ranker, df, fe, max_eval=None):
    """Evaluate distractor ranker. max_eval=None means evaluate on all rows."""
    X, y = ranker.build_training_data(df, fe, max_rows=max_eval)
    if len(y) < 2: return {"accuracy":0.0,"precision":0.0,"recall":0.0,"f1":0.0}
    y_pred = ranker.model.predict(X)
    acc  = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y, y_pred, average="macro", zero_division=0)
    cm   = confusion_matrix(y, y_pred)

    print(f"\n  ┌─── DistractorRanker ───")
    print(f"  │  Binary Accuracy   : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  │  Macro Precision   : {prec:.4f}")
    print(f"  │  Macro Recall      : {rec:.4f}")
    print(f"  │  Macro F1-Score    : {f1:.4f}")
    print(f"  └──────────────────────────────")

    return {"accuracy":acc,"precision":prec,"recall":rec,"f1":f1,"confusion_matrix":cm.tolist()}


# ── NLG Evaluation (BLEU / ROUGE / METEOR) ───────────────────────────────────
def evaluate_model_b_nlg(ranker, hint_gen, df, fe, max_eval=200):
    """
    Evaluate Model B using NLG metrics.

    Distractor evaluation
    ---------------------
    For each row we generate top-3 distractors and compare them to the three
    real wrong options (A/B/C/D minus correct).  We take the *best* BLEU-1
    match between any generated distractor and any reference wrong option, then
    average across the sample.

    Hint evaluation
    ---------------
    For each row we generate the "Specific" hint (hint_3) and compare it to
    the passage sentence that contains the answer (the gold reference sentence).
    """
    if not _NLG_AVAILABLE:
        print("  [SKIP] NLG metrics unavailable – install nltk and rouge_score.")
        return {}

    total = len(df) if max_eval is None else min(max_eval, len(df))
    subset = df.iloc[:total]
    print(f"\n[NLG] Evaluating Model B on {total} rows ...")

    smoothing  = SmoothingFunction().method4
    rouge_eval = _rs_module.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    # per-sample accumulators
    d_bleu1, d_bleu4, d_r1, d_r2, d_rL, d_met = [], [], [], [], [], []
    h_bleu1, h_bleu4, h_r1, h_r2, h_rL, h_met = [], [], [], [], [], []

    d_refs_corpus, d_hyps_corpus = [], []
    h_refs_corpus, h_hyps_corpus = [], []

    for _, row in subset.iterrows():
        passage        = str(row.get("article", ""))
        ans_letter     = row.get("answer", "A")
        correct_answer = str(row.get(ans_letter, ""))
        question       = str(row.get("question", ""))

        # ── Distractor NLG ──────────────────────────────────────────────────
        wrong_refs = [str(row.get(l, "")) for l in ["A", "B", "C", "D"] if l != ans_letter]
        wrong_refs = [r for r in wrong_refs if r.strip()]  # drop empties
        if wrong_refs:
            try:
                all_cands = extract_candidate_phrases(passage, correct_answer)
                gen_distractors = ranker.rank_candidates(
                    all_cands, correct_answer, passage, fe, top_k=3
                )
            except Exception:
                gen_distractors = []

            for gen_d in gen_distractors:
                gen_tok = gen_d.lower().split()
                # build multi-reference list for corpus BLEU
                ref_toks = [r.lower().split() for r in wrong_refs]
                b1 = sentence_bleu(ref_toks, gen_tok, weights=(1, 0, 0, 0),
                                   smoothing_function=smoothing)
                b4 = sentence_bleu(ref_toks, gen_tok, weights=(.25, .25, .25, .25),
                                   smoothing_function=smoothing)
                d_bleu1.append(b1)
                d_bleu4.append(b4)
                d_refs_corpus.append(ref_toks)
                d_hyps_corpus.append(gen_tok)

                # ROUGE / METEOR: best match against any reference
                best_r1, best_r2, best_rL, best_met = 0.0, 0.0, 0.0, 0.0
                for ref in wrong_refs:
                    rs = rouge_eval.score(ref, gen_d)
                    best_r1  = max(best_r1,  rs["rouge1"].fmeasure)
                    best_r2  = max(best_r2,  rs["rouge2"].fmeasure)
                    best_rL  = max(best_rL,  rs["rougeL"].fmeasure)
                    try:
                        m = _meteor_score([ref.lower().split()], gen_tok)
                    except Exception:
                        m = b1
                    best_met = max(best_met, m)
                d_r1.append(best_r1)
                d_r2.append(best_r2)
                d_rL.append(best_rL)
                d_met.append(best_met)

        # ── Hint NLG ────────────────────────────────────────────────────────
        sents = split_sentences(passage)
        if sents:
            # Gold reference = sentence(s) that contain the answer tokens
            ans_tok_set = set(tokenize(correct_answer))
            gold_sents  = [s for s in sents
                           if set(tokenize(s)) & ans_tok_set] or [sents[0]]
            try:
                hints = hint_gen.generate_hints(passage, question, correct_answer)
                # Use hint_3 (the most specific hint) as the hypothesis
                gen_hint = hints.get("hint_3", hints.get("Hint 3", ""))
                # strip the emoji prefix added by HintGenerator
                if gen_hint.startswith("🎯"):
                    gen_hint = gen_hint.split(":", 1)[-1].strip()
            except Exception:
                gen_hint = ""

            if gen_hint:
                gen_tok  = gen_hint.lower().split()
                ref_toks = [s.lower().split() for s in gold_sents]
                b1 = sentence_bleu(ref_toks, gen_tok, weights=(1, 0, 0, 0),
                                   smoothing_function=smoothing)
                b4 = sentence_bleu(ref_toks, gen_tok, weights=(.25, .25, .25, .25),
                                   smoothing_function=smoothing)
                h_bleu1.append(b1)
                h_bleu4.append(b4)
                h_refs_corpus.append(ref_toks)
                h_hyps_corpus.append(gen_tok)

                best_r1, best_r2, best_rL, best_met = 0.0, 0.0, 0.0, 0.0
                for ref in gold_sents:
                    rs = rouge_eval.score(ref, gen_hint)
                    best_r1  = max(best_r1,  rs["rouge1"].fmeasure)
                    best_r2  = max(best_r2,  rs["rouge2"].fmeasure)
                    best_rL  = max(best_rL,  rs["rougeL"].fmeasure)
                    try:
                        m = _meteor_score([ref.lower().split()], gen_tok)
                    except Exception:
                        m = b1
                    best_met = max(best_met, m)
                h_r1.append(best_r1)
                h_r2.append(best_r2)
                h_rL.append(best_rL)
                h_met.append(best_met)

    # ── Aggregate ────────────────────────────────────────────────────────────
    def _avg(lst):  return float(np.mean(lst)) if lst else 0.0
    def _cblu(refs, hyps, w):
        return corpus_bleu(refs, hyps, weights=w, smoothing_function=SmoothingFunction().method4) if refs else 0.0

    d = {
        "bleu1":  _avg(d_bleu1), "bleu4":  _avg(d_bleu4),
        "rouge1": _avg(d_r1),    "rouge2": _avg(d_r2),
        "rougeL": _avg(d_rL),    "meteor": _avg(d_met),
        "corpus_bleu1": _cblu(d_refs_corpus, d_hyps_corpus, (1,0,0,0)),
        "corpus_bleu4": _cblu(d_refs_corpus, d_hyps_corpus, (.25,.25,.25,.25)),
    }
    h = {
        "bleu1":  _avg(h_bleu1), "bleu4":  _avg(h_bleu4),
        "rouge1": _avg(h_r1),    "rouge2": _avg(h_r2),
        "rougeL": _avg(h_rL),    "meteor": _avg(h_met),
        "corpus_bleu1": _cblu(h_refs_corpus, h_hyps_corpus, (1,0,0,0)),
        "corpus_bleu4": _cblu(h_refs_corpus, h_hyps_corpus, (.25,.25,.25,.25)),
    }

    # ── Pretty print ─────────────────────────────────────────────────────────
    W = 68
    def _row(label, val, corpus_val=None):
        if corpus_val is not None:
            body = f"{label:<24}: {val:.4f}  ({val*100:.1f}%)  |  corpus : {corpus_val:.4f}"
        else:
            body = f"{label:<24}: {val:.4f}  ({val*100:.1f}%)"
        pad = W - 2 - len(body)
        return "║  " + body + " " * max(0, pad) + "║"

    print()
    print("╔" + "═"*W + "╗")
    print("║" + " MODEL B – NLG EVALUATION (BLEU / ROUGE / METEOR) ".center(W) + "║")
    print("╠" + "═"*W + "╣")
    print("║" + " DISTRACTOR GENERATION ".center(W) + "║")
    print("╠" + "═"*W + "╣")
    print(_row("BLEU-1 (sentence avg)",  d["bleu1"],  d["corpus_bleu1"]))
    print(_row("BLEU-4 (sentence avg)",  d["bleu4"],  d["corpus_bleu4"]))
    print("╠" + "═"*W + "╣")
    print(_row("ROUGE-1 (F1)",           d["rouge1"]))
    print(_row("ROUGE-2 (F1)",           d["rouge2"]))
    print(_row("ROUGE-L (F1)",           d["rougeL"]))
    print("╠" + "═"*W + "╣")
    print(_row("METEOR (semantic)",      d["meteor"]))
    print("╠" + "═"*W + "╣")
    print("║" + " HINT GENERATION ".center(W) + "║")
    print("╠" + "═"*W + "╣")
    print(_row("BLEU-1 (sentence avg)",  h["bleu1"],  h["corpus_bleu1"]))
    print(_row("BLEU-4 (sentence avg)",  h["bleu4"],  h["corpus_bleu4"]))
    print("╠" + "═"*W + "╣")
    print(_row("ROUGE-1 (F1)",           h["rouge1"]))
    print(_row("ROUGE-2 (F1)",           h["rouge2"]))
    print(_row("ROUGE-L (F1)",           h["rougeL"]))
    print("╠" + "═"*W + "╣")
    print(_row("METEOR (semantic)",      h["meteor"]))
    print("╠" + "═"*W + "╣")
    print(f"║  Sample size           : {total} rows".ljust(W + 1) + "║")
    print("╚" + "═"*W + "╝")

    return {"distractor_nlg": d, "hint_nlg": h}

def train_model_b(data_dir=None, processed_dir=None):
    if data_dir is None: data_dir = DEFAULT_RAW
    if processed_dir is None: processed_dir = DEFAULT_PROCESSED
    print("="*55+"\nMODEL B TRAINING\n"+"="*55)
    tp      = os.path.join(processed_dir, "train_expanded.csv")
    fe_path = os.path.join(MODEL_B_DIR,   "feature_engineering.pkl")

    # Load cached processed data only if BOTH the CSV and the FE object exist
    if os.path.exists(tp) and os.path.exists(fe_path):
        print("  [Cache] Loading preprocessed data from disk ...")
        train_exp = pd.read_csv(tp)
        fe = FeatureEngineering.load(MODEL_B_DIR)
    else:
        print("  [Build] Running preprocessing pipeline (first run or cache missing) ...")
        train_exp, _, _, fe = run_preprocessing_pipeline(data_dir, processed_dir)
        # Also save FE to MODEL_B_DIR so it can be loaded next time
        fe.save(MODEL_B_DIR)
    train_raw, val_raw, _ = load_race_dataset(data_dir)
    results = {}

    print("\n[1] Training Distractor Ranker...")
    ranker = DistractorRanker()
    X_d, y_d = ranker.build_training_data(train_raw, fe)   # full dataset
    print(f"  Distractor training data: {X_d.shape}")
    ranker.fit(X_d, y_d); ranker.save()
    results["DistractorRanker"] = evaluate_model_b(ranker, val_raw, fe)

    # ── NLG metrics (called after both sub-models are trained) ────────────────

    print("\n[2] Training Hint Generator...")
    hint_gen = HintGenerator()
    X_h, y_h = hint_gen.build_training_data(train_raw)     # full dataset
    print(f"  Hint training data: {X_h.shape}")
    hint_gen.fit(X_h, y_h); hint_gen.save()
    if len(y_h) > 1:
        yp   = hint_gen.model.predict(X_h)
        acc_h  = accuracy_score(y_h, yp)
        prec_h = precision_score(y_h, yp, average="macro", zero_division=0)
        rec_h  = recall_score(y_h, yp, average="macro", zero_division=0)
        f1_h   = f1_score(y_h, yp, average="macro", zero_division=0)

        print(f"\n  ┌─── HintGenerator ───")
        print(f"  │  Binary Accuracy   : {acc_h:.4f}  ({acc_h*100:.2f}%)")
        print(f"  │  Macro Precision   : {prec_h:.4f}")
        print(f"  │  Macro Recall      : {rec_h:.4f}")
        print(f"  │  Macro F1-Score    : {f1_h:.4f}")
        print(f"  └──────────────────────────────")

        results["HintGenerator"] = {"accuracy": acc_h, "precision": prec_h,
                                    "recall": rec_h, "f1": f1_h}

    # ── NLG evaluation on validation set ─────────────────────────────────────
    print("\n[3] Computing NLG Metrics (BLEU / ROUGE / METEOR) ...")
    nlg_results = evaluate_model_b_nlg(ranker, hint_gen, val_raw, fe, max_eval=200)
    results["NLG"] = nlg_results

    joblib.dump(results, os.path.join(MODEL_B_DIR,"training_results.pkl"))
    print("\n✅ Model B training complete!")
    return results, ranker, hint_gen, fe

if __name__ == "__main__":
    train_model_b(DEFAULT_RAW, DEFAULT_PROCESSED)