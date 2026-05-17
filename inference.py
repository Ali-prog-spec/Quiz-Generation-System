"""
Unified inference API for the Reading Comprehension project.

This module is intentionally lightweight so Streamlit can import it without
starting the long training/evaluation script in main.py.
"""

import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from model_a_generator import (
    choose_candidate_answers,
    content_tokens,
    generate_question,
    generate_questions_from_paragraph,
    split_sentences,
    tokens,
)
from preprocessing import clean_text, get_lexical_features


BASE_DIR = os.path.dirname(__file__)
DATA_FILE = os.path.join(BASE_DIR, "dev.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OPTIONS = list("ABCD")


@dataclass
class QuizItem:
    article: str
    question: str
    correct_answer: str
    options: Dict[str, str]
    hints: Dict[str, str]
    source: str
    latency: float


def load_dataset(max_rows: Optional[int] = None) -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE, nrows=max_rows)
    df["answer"] = df["answer"].astype(str).str.strip().str.upper()
    return df[df["answer"].isin(OPTIONS)].dropna(subset=["article", "question", "A", "B", "C", "D"])


def random_race_sample() -> Dict[str, str]:
    df = load_dataset()
    row = df.sample(1, random_state=random.randint(1, 1_000_000)).iloc[0]
    return {
        "article": str(row["article"]),
        "question": str(row["question"]),
        "A": str(row["A"]),
        "B": str(row["B"]),
        "C": str(row["C"]),
        "D": str(row["D"]),
        "answer": str(row["answer"]),
    }


class ModelAVerifier:
    """SVM + NB soft-voting answer verifier using saved traditional models."""

    def __init__(self):
        self.svm = self._load("svm_model.pkl")
        self.nb = self._load("nb_model.pkl")
        self.tfidf = self._load("tfidf.pkl")

    def _load(self, name):
        path = os.path.join(MODEL_DIR, name)
        if not os.path.exists(path):
            return None
        model = joblib.load(path)
        # Compatibility fix for sklearn pickles saved under a different version.
        if model.__class__.__name__ == "LogisticRegression" and not hasattr(model, "multi_class"):
            model.multi_class = "auto"
        return model

    @property
    def ready(self) -> bool:
        return self.svm is not None and self.nb is not None and self.tfidf is not None

    def _features(self, article: str, question: str, option: str):
        article_c = clean_text(article)[:400]
        question_c = clean_text(question)
        option_c = clean_text(option)
        text_vec = self.tfidf.transform([f"{article_c} {article_c} {question_c} {option_c}"])
        lex = get_lexical_features(article_c, question_c, option_c).reshape(1, -1)

        article_vec = self.tfidf.transform([article_c])
        question_vec = self.tfidf.transform([question_c])
        option_vec = self.tfidf.transform([option_c])
        aq_vec = self.tfidf.transform([f"{article_c} {question_c}"])
        ao_vec = self.tfidf.transform([f"{article_c} {option_c}"])
        qo_vec = self.tfidf.transform([f"{question_c} {option_c}"])

        def row_cos(A, B):
            return float(A.multiply(B).sum())

        cos = np.array([[
            row_cos(article_vec, question_vec),
            row_cos(article_vec, option_vec),
            row_cos(question_vec, option_vec),
            row_cos(aq_vec, option_vec),
            row_cos(ao_vec, question_vec),
            row_cos(article_vec, qo_vec),
        ]], dtype=np.float32)

        return hstack([text_vec, csr_matrix(lex), csr_matrix(cos)])

    def score_option(self, article: str, question: str, option: str) -> float:
        if not self.ready:
            return 0.0
        x = self._features(article, question, option)
        try:
            margin = float(self.svm.decision_function(x)[0])
            svm_score = 1.0 / (1.0 + np.exp(-np.clip(margin, -30, 30)))
            nb_score = float(self.nb.predict_proba(x)[0][1])
            return 0.85 * svm_score + 0.15 * nb_score
        except Exception:
            return 0.0

    def predict_label(self, article: str, question: str, options: Dict[str, str]) -> str:
        scores = {label: self.score_option(article, question, text) for label, text in options.items()}
        return max(scores, key=scores.get)


def extract_candidate_phrases(article: str, correct_answer: str, max_candidates=30) -> List[str]:
    answer_tokens = set(tokens(correct_answer))
    candidates = []
    for sentence in split_sentences(article):
        words = content_tokens(sentence)
        for i, word in enumerate(words):
            if word not in answer_tokens and len(word) > 3:
                candidates.append(word)
            if i < len(words) - 1:
                phrase = f"{words[i]} {words[i + 1]}"
                if not (set(tokens(phrase)) & answer_tokens):
                    candidates.append(phrase)

    for candidate in choose_candidate_answers(article, top_k=20):
        if not (set(tokens(candidate)) & answer_tokens):
            candidates.append(candidate)

    seen, output = set(), []
    for candidate in candidates:
        clean = " ".join(tokens(candidate))
        if clean and clean not in seen and clean != clean_text(correct_answer):
            seen.add(clean)
            output.append(clean)
        if len(output) >= max_candidates:
            break
    return output


def rank_distractors(article: str, correct_answer: str, top_k=3) -> List[str]:
    candidates = extract_candidate_phrases(article, correct_answer)
    answer_set = set(tokens(correct_answer))
    passage_counts = pd.Series(content_tokens(article)).value_counts().to_dict()

    scored = []
    for candidate in candidates:
        cand_set = set(tokens(candidate))
        if not cand_set or cand_set == answer_set:
            continue
        answer_overlap = len(cand_set & answer_set) / max(len(cand_set), 1)
        frequency = sum(passage_counts.get(tok, 0) for tok in cand_set)
        length_bonus = 1.0 - min(abs(len(cand_set) - max(len(answer_set), 1)), 4) / 4
        score = frequency + length_bonus - (2.5 * answer_overlap)
        scored.append((score, candidate))

    selected = []
    for _, candidate in sorted(scored, reverse=True):
        if all(candidate not in item and item not in candidate for item in selected):
            selected.append(candidate)
        if len(selected) == top_k:
            break

    while len(selected) < top_k:
        selected.append(f"alternative option {len(selected) + 1}")
    return selected


def generate_hints(article: str, question: str, correct_answer: str) -> Dict[str, str]:
    sentences = split_sentences(article)
    if not sentences:
        return {
            "Hint 1": "Read the passage carefully and look for repeated ideas.",
            "Hint 2": "Focus on the sentence that matches the question topic.",
            "Hint 3": "Look for a specific detail mentioned in the passage that directly addresses the question.",
        }

    q_words = set(content_tokens(question))
    a_words = set(content_tokens(correct_answer))
    scored = []
    for idx, sentence in enumerate(sentences):
        s_words = set(content_tokens(sentence))
        q_overlap = len(q_words & s_words)
        a_overlap = len(a_words & s_words)
        position_bonus = 1 / (idx + 1)
        scored.append((q_overlap + (2 * a_overlap) + position_bonus, idx, sentence))

    ranked = [s for _, _, s in sorted(scored, reverse=True)]

    # Hint 3: most relevant sentence but with answer words masked so it
    # guides the reader without directly revealing the answer.
    a_words = set(content_tokens(correct_answer))
    masked_words = [
        "____" if w.lower() in a_words else w
        for w in ranked[0].split()
    ]
    hint3 = " ".join(masked_words)
    # If nothing was masked (answer not literally in sentence), add a nudge
    if "____" not in hint3:
        hint3 = hint3 + " (look carefully at this part of the passage)"

    return {
        "Hint 1": ranked[min(2, len(ranked) - 1)],
        "Hint 2": ranked[min(1, len(ranked) - 1)],
        "Hint 3": hint3,
    }


def _build_options(article: str, correct_answer: str) -> Dict[str, str]:
    choices = [correct_answer] + rank_distractors(article, correct_answer, top_k=3)
    random.shuffle(choices)
    return {label: choices[i] for i, label in enumerate(OPTIONS)}


def generate_quiz_from_article(article: str) -> QuizItem:
    start = time.perf_counter()
    pairs = generate_questions_from_paragraph(article, n_questions=5)
    if not pairs:
        raise ValueError("Could not find enough useful answer candidates in this passage.")

    best = pairs[0]
    question = best["question"]
    correct_answer = best["answer"]
    options = _build_options(article, correct_answer)
    hints = generate_hints(article, question, correct_answer)
    return QuizItem(
        article=article,
        question=question,
        correct_answer=correct_answer,
        options=options,
        hints=hints,
        source="generated",
        latency=time.perf_counter() - start,
    )


def quiz_from_race_row(row: Dict[str, str], use_original_question=True) -> QuizItem:
    start = time.perf_counter()
    article = row["article"]
    if use_original_question:
        question = row["question"]
        correct_answer = row[row["answer"]]
        options = {label: row[label] for label in OPTIONS}
        source = "race-original"
    else:
        generated = generate_quiz_from_article(article)
        question = generated.question
        correct_answer = generated.correct_answer
        options = generated.options
        source = "generated-from-race-article"

    hints = generate_hints(article, question, correct_answer)
    return QuizItem(
        article=article,
        question=question,
        correct_answer=correct_answer,
        options=options,
        hints=hints,
        source=source,
        latency=time.perf_counter() - start,
    )


def check_answer(
    quiz: QuizItem,
    selected_label: str,
    verifier: Optional[ModelAVerifier] = None,
) -> Dict[str, object]:
    selected_text = quiz.options[selected_label]
    correct_label = next(label for label, text in quiz.options.items() if text == quiz.correct_answer)
    model_label = verifier.predict_label(quiz.article, quiz.question, quiz.options) if verifier and verifier.ready else correct_label
    return {
        "selected_label": selected_label,
        "selected_text": selected_text,
        "correct_label": correct_label,
        "correct_answer": quiz.correct_answer,
        "is_correct": selected_text == quiz.correct_answer,
        "model_prediction": model_label,
        "model_agrees": model_label == selected_label,
    }


def evaluate_verifier_on_dataset(
    verifier: Optional[ModelAVerifier] = None,
    n_samples: int = 200,
    max_rows: int = 5000,
) -> Dict[str, object]:
    """Quick Model A verifier accuracy on a reproducible RACE dataset sample."""
    verifier = verifier or ModelAVerifier()
    df = load_dataset(max_rows=max_rows)
    if df.empty or not verifier.ready:
        return {"accuracy": 0.0, "correct": 0, "total": 0}

    sample = df.sample(min(n_samples, len(df)), random_state=42)
    correct = 0
    rows = []
    for _, row in sample.iterrows():
        options = {label: str(row[label]) for label in OPTIONS}
        pred = verifier.predict_label(str(row["article"]), str(row["question"]), options)
        gold = str(row["answer"])
        is_correct = int(pred == gold)
        correct += is_correct
        rows.append({
            "id": row.get("id", ""),
            "gold": gold,
            "prediction": pred,
            "correct": is_correct,
        })

    total = len(sample)
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "rows": rows,
    }
