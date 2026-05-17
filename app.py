import os
import sys
from datetime import datetime

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from inference import (  # noqa: E402
    ModelAVerifier,
    check_answer,
    evaluate_verifier_on_dataset,
    generate_quiz_from_article,
    quiz_from_race_row,
    random_race_sample,
)


st.set_page_config(
    page_title="Intelligent RC Quiz Generator",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    .main .block-container {max-width: 1180px; padding-top: 1.2rem;}
    .metric-card {
        border: 1px solid #d6dae3;
        border-radius: 8px;
        padding: 14px 16px;
        background: #ffffff;
    }
    .question-box {
        border-left: 5px solid #2f6fed;
        background: #f7f9ff;
        color: #b42318;
        padding: 18px 20px;
        border-radius: 8px;
        margin-bottom: 12px;
        font-size: 1.08rem;
        font-weight: 650;
    }
    .ok {color: #0f7b3b; font-weight: 700;}
    .bad {color: #b42318; font-weight: 700;}
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state():
    defaults = {
        "article": "",
        "race_row": None,
        "quiz": None,
        "selected": None,
        "result": None,
        "logs": [],
        "used_hints": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


@st.cache_resource(show_spinner=False)
def get_verifier():
    return ModelAVerifier()


@st.cache_data(show_spinner=False)
def get_dataset_accuracy(n_samples=200, max_rows=5000):
    return evaluate_verifier_on_dataset(n_samples=n_samples, max_rows=max_rows)


def log_result(result, latency):
    entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "selected": result["selected_label"],
        "correct": result["correct_label"],
        "is_correct": int(result["is_correct"]),
        "model_prediction": result["model_prediction"],
        "model_agrees": int(result["model_agrees"]),
        "latency_sec": round(float(latency), 3),
    }
    st.session_state.logs.append(entry)


def analytics_frame():
    return pd.DataFrame(st.session_state.logs)


init_state()
verifier = get_verifier()

st.sidebar.title("RC Quiz System")
st.sidebar.caption("Model A: question generation + answer verification")
st.sidebar.caption("Model B: distractors + graduated hints")

if verifier.ready:
    st.sidebar.success("Saved Model A verifier loaded")
else:
    st.sidebar.warning("Saved verifier not found. UI will still use generated answer keys.")

mode = st.sidebar.radio(
    "Question source",
    ["Generate from pasted article", "Load RACE sample"],
    index=0,
)

use_original_race = st.sidebar.checkbox(
    "Use original RACE question for random samples",
    value=False,
    help="Keep this off for true generation. Turn it on only for dataset-original quiz demo mode.",
)

with st.sidebar.expander("Example paragraphs"):
    st.code(
        "Marie Curie discovered radium with Pierre Curie in 1898. Their research helped doctors treat cancer. She won two Nobel Prizes and became one of the most important scientists in history.",
        language="text",
    )
    st.code(
        "The Amazon rainforest is the largest tropical rainforest in the world. It produces oxygen, stores carbon dioxide, and provides a home for millions of plants and animals. However, deforestation is destroying large parts of the forest every year.",
        language="text",
    )

tab_input, tab_quiz, tab_hints, tab_dev = st.tabs(
    ["1. Article Input", "2. Quiz View", "3. Hint Panel", "4. Developer Dashboard"]
)

with tab_input:
    st.title("Intelligent Reading Comprehension and Quiz Generation")
    st.write("Paste a passage or load a RACE example, then generate a multiple-choice quiz.")

    col_a, col_b = st.columns([1, 1])
    with col_a:
        if st.button("Load random RACE sample", use_container_width=True):
            row = random_race_sample()
            st.session_state.race_row = row
            st.session_state.article = row["article"]
            st.session_state.quiz = None
            st.session_state.result = None
            st.session_state.used_hints = 0
    with col_b:
        if st.button("Clear current quiz", use_container_width=True):
            st.session_state.article = ""
            st.session_state.race_row = None
            st.session_state.quiz = None
            st.session_state.result = None
            st.session_state.used_hints = 0

    article = st.text_area(
        "Reading passage",
        value=st.session_state.article,
        height=280,
        placeholder="Paste a reading passage here...",
    )
    st.session_state.article = article

    generate_clicked = st.button("Submit and generate quiz", type="primary")
    if generate_clicked:
        if not article.strip():
            st.error("Please paste or load a passage first.")
        else:
            with st.spinner("Running Model A and Model B inference..."):
                try:
                    if mode == "Load RACE sample" and st.session_state.race_row:
                        quiz = quiz_from_race_row(st.session_state.race_row, use_original_question=use_original_race)
                    elif st.session_state.race_row and article == st.session_state.race_row["article"] and use_original_race:
                        quiz = quiz_from_race_row(st.session_state.race_row, use_original_question=True)
                    else:
                        quiz = generate_quiz_from_article(article)
                    st.session_state.quiz = quiz
                    st.session_state.result = None
                    st.session_state.used_hints = 0
                    st.success("Quiz generated. Open the Quiz View tab.")
                except Exception as exc:
                    st.error(f"Could not generate a quiz: {exc}")

with tab_quiz:
    st.header("Question & Answer Quiz View")
    quiz = st.session_state.quiz
    if quiz is None:
        st.info("Generate a quiz from the Article Input tab first.")
    else:
        st.markdown(f"<div class='question-box'><b>Question</b><br>{quiz.question}</div>", unsafe_allow_html=True)
        labels = list(quiz.options.keys())
        selected = st.radio(
            "Choose one option",
            labels,
            format_func=lambda label: f"{label}. {quiz.options[label]}",
            key="selected_option",
        )
        st.session_state.selected = selected

        if st.button("Check answer", type="primary"):
            with st.spinner("Model A is verifying your answer..."):
                result = check_answer(quiz, selected, verifier)
                st.session_state.result = result
                log_result(result, quiz.latency)

        if st.session_state.result:
            result = st.session_state.result
            if result["is_correct"]:
                st.markdown("<p class='ok'>Correct answer.</p>", unsafe_allow_html=True)
            else:
                st.markdown("<p class='bad'>Incorrect answer.</p>", unsafe_allow_html=True)
            st.write(f"Correct option: **{result['correct_label']}** — {result['correct_answer']}")
            st.write(f"Model A verifier prediction: **{result['model_prediction']}**")

        with st.expander("Quiz details"):
            st.write(f"Source: `{quiz.source}`")
            st.write(f"Inference latency: `{quiz.latency:.3f}` seconds")
            st.write("Correct answer is AI-generated or dataset-derived and should be reviewed before exam use.")

with tab_hints:
    st.header("Hint Panel")
    quiz = st.session_state.quiz
    if quiz is None:
        st.info("Generate a quiz first.")
    else:
        hint_keys   = list(quiz.hints.keys())
        used        = st.session_state.used_hints   # 0, 1, 2, or 3
        hint_labels = ["💡 Hint 1 — General", "🔍 Hint 2 — Specific", "🎯 Hint 3 — Near-Explicit"]

        # ── Show already-revealed hints ──────────────────────────
        for idx in range(used):
            key = hint_keys[idx]
            label = hint_labels[idx] if idx < len(hint_labels) else key
            st.success(f"**{label}**")
            st.write(quiz.hints[key])
            st.divider()

        # ── Show reveal button for the next locked hint ──────────
        if used < 3:
            next_label = hint_labels[used] if used < len(hint_labels) else hint_keys[used]
            st.info(f"🔒 {next_label} is locked. Click below to reveal it.")
            if st.button(f"Reveal {next_label}", key=f"hint_btn_{used}"):
                st.session_state.used_hints += 1
                st.rerun()
        else:
            # All 3 hints revealed — show Reveal Answer
            st.success("✅ All hints have been revealed!")
            if st.button("🎯 Reveal Answer", type="primary"):
                st.balloons()
                st.success(f"**Correct Answer:** {quiz.correct_answer}")

with tab_dev:
    st.header("Developer / Analytics Dashboard")
    st.caption("This page separates overall model accuracy from your current quiz-session accuracy.")

    with st.spinner("Computing quick Model A dataset accuracy..."):
        eval_result = get_dataset_accuracy()
    e1, e2, e3 = st.columns(3)
    e1.metric("Model A Dataset Accuracy", f"{eval_result['accuracy']:.2f}")
    e2.metric("Correct / Total", f"{eval_result['correct']} / {eval_result['total']}")
    e3.metric("Evaluation Split", "sampled RACE rows")
    st.caption(
        "Dataset accuracy is measured by asking Model A to choose A/B/C/D on a fixed sample. "
        "It is different from your session score below."
    )

    df = analytics_frame()
    if df.empty:
        st.info("No quiz attempts logged yet. Answer at least one question to see your session accuracy.")
    else:
        y_true = df["correct"]
        y_pred = df["selected"]
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Your Quiz Accuracy", f"{acc:.2f}")
        c2.metric("Session Precision", f"{prec:.2f}")
        c3.metric("Session Recall", f"{rec:.2f}")
        c4.metric("Session F1-Score", f"{f1:.2f}")
        st.caption(
            "If you answered 1 question and it was wrong, this shows 0.00 because your score is 0/1."
        )

        st.subheader("Confusion Matrix")
        labels = ["A", "B", "C", "D"]
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        st.dataframe(pd.DataFrame(cm, index=labels, columns=labels), use_container_width=True)
        st.caption("Rows are correct labels. Columns are the answers selected by the user.")

        st.subheader("Session Log")
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "Export session log CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="quiz_session_log.csv",
            mime="text/csv",
        )

    st.subheader("Model B Session Metrics")
    if df.empty:
        st.write("Distractor ranking metrics appear after attempts are logged.")
    else:
        st.metric("Distractor Ranking Accuracy", f"{df['is_correct'].mean():.2f}")
        st.metric("Average Inference Time", f"{df['latency_sec'].mean():.3f}s")
