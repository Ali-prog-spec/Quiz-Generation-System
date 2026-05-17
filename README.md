# Intelligent Reading Comprehension and Quiz Generation System

This project implements the AL2002 lab brief using the RACE-format dataset.

## Components

- Model A: true question generation plus SVM/NB answer verification.
- Model B: classical distractor ranking and extractive graduated hints.
- UI: Streamlit app with the four required screens.
- Dataset split: 80% training, 10% validation/evaluation, 10% testing.
- Default generation is strict true generation: article + selected answer only.
- The dataset reference question is used only as a metric reference, not as generator input.

## Run The UI

Install dependencies:

```powershell
pip install -r requirements.txt
```

Start the app:

```powershell
streamlit run ui/app.py
```

Or double-click `run_streamlit.bat` after Streamlit is installed.

## UI Screens

1. Article Input: paste a passage or load a random RACE sample.
2. Quiz View: generated or RACE question, four options, answer checking.
3. Hint Panel: three graduated hints and reveal-answer flow.
4. Developer Dashboard: accuracy, precision, recall, F1, confusion matrix, latency, CSV export.

## Notes

- The paragraph-only generator does not copy reference questions.
- For RACE samples, the sidebar can switch between original dataset questions and true generated questions.
- Generated questions and answers should be reviewed by a human before exam use.
- Model A verification uses a weighted SVM + NB ensemble by default.
- Model A features include weighted TF-IDF, lexical overlap, and six TF-IDF cosine similarity features.
- TF-IDF uses English stopword removal, unigrams+bigrams, sublinear TF, `min_df=2`, and `max_df=0.95`.
- Strict true generation usually scores far lower than reference-aligned generation on BLEU/ROUGE because it cannot see the human reference question.
- Train-pattern mode is enabled by default with `USE_PATTERN_RETRIEVER=1`; it retrieves question wording from the training split using answer-context TF-IDF similarity and does not read the test reference question.
