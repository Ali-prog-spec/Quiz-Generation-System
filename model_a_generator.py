"""
Lightweight true question generator for UI use.

Input: random paragraph text.
Output: question/answer pairs generated without reference questions.
"""

import re
from collections import Counter


STOPS = frozenset({
    "a", "an", "the", "is", "it", "its", "was", "are", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would", "can", "could",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "this", "that",
    "and", "but", "or", "not", "i", "you", "he", "she", "we", "they",
    "my", "your", "his", "our", "their", "s", "t", "also", "just", "very",
    "so", "if", "as", "up", "out", "about", "who", "what", "when", "where",
    "which", "how", "why", "them", "there", "then", "than", "more", "said",
    "however", "therefore", "although", "because",
})

NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "hundred", "thousand", "million", "dozen",
    "couple", "few", "several", "many",
}

TIME_WORDS = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "yesterday", "tomorrow", "morning", "afternoon", "evening",
    "night", "year", "month", "week", "day", "ago", "later", "earlier",
    "soon", "annual", "daily", "recently", "finally",
}

PLACE_WORDS = {
    "city", "town", "country", "street", "road", "park", "school", "hospital",
    "university", "building", "office", "store", "home", "house", "room",
    "bridge", "river", "mountain", "lake", "island", "station", "airport",
}


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(text)) if len(s.split()) >= 4]


def tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_tokens(text):
    return [t for t in tokens(text) if t not in STOPS and len(t) > 2]


def classify_answer(answer):
    ans = " ".join(tokens(answer))
    if not ans:
        return "what"
    if re.match(r"^(1[0-9]{3}|20[0-9]{2})$", ans):
        return "when"
    if str(answer).strip()[:1].isupper() and len(str(answer).split()) <= 4:
        return "who"
    if re.match(r"^\d", ans) or any(w in NUMBER_WORDS for w in ans.split()):
        return "how_many"
    if any(w in TIME_WORDS for w in ans.split()):
        return "when"
    if any(w in PLACE_WORDS for w in ans.split()):
        return "where"
    return "what"


def find_context_sentence(article, answer):
    sentences = split_sentences(article)
    if not sentences:
        return str(article)[:200]
    ans_words = set(content_tokens(answer))
    if not ans_words:
        return sentences[0]
    return max(sentences, key=lambda s: len(ans_words & set(content_tokens(s))))


def answer_span(sentence, answer):
    sent = tokens(sentence)
    ans = tokens(answer)
    for i in range(0, len(sent) - len(ans) + 1):
        if sent[i:i + len(ans)] == ans:
            return sent, i, i + len(ans)
    return sent, -1, -1


def focus_phrase(sentence, answer, max_words=7):
    sent, start, end = answer_span(sentence, answer)
    ans_set = set(tokens(answer))
    if start >= 0:
        lo = max(0, start - 7)
        hi = min(len(sent), end + 7)
        words = sent[lo:hi]
    else:
        words = sent
    words = [w for w in words if w not in ans_set and w not in STOPS and len(w) > 2]
    return " ".join(words[:max_words]) or "the passage"


def choose_candidate_answers(article, top_k=5):
    raw = str(article)
    candidates = []
    patterns = [
        r"\b\d+(?:,\d{3})*(?:\.\d+)?\b",
        r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(?:,\s*\d{4})?\b",
        r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, raw, re.I if "january" in pattern else 0):
            candidates.append(match.group(0))

    counts = Counter(content_tokens(raw))
    candidates.extend([word for word, _ in counts.most_common(top_k * 3)])

    seen, output = set(), []
    for candidate in candidates:
        clean = " ".join(tokens(candidate))
        if clean and clean not in seen and clean not in STOPS and len(clean.split()) <= 6:
            seen.add(clean)
            output.append(clean)
        if len(output) >= top_k:
            break
    return output


def generate_question(article, answer):
    ctx = find_context_sentence(article, answer)
    ans_type = classify_answer(answer)
    phrase = focus_phrase(ctx, answer)
    sent, start, end = answer_span(ctx, answer)

    if ans_type == "how_many":
        noun = "items"
        if end >= 0 and end < len(sent):
            noun = next((w for w in sent[end:end + 5] if w not in STOPS and not w.isdigit()), noun)
        return f"How many {noun} are mentioned in the passage?"
    if ans_type == "who":
        return f"Who is mentioned in this part of the passage?"
    if ans_type == "when":
        return "When did this event happen?"
    if ans_type == "where":
        return "Where did this event take place?"
    return f"What does the passage say about {phrase}?"


def generate_questions_from_paragraph(article, n_questions=5):
    answers = choose_candidate_answers(article, top_k=n_questions)
    return [{"question": generate_question(article, answer), "answer": answer} for answer in answers]
