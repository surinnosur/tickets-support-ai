"""v1 retrieval: TF-IDF cosine over subject, description, and tags.

Ranking methods are fit_tfidf, TfidfModel, and find_top_matches.
keyword_overlap_score is the original overlap diagnostic. It is not the ranker:
it divides by the query size and keeps stop words, so the query "the" scores 1.0.
"""

from __future__ import annotations

import json
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Clear lexical matches on this seed land around 0.45-0.80. A wrong neighbor
# that only shares "integration" / "failing" lands near 0.26.
DEFAULT_MIN_SCORE = 0.28
DEFAULT_TOP_N = 5

_TOKEN = re.compile(r"[^a-z0-9\s]")


def load_tickets(path):
    """Load a list of ticket dicts from a JSON file shaped like data/tickets.json."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return data.get("tickets", data.get("new_tickets", []))


def normalize_text(text):
    """Lowercase, strip punctuation, and split into a set of word tokens.

    Used by keyword_overlap_score. TF-IDF uses its own analyzer.
    """
    text = "" if text is None else str(text).lower()
    text = _TOKEN.sub(" ", text)
    return set(text.split())


def keyword_overlap_score(tokens_a, tokens_b):
    """Overlap |A ∩ B| / |A|. Diagnostic only. Do not rank with this."""
    if not tokens_a:
        return 0.0
    shared = tokens_a & tokens_b
    return len(shared) / len(tokens_a)


def default_stop_words():
    """English stops, apostrophes removed, plus customer / customers."""
    words = set(ENGLISH_STOP_WORDS)
    words.update(word.replace("'", "") for word in list(words))
    words.update({"customer", "customers"})
    return sorted(words)


def build_search_text(subject, description, tags):
    """Subject twice, then description, then tags. Resolution notes stay out.

    Repeating the subject lets the title outweigh a long description.
    Hyphens in tags become spaces so password-reset matches those words.
    """
    subject = "" if subject is None else str(subject)
    description = "" if description is None else str(description)
    if isinstance(tags, str):
        tags = [part.strip() for part in tags.split(",") if part.strip()]
    tag_text = " ".join(str(tag).replace("-", " ") for tag in (tags or []))
    return f"{subject}\n{subject}\n{description}\n{tag_text}".strip()


def document_text(ticket):
    """Indexed text for one historical ticket dict."""
    return build_search_text(
        ticket.get("subject", ""),
        ticket.get("description", ""),
        ticket.get("tags") or [],
    )


def is_resolved(ticket):
    status = str(ticket.get("status") or "").strip().lower()
    return status in ("", "resolved")


class TfidfModel:
    """A fitted unigram+bigram TF-IDF matrix and the vectorizer that built it."""

    def __init__(self, vectorizer, matrix):
        self.vectorizer = vectorizer
        self.matrix = matrix

    def query_vector(self, query):
        return self.vectorizer.transform(["" if query is None else str(query)])

    def scores(self, query):
        """Cosine of one query against every fitted document. Empty index -> []."""
        if self.matrix.shape[0] == 0:
            return np.zeros(0, dtype=float)
        return np.asarray(
            cosine_similarity(self.query_vector(query), self.matrix).ravel(),
            dtype=float,
        )

    def matched_terms(self, query_vector, row_index, limit=6):
        """Terms with the largest product of query weight and document weight."""
        if self.matrix.shape[0] == 0:
            return []
        weights = query_vector.multiply(self.matrix[int(row_index)]).toarray().ravel()
        if weights.size == 0 or float(weights.max()) <= 0:
            return []
        names = self.vectorizer.get_feature_names_out()
        top = np.argsort(-weights)[:limit]
        return [str(names[index]) for index in top if weights[index] > 0]


def fit_tfidf(documents, *, preprocessor=None, stops=None):
    """Fit TF-IDF on document strings.

    preprocessor is optional and runs inside the vectorizer, so the same
    function is applied to the query at score time. An empty document list
    fits a placeholder and then drops that row, leaving a usable empty matrix.
    """
    empty = len(documents) == 0
    texts = ["placeholder"] if empty else ["" if text is None else str(text) for text in documents]
    vectorizer = TfidfVectorizer(
        preprocessor=preprocessor,
        stop_words=list(default_stop_words() if stops is None else stops),
        ngram_range=(1, 2),
        sublinear_tf=True,
        lowercase=False,
    )
    matrix = vectorizer.fit_transform(texts)
    if empty:
        matrix = matrix[:0]
    return TfidfModel(vectorizer, matrix)


def find_top_matches(new_ticket_text, historical_tickets, top_n=DEFAULT_TOP_N):
    """Rank resolved historical tickets by TF-IDF cosine against new_ticket_text.

    Returns (ticket, score) pairs, highest first. Scores at or below 0 are
    omitted. The caller compares the top score with DEFAULT_MIN_SCORE.
    Fits a new model on this call. Forty tickets is cheap. A long-lived
    process should call fit_tfidf once and reuse the model.
    """
    query = "" if new_ticket_text is None else str(new_ticket_text).strip()
    eligible = [ticket for ticket in (historical_tickets or []) if is_resolved(ticket)]
    if not query or not eligible:
        return []
    model = fit_tfidf([document_text(ticket) for ticket in eligible])
    scores = model.scores(query)
    ranked = []
    for position in np.argsort(-scores):
        score = float(scores[int(position)])
        if score <= 0:
            break
        ranked.append((eligible[int(position)], score))
        if len(ranked) >= top_n:
            break
    return ranked
