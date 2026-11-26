"""BM25 retrieval, separate from the TF-IDF index.

Same cleaned tickets, same spell corrector, different score. Documents are
the subject once, the description, and the tags. BM25 already saturates
term frequency and normalizes length, so the subject is not repeated the
way it is for cosine TF-IDF. Scores are unbounded sums, not cosine values,
and they must not be compared with the 0.28 TF-IDF cut.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from .retrieval import (
    eligible_mask,
    empty_result,
    finish,
    make_hit,
    query_forms,
    stop_words,
    ticket_document,
)
from .spell import SpellCorrector

# On this seed the real neighbors score about 20-31 and the Snowflake
# false friend (HubSpot, shared "integration"/"failing") scores about 17.
# The cut sits between them. It is not a probability and not a cosine.
DEFAULT_MIN_SCORE = 19.0

_TOKEN = re.compile(r"(?u)\b\w\w+\b")


@dataclass
class Bm25Index:
    frame: pd.DataFrame
    tokens: list[list[str]]
    model: BM25Okapi | None
    spell: SpellCorrector
    stop: set[str]

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> "Bm25Index":
        frame = frame.reset_index(drop=True)
        documents = [_document_text(row) for _, row in frame.iterrows()]
        spell = SpellCorrector.fit(documents)
        stop = stop_words()
        tokens = [_tokenize(spell.correct(text), stop) for text in documents]
        model = BM25Okapi(tokens) if any(tokens) else None
        return cls(frame, tokens, model, spell, stop)

    def search(
        self,
        *,
        subject: str = "",
        description: str = "",
        text: str = "",
        top_n: int = 5,
        min_score: float = DEFAULT_MIN_SCORE,
        category: str | None = None,
        resolved_only: bool = True,
    ) -> dict[str, Any]:
        query_display, _indexed, overlap_query = query_forms(subject, description, text)
        corrected_query, spelling_edits = self.spell.rewrite(query_display)
        if not query_display or self.frame.empty or self.model is None:
            return empty_result(
                "bm25",
                query_display,
                min_score,
                "Query text is empty.",
                corrected_query=corrected_query,
                spelling_edits=spelling_edits,
            )

        query_tokens = _tokenize(corrected_query, self.stop)
        scores = self.score_tokens(query_tokens, category=category, resolved_only=resolved_only)

        hits: list[dict[str, Any]] = []
        for position in np.argsort(-scores):
            score = float(scores[position])
            if score <= 0:
                continue
            row = self.frame.iloc[int(position)]
            hits.append(
                make_hit(
                    row,
                    score=score,
                    min_score=min_score,
                    overlap_query=overlap_query,
                    matched_terms=_matched_terms(query_tokens, self.tokens[int(position)], self.model.idf),
                )
            )
            if len(hits) >= top_n:
                break
        return finish(
            "bm25",
            query_text=query_display,
            corrected_query=corrected_query,
            spelling_edits=spelling_edits,
            min_score=min_score,
            matches=hits,
        )

    def score_tokens(
        self,
        query_tokens: list[str],
        *,
        category: str | None = None,
        resolved_only: bool = True,
    ) -> np.ndarray:
        if self.model is None or self.frame.empty:
            return np.zeros(len(self.frame), dtype=float)
        scores = np.asarray(self.model.get_scores(query_tokens), dtype=float)
        return np.where(eligible_mask(self.frame, category, resolved_only), scores, -1.0)


def _document_text(row: pd.Series) -> str:
    return ticket_document(row)


def _tokenize(text: str, stop: set[str]) -> list[str]:
    return [token for token in _TOKEN.findall(text) if token not in stop]


def _matched_terms(query_tokens: list[str], doc_tokens: list[str], idf: dict[str, float], limit: int = 6) -> list[str]:
    present = set(doc_tokens)
    terms = list(dict.fromkeys(token for token in query_tokens if token in present))
    terms.sort(key=lambda token: idf.get(token, 0.0), reverse=True)
    return terms[:limit]
