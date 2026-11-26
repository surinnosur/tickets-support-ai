"""TF-IDF cosine retrieval.

The vectorizer, the cosine, and the matched terms live in v1/ticket_utils.py.
This module adds spell correction, the resolved-ticket filter, and the hit shape.
Scores are cosine similarities, roughly in 0 to 1 on this corpus.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .retrieval import eligible_mask, empty_result, finish, make_hit, query_forms, stop_words
from .spell import SpellCorrector
from .ticket_utils_loader import ticket_utils

# Owned by v1/ticket_utils.py. Re-exported so existing imports keep working.
DEFAULT_MIN_SCORE = ticket_utils().DEFAULT_MIN_SCORE


@dataclass
class TfidfIndex:
    frame: pd.DataFrame
    model: Any
    spell: SpellCorrector

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> "TfidfIndex":
        frame = frame.reset_index(drop=True)
        utils = ticket_utils()
        texts = [] if frame.empty else frame["search_text"].astype(str).tolist()
        spell = SpellCorrector.fit(texts)
        model = utils.fit_tfidf(texts, preprocessor=spell.correct, stops=stop_words())
        return cls(frame, model, spell)

    @property
    def vectorizer(self):
        return self.model.vectorizer

    @property
    def matrix(self):
        return self.model.matrix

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
        query_display, query_indexed, overlap_query = query_forms(subject, description, text)
        corrected_query, spelling_edits = self.spell.rewrite(query_display)
        if not query_indexed or self.frame.empty:
            return empty_result(
                "tfidf",
                query_display,
                min_score,
                "Query text is empty.",
                corrected_query=corrected_query,
                spelling_edits=spelling_edits,
            )

        query_vector = self.model.query_vector(query_indexed)
        scores = self.model.scores(query_indexed)
        scores = np.asarray(scores, dtype=float)
        scores = np.where(eligible_mask(self.frame, category, resolved_only), scores, -1.0)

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
                    matched_terms=self.model.matched_terms(query_vector, int(position)),
                )
            )
            if len(hits) >= top_n:
                break
        return finish(
            "tfidf",
            query_text=query_display,
            corrected_query=corrected_query,
            spelling_edits=spelling_edits,
            min_score=min_score,
            matches=hits,
        )
