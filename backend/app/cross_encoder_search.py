"""Cross-encoder rerank of the BM25 and embedding union.

The candidate set is the same pool hybrid uses: the leading BM25 hits plus
the leading MiniLM hits, with duplicate tickets removed. Reciprocal rank
fusion is not applied. A cross-encoder scores each remaining (query, ticket)
pair, and the top results follow that score.

The printed score is a sigmoid of the ms-marco MiniLM logit, about 0 to 1.
It is not a cosine and not a BM25 sum. On this seed the worked neighbors
land about 0.83 to 0.99. The Snowflake query's nearest ticket scores about
0.61, so 0.70 leaves it as insufficient data. A real neighbor such as the
password-reset email clears the cut. Below the cut the response says
"Insufficient data" and does not treat the neighbors as a match.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd

from .bm25_search import _matched_terms
from .hybrid_search import HybridIndex, union_candidates
from .retrieval import empty_result, finish, make_hit, query_forms, ticket_document

# cross-encoder/ms-marco-MiniLM-L-6-v2. Not fine-tuned on these tickets.
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Sigmoid of the logit. 0.70 sits between the Snowflake neighbor (~0.61)
# and the weakest worked neighbor on the seed (~0.83).
DEFAULT_MIN_SCORE = 0.70
INSUFFICIENT = "Insufficient data"


class PairScorer(Protocol):
    def score(self, query: str, documents: list[str]) -> np.ndarray: ...


class MsMarcoCrossEncoder:
    """Off-the-shelf cross-encoder. Loaded once. Not fine-tuned."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu")

    def score(self, query: str, documents: list[str]) -> np.ndarray:
        if not documents:
            return np.zeros(0, dtype=float)
        import torch

        # This checkpoint's default activation is the identity, so the raw
        # value is a logit. Sigmoid makes the cut a match score on 0 to 1.
        values = self.model.predict(
            [(query, document) for document in documents],
            show_progress_bar=False,
            activation_fct=torch.nn.Identity(),
        )
        logits = np.asarray(values, dtype=float).reshape(-1)
        return 1.0 / (1.0 + np.exp(-logits))


@dataclass
class CrossEncoderIndex:
    hybrid: HybridIndex
    ranker: PairScorer

    @classmethod
    def fit(cls, hybrid: HybridIndex, *, ranker: PairScorer | None = None) -> "CrossEncoderIndex":
        return cls(hybrid, ranker if ranker is not None else MsMarcoCrossEncoder())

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
        corrected_query, spelling_edits = self.hybrid.bm25.spell.rewrite(query_display)
        if not query_display or self.hybrid.bm25.frame.empty:
            result = empty_result(
                "cross_encoder",
                query_display,
                min_score,
                INSUFFICIENT if query_display else "Query text is empty.",
                corrected_query=corrected_query,
                spelling_edits=spelling_edits,
            )
            return result

        candidates = union_candidates(
            self.hybrid.bm25,
            self.hybrid.dense,
            corrected_query,
            category=category,
            resolved_only=resolved_only,
        )
        if not candidates:
            return empty_result(
                "cross_encoder",
                query_display,
                min_score,
                INSUFFICIENT,
                corrected_query=corrected_query,
                spelling_edits=spelling_edits,
            )

        frame = self.hybrid.bm25.frame
        documents = [
            self.hybrid.bm25.spell.correct(ticket_document(frame.iloc[item["position"]]))
            for item in candidates
        ]
        scores = self.ranker.score(corrected_query, documents)
        if len(scores) != len(candidates):
            raise RuntimeError("Cross-encoder returned a score for a different number of tickets.")

        order = sorted(
            range(len(candidates)),
            key=lambda index: (float(scores[index]), candidates[index]["dense_score"]),
            reverse=True,
        )
        hits: list[dict[str, Any]] = []
        bm25 = self.hybrid.bm25
        for index in order[:top_n]:
            item = candidates[index]
            row = frame.iloc[item["position"]]
            score = float(scores[index])
            terms: list[str] = []
            if bm25.model is not None and item["bm25_score"] > 0:
                terms = _matched_terms(
                    item["query_tokens"],
                    bm25.tokens[item["position"]],
                    bm25.model.idf,
                )
            hit = make_hit(
                row,
                score=score,
                min_score=min_score,
                overlap_query=overlap_query,
                matched_terms=terms,
            )
            hit["bm25_score"] = None if item["bm25_score"] < 0 else round(item["bm25_score"], 4)
            hit["dense_score"] = round(item["dense_score"], 4)
            hit["cross_encoder_score"] = round(score, 4)
            hits.append(hit)

        for index, hit in enumerate(hits):
            hit["above_threshold"] = index == 0 and hit["score"] >= min_score
        result = finish(
            "cross_encoder",
            query_text=query_display,
            corrected_query=corrected_query,
            spelling_edits=spelling_edits,
            min_score=min_score,
            matches=hits,
        )
        if not result["confident"]:
            result["message"] = INSUFFICIENT
            result["no_good_match"] = True
        return result
