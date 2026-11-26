"""Hybrid ranker: BM25 plus dense cosine, fused by reciprocal rank.

The number on each hit is the embedding cosine, about -1 to 1. The order is
reciprocal rank fusion of the BM25 list and the Chroma list, so a ticket both
rankers like stays above a ticket only one of them likes. The confidence cut
is on that cosine. It is not the BM25 sum and not the TF-IDF cut.

The cut is set from this seed. Worked neighbors land around 0.73-0.87.
The Okta paraphrase ranks T-1002 first at about 0.54. The Snowflake query's
nearest ticket (HubSpot) is about 0.46, with almost no gap to second place.
0.56 keeps the worked neighbors and leaves both of those under the line.
Re-measure when the corpus changes. The model is not fine-tuned.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .bm25_search import Bm25Index, _matched_terms, _tokenize
from .dense_search import DenseIndex, Embedder
from .retrieval import empty_result, finish, make_hit, query_forms

# Cosine of the fused top hit. See the module docstring for how 0.56 was chosen.
DEFAULT_MIN_SCORE = 0.56
# A query like "salesforce data issues are there, please check" embeds at
# about 0.47 against the only Salesforce ticket. That is under 0.56 because
# the sentence is vague, but the word is unique in this corpus. 0.42 lets
# that through and still rejects a single bare word (those land near 0.16)
# and the Snowflake false friend (about 0.46, and it has no unique word).
UNIQUE_COSINE_FLOOR = 0.42
RRF_K = 60
POOL = 20


@dataclass
class HybridIndex:
    bm25: Bm25Index
    dense: DenseIndex

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        path: Path,
        *,
        embedder: Embedder | None = None,
        bm25: Bm25Index | None = None,
    ) -> "HybridIndex":
        sparse = bm25 if bm25 is not None else Bm25Index.fit(frame)
        dense = DenseIndex.fit(frame, path, embedder=embedder, spell=sparse.spell)
        return cls(sparse, dense)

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
        corrected_query, spelling_edits = self.bm25.spell.rewrite(query_display)
        if not query_display or self.bm25.frame.empty:
            return empty_result(
                "hybrid",
                query_display,
                min_score,
                "Query text is empty.",
                corrected_query=corrected_query,
                spelling_edits=spelling_edits,
            )

        query_tokens = _tokenize(corrected_query, self.bm25.stop)
        bm25_scores = self.bm25.score_tokens(
            query_tokens, category=category, resolved_only=resolved_only
        )
        bm25_rank = _ranks(bm25_scores)
        dense_pairs = self.dense.query(corrected_query, limit=max(POOL, top_n, len(self.bm25.frame)))
        dense_score = {ticket_id: score for ticket_id, score in dense_pairs}
        dense_rank = {ticket_id: rank for rank, (ticket_id, _score) in enumerate(dense_pairs, start=1)}

        frame = self.bm25.frame
        fused: list[tuple[float, float, float, int]] = []
        for position, row in frame.iterrows():
            ticket_id = str(row["ticket_id"])
            if category and str(row["category"]).lower() != category.strip().lower():
                continue
            if resolved_only and str(row["status"] or "").lower() not in ("", "resolved"):
                continue
            sparse_rank = bm25_rank.get(int(position))
            dense_place = dense_rank.get(ticket_id)
            if sparse_rank is None and dense_place is None:
                continue
            # Only the leading slice of each list votes, so a zero BM25 score
            # does not drag every ticket into the fusion.
            if sparse_rank is not None and sparse_rank > POOL:
                sparse_rank = None
            if dense_place is not None and dense_place > POOL:
                dense_place = None
            if sparse_rank is None and dense_place is None:
                continue
            rrf = _rrf(sparse_rank) + _rrf(dense_place)
            fused.append(
                (
                    rrf,
                    float(dense_score.get(ticket_id, 0.0)),
                    float(bm25_scores[int(position)]),
                    int(position),
                )
            )
        fused.sort(key=lambda item: (item[0], item[1]), reverse=True)

        hits: list[dict[str, Any]] = []
        for rrf, cosine, sparse_score, position in fused[:top_n]:
            row = frame.iloc[position]
            terms: list[str] = []
            if self.bm25.model is not None and sparse_score > 0:
                terms = _matched_terms(query_tokens, self.bm25.tokens[position], self.bm25.model.idf)
            hit = make_hit(
                row,
                score=cosine,
                min_score=min_score,
                overlap_query=overlap_query,
                matched_terms=terms,
            )
            hit["bm25_score"] = None if sparse_score < 0 else round(sparse_score, 4)
            hit["dense_score"] = round(cosine, 4)
            hit["rrf_score"] = round(rrf, 4)
            hits.append(hit)
        # A runner-up can have a higher cosine than the fused winner. Only the
        # winner is compared with the cut, so a loose neighbor is not marked confident.
        # A unique history word (one ticket contains it) can clear a lower cosine
        # floor. Shared words such as "integration" cannot.
        unique = bool(hits) and _winner_has_unique_term(
            query_tokens, self.bm25.tokens, fused[0][3]
        )
        for index, hit in enumerate(hits):
            lexical = index == 0 and unique and hit["score"] >= UNIQUE_COSINE_FLOOR
            hit["above_threshold"] = index == 0 and (hit["score"] >= min_score or lexical)
        result = finish(
            "hybrid",
            query_text=query_display,
            corrected_query=corrected_query,
            spelling_edits=spelling_edits,
            min_score=min_score,
            matches=hits,
        )
        if hits and hits[0]["above_threshold"] and hits[0]["score"] < min_score:
            result["confident"] = True
            result["no_good_match"] = False
            term = _unique_terms(query_tokens, self.bm25.tokens, fused[0][3])
            shown = ", ".join(term[:3])
            result["message"] = (
                f"Confident because only this ticket contains {shown}. "
                "The embedding cosine is under the usual cut because the query is vague. "
                "Still read the resolution."
            )
        return result


def _document_frequency(token_rows: list[list[str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tokens in token_rows:
        for token in set(tokens):
            counts[token] = counts.get(token, 0) + 1
    return counts


def _unique_terms(query_tokens: list[str], token_rows: list[list[str]], position: int) -> list[str]:
    """Query words that occur in exactly one ticket, and that ticket is the winner."""
    if position < 0 or position >= len(token_rows):
        return []
    counts = _document_frequency(token_rows)
    present = set(token_rows[position])
    return [token for token in dict.fromkeys(query_tokens) if counts.get(token) == 1 and token in present]


def _winner_has_unique_term(query_tokens: list[str], token_rows: list[list[str]], position: int) -> bool:
    return bool(_unique_terms(query_tokens, token_rows, position))


def union_candidates(
    bm25: Bm25Index,
    dense: DenseIndex,
    corrected_query: str,
    *,
    category: str | None,
    resolved_only: bool,
    pool: int = POOL,
) -> list[dict[str, Any]]:
    """BM25's leading hits union the embedding hits, one row per ticket.

    A ticket that both lists return is kept once. Rank order is not a score.
    The cross-encoder replaces reciprocal rank fusion on this same set.
    """
    query_tokens = _tokenize(corrected_query, bm25.stop)
    bm25_scores = bm25.score_tokens(query_tokens, category=category, resolved_only=resolved_only)
    bm25_rank = _ranks(bm25_scores)
    dense_pairs = dense.query(corrected_query, limit=max(pool, len(bm25.frame)))
    dense_score = {ticket_id: score for ticket_id, score in dense_pairs}
    dense_rank = {ticket_id: rank for rank, (ticket_id, _score) in enumerate(dense_pairs, start=1)}

    frame = bm25.frame
    chosen: list[dict[str, Any]] = []
    for position, row in frame.iterrows():
        ticket_id = str(row["ticket_id"])
        if category and str(row["category"]).lower() != category.strip().lower():
            continue
        if resolved_only and str(row["status"] or "").lower() not in ("", "resolved"):
            continue
        sparse_rank = bm25_rank.get(int(position))
        dense_place = dense_rank.get(ticket_id)
        in_sparse = sparse_rank is not None and sparse_rank <= pool
        in_dense = dense_place is not None and dense_place <= pool
        if not in_sparse and not in_dense:
            continue
        chosen.append(
            {
                "position": int(position),
                "ticket_id": ticket_id,
                "bm25_score": float(bm25_scores[int(position)]),
                "dense_score": float(dense_score.get(ticket_id, 0.0)),
                "query_tokens": query_tokens,
            }
        )
    return chosen


def _ranks(scores: np.ndarray) -> dict[int, int]:
    order = [int(position) for position in np.argsort(-scores) if float(scores[int(position)]) > 0]
    return {position: rank for rank, position in enumerate(order, start=1)}


def _rrf(rank: int | None, k: int = RRF_K) -> float:
    if rank is None:
        return 0.0
    return 1.0 / (k + rank)


