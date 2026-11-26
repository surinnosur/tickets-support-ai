"""Pieces both rankers share: query text, stop words, and the hit shape.

Scoring stays in tfidf_search.py and bm25_search.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .cleaning import build_search_text
from .ticket_utils_loader import ticket_utils

DOMAIN_STOP_WORDS = {"customer", "customers"}


def stop_words() -> set[str]:
    words = set(ENGLISH_STOP_WORDS)
    words.update(word.replace("'", "") for word in list(words))
    words.update(DOMAIN_STOP_WORDS)
    return words


def ticket_document(row: pd.Series) -> str:
    """Subject once, description, and tags. Shared by BM25 and the dense index.

    Hyphens in tags become spaces. Resolution notes stay out of this string.
    """
    tags = row["tags"]
    if isinstance(tags, str):
        tag_text = tags.replace("-", " ")
    else:
        tag_text = " ".join(str(tag).replace("-", " ") for tag in list(tags or []))
    return f"{row['subject']}\n{row['description']}\n{tag_text}".strip()


def query_forms(subject: str, description: str, text: str) -> tuple[str, str, str]:
    """Return display text, TF-IDF indexed text, and text for keyword overlap.

    Freeform `text` is used as-is. Otherwise the subject is repeated the way
    historical search_text is built for TF-IDF. BM25 uses the display text,
    subject once. The starter overlap scorer also sees the subject once.
    """
    subject = (subject or "").strip()
    description = (description or "").strip()
    text = (text or "").strip()
    if text:
        return text, text, text
    display = "\n\n".join(part for part in (subject, description) if part)
    indexed = build_search_text(subject, description, [])
    overlap = " ".join(part for part in (subject, description) if part)
    return display, indexed, overlap


def keyword_overlap(overlap_query: str, subject: str, description: str) -> float:
    utils = ticket_utils()
    historical = f"{subject} {description}"
    score = utils.keyword_overlap_score(
        utils.normalize_text(overlap_query),
        utils.normalize_text(historical),
    )
    return round(float(score), 4)


def eligible_mask(frame: pd.DataFrame, category: str | None, resolved_only: bool) -> np.ndarray:
    eligible = np.ones(len(frame), dtype=bool)
    if resolved_only and "status" in frame.columns:
        status = frame["status"].fillna("").str.lower()
        eligible &= status.isin(["", "resolved"]).to_numpy()
    if category:
        eligible &= frame["category"].fillna("").str.lower().eq(category.strip().lower()).to_numpy()
    return eligible


def iso_date(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "isoformat"):
        return value.isoformat()
    text = str(value).strip()
    return text or None


def make_hit(
    row: pd.Series,
    *,
    score: float,
    min_score: float,
    overlap_query: str,
    matched_terms: list[str],
) -> dict[str, Any]:
    return {
        "ticket_id": row["ticket_id"],
        "score": round(score, 4),
        "above_threshold": score >= min_score,
        "keyword_overlap": keyword_overlap(overlap_query, row["subject"], row["description"]),
        "category": row["category"],
        "subject": row["subject"],
        "description": row["description"],
        "resolution_notes": row["resolution_notes"],
        "tags": list(row["tags"]),
        "status": row["status"],
        "created_at": iso_date(row["created_at"]),
        "matched_terms": matched_terms,
    }


def empty_result(
    approach: str,
    query_text: str,
    min_score: float,
    message: str,
    *,
    corrected_query: str | None = None,
    spelling_edits: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "approach": approach,
        "implemented": True,
        "message": message,
        "query_text": query_text,
        "corrected_query": query_text if corrected_query is None else corrected_query,
        "spelling_edits": spelling_edits or [],
        "min_score": min_score,
        "confident": False,
        "no_good_match": True,
        "matches": [],
    }


def finish(
    approach: str,
    *,
    query_text: str,
    corrected_query: str,
    spelling_edits: list[dict[str, str]],
    min_score: float,
    matches: list[dict[str, Any]],
) -> dict[str, Any]:
    best = matches[0]["score"] if matches else 0.0
    confident = bool(matches) and best >= min_score
    return {
        "approach": approach,
        "implemented": True,
        "message": None,
        "query_text": query_text,
        "corrected_query": corrected_query,
        "spelling_edits": spelling_edits,
        "min_score": min_score,
        "confident": confident,
        "no_good_match": not confident,
        "matches": matches,
    }
