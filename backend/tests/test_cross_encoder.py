"""Cross-encoder rerank of the BM25 and dense union.

The scorer in the fast tests is a stub. One test loads ms-marco MiniLM on
the seed and checks a real neighbor against the Snowflake false friend.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from app.cross_encoder_search import INSUFFICIENT, CrossEncoderIndex
from app.hybrid_search import HybridIndex


def _frame() -> pd.DataFrame:
    rows = [
        {
            "ticket_id": "A",
            "category": "auth",
            "subject": "alpha login outage",
            "description": "alpha password reset email",
            "resolution_notes": "fixed alpha",
            "tags": ["alpha"],
            "created_at": "2025-10-01",
            "status": "resolved",
            "search_text": "alpha",
        },
        {
            "ticket_id": "B",
            "category": "render",
            "subject": "beta chart blank",
            "description": "beta revenue chart white box",
            "resolution_notes": "fixed beta",
            "tags": ["beta"],
            "created_at": "2025-10-02",
            "status": "resolved",
            "search_text": "beta",
        },
        {
            "ticket_id": "C",
            "category": "billing",
            "subject": "gamma invoice seats",
            "description": "gamma charged twice",
            "resolution_notes": "fixed gamma",
            "tags": ["gamma"],
            "created_at": "2025-10-03",
            "status": "resolved",
            "search_text": "gamma",
        },
    ]
    return pd.DataFrame(rows)


class _AxisEmbedder:
    axes = ("alpha", "beta", "gamma")

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lowered = text.lower()
            vector = np.array([1.0 if axis in lowered else 0.0 for axis in self.axes], dtype=float)
            norm = np.linalg.norm(vector)
            rows.append(vector / norm if norm else vector)
        return np.vstack(rows)


class _OverlapScorer:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def score(self, query: str, documents: list[str]) -> np.ndarray:
        self.calls.append(documents)
        query_words = set(query.lower().split())
        values = []
        for document in documents:
            shared = query_words & set(document.lower().split())
            values.append(len(shared) / max(len(query_words), 1))
        return np.asarray(values, dtype=float)


def test_union_is_deduped_and_ordered_by_the_cross_encoder(tmp_path: Path):
    hybrid = HybridIndex.fit(_frame(), tmp_path / "chroma", embedder=_AxisEmbedder())
    scorer = _OverlapScorer()
    index = CrossEncoderIndex.fit(hybrid, ranker=scorer)
    result = index.search(subject="alpha login", description="password reset email", top_n=5)
    assert result["approach"] == "cross_encoder"
    assert result["matches"][0]["ticket_id"] == "A"
    assert result["confident"] is True
    assert result["message"] is None
    assert "rrf_score" not in result["matches"][0]
    assert result["matches"][0]["cross_encoder_score"] == result["matches"][0]["score"]
    assert len(result["matches"]) <= 5
    # Each ticket is scored once, even if BM25 and the embedder both returned it.
    assert len(scorer.calls) == 1
    assert len(scorer.calls[0]) == len(set(scorer.calls[0]))


def test_low_cross_encoder_score_is_insufficient_data(tmp_path: Path):
    hybrid = HybridIndex.fit(_frame(), tmp_path / "chroma", embedder=_AxisEmbedder())

    class _Low:
        def score(self, query: str, documents: list[str]) -> np.ndarray:
            return np.zeros(len(documents), dtype=float)

    result = CrossEncoderIndex.fit(hybrid, ranker=_Low()).search(subject="alpha login", description="outage")
    assert result["confident"] is False
    assert result["no_good_match"] is True
    assert result["message"] == INSUFFICIENT
    assert result["matches"]
    assert result["matches"][0]["above_threshold"] is False


def test_empty_query_and_category_filter(tmp_path: Path):
    hybrid = HybridIndex.fit(_frame(), tmp_path / "chroma", embedder=_AxisEmbedder())
    index = CrossEncoderIndex.fit(hybrid, ranker=_OverlapScorer())
    empty = index.search(subject=" ", description=" ")
    assert empty["matches"] == []
    assert empty["confident"] is False
    billing = index.search(subject="gamma invoice", description="seats", category="billing")
    assert billing["matches"]
    assert all(hit["category"] == "billing" for hit in billing["matches"])


def test_msmarco_matches_password_reset_and_refuses_snowflake(tmp_path: Path):
    from app.cleaning import clean_tickets, load_tickets_frame
    from app.config import settings
    from app.cross_encoder_search import DEFAULT_MIN_SCORE
    from app.scenarios import SCENARIOS

    frame, _report = clean_tickets(load_tickets_frame(settings.tickets_json))
    hybrid = HybridIndex.fit(frame, tmp_path / "chroma")
    index = CrossEncoderIndex.fit(hybrid)

    def scenario(scenario_id: str) -> dict:
        return next(item for item in SCENARIOS if item["id"] == scenario_id)

    password = scenario("nt1-password-email")
    matched = index.search(subject=password["subject"], description=password["description"], top_n=5)
    assert len(matched["matches"]) == 5
    assert matched["matches"][0]["ticket_id"] == "T-1001"
    assert matched["matches"][0]["score"] >= DEFAULT_MIN_SCORE
    assert matched["confident"] is True
    assert matched["message"] is None

    snowflake = scenario("nt4-snowflake")
    missed = index.search(subject=snowflake["subject"], description=snowflake["description"], top_n=5)
    assert missed["confident"] is False
    assert missed["message"] == INSUFFICIENT
    assert missed["matches"][0]["score"] < DEFAULT_MIN_SCORE
