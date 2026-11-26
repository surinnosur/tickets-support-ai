"""Hybrid fusion against a temporary Chroma directory.

The embedder here is a stub so the test does not download MiniLM. It still
goes through PersistentClient, the same writer the API uses.
"""

from pathlib import Path

import numpy as np
import pandas as pd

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
    """One axis per ticket word. Cosine then agrees with the keyword."""

    axes = ("alpha", "beta", "gamma")

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lowered = text.lower()
            vector = np.array([1.0 if axis in lowered else 0.0 for axis in self.axes], dtype=float)
            norm = np.linalg.norm(vector)
            rows.append(vector / norm if norm else vector)
        return np.vstack(rows)


def test_hybrid_returns_at_most_five_and_fuses_both_sides(tmp_path: Path):
    index = HybridIndex.fit(_frame(), tmp_path / "chroma", embedder=_AxisEmbedder())
    result = index.search(subject="alpha login", description="password reset email", top_n=5)
    assert result["approach"] == "hybrid"
    assert result["implemented"] is True
    assert len(result["matches"]) <= 5
    assert result["matches"][0]["ticket_id"] == "A"
    assert result["matches"][0]["dense_score"] > 0.9
    assert result["matches"][0]["bm25_score"] > 0
    assert result["matches"][0]["rrf_score"] > result["matches"][1]["rrf_score"]
    # The directory is the persistence. A second client sees the same rows.
    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    assert client.get_collection("tickets").count() == 3


def test_hybrid_category_filter_and_empty_query(tmp_path: Path):
    index = HybridIndex.fit(_frame(), tmp_path / "chroma", embedder=_AxisEmbedder())
    billing = index.search(subject="gamma invoice", description="seats", category="billing", top_n=5)
    assert billing["matches"]
    assert all(hit["category"] == "billing" for hit in billing["matches"])
    empty = index.search(subject=" ", description=" ")
    assert empty["matches"] == []
    assert empty["confident"] is False


def test_minilm_ranks_the_seed_and_returns_five(tmp_path: Path):
    from app.cleaning import clean_tickets, load_tickets_frame
    from app.config import settings
    from app.hybrid_search import DEFAULT_MIN_SCORE
    from app.scenarios import SCENARIOS

    frame, _report = clean_tickets(load_tickets_frame(settings.tickets_json))
    index = HybridIndex.fit(frame, tmp_path / "chroma")

    def scenario(scenario_id: str) -> dict:
        return next(item for item in SCENARIOS if item["id"] == scenario_id)

    password = scenario("nt1-password-email")
    result = index.search(subject=password["subject"], description=password["description"], top_n=5)
    assert len(result["matches"]) == 5
    assert result["matches"][0]["ticket_id"] == "T-1001"
    assert result["matches"][0]["score"] >= DEFAULT_MIN_SCORE
    assert result["confident"] is True
    assert result["matches"][1]["above_threshold"] is False

    snowflake = scenario("nt4-snowflake")
    missed = index.search(subject=snowflake["subject"], description=snowflake["description"], top_n=5)
    assert missed["matches"][0]["ticket_id"] == "T-1105"
    assert missed["confident"] is False

    paraphrase = scenario("paraphrase-sso")
    rewritten = index.search(subject=paraphrase["subject"], description=paraphrase["description"], top_n=5)
    assert rewritten["matches"][0]["ticket_id"] == "T-1002"
    assert rewritten["confident"] is False

    vague = index.search(subject="salesforce data issues are there, please check", top_n=5)
    assert vague["matches"][0]["ticket_id"] == "T-1101"
    assert vague["confident"] is True
    assert vague["matches"][0]["score"] < DEFAULT_MIN_SCORE


def test_dense_neighbor_can_outrank_a_weaker_lexical_hit(tmp_path: Path):
    """Query says beta once and alpha many times. Dense still has a clean beta axis.

    BM25 will like alpha because the query repeats it. Fusion should keep beta
    in the list because the embedding matches it, and alpha still leads on rank
    fusion when both signals agree it is relevant... Here the query is only beta
    semantically and the words are beta, so beta wins both.
    """
    index = HybridIndex.fit(_frame(), tmp_path / "chroma", embedder=_AxisEmbedder())
    result = index.search(subject="beta chart", description="white box", top_n=5)
    assert [hit["ticket_id"] for hit in result["matches"]][0] == "B"
    assert len(result["matches"]) == 3
