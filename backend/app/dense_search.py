"""Dense retrieval with sentence-transformers, stored in Chroma.

Chroma is the Python package, not a separate server. PersistentClient writes
an on-disk index. Embeddings are computed here and passed in, so the
collection does not download its own model.

The indexed text matches BM25: subject once, description, tags. Resolution
notes are not embedded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from .retrieval import ticket_document
from .spell import SpellCorrector

COLLECTION = "tickets"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Off-the-shelf MiniLM. Loaded once. Not fine-tuned."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=float)
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=float)


@dataclass
class DenseIndex:
    frame: pd.DataFrame
    collection: Any
    embedder: Embedder
    spell: SpellCorrector
    path: Path

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        path: Path,
        *,
        embedder: Embedder | None = None,
        spell: SpellCorrector | None = None,
    ) -> "DenseIndex":
        import chromadb

        frame = frame.reset_index(drop=True)
        path.mkdir(parents=True, exist_ok=True)
        documents = [ticket_document(row) for _, row in frame.iterrows()]
        if spell is None:
            spell = SpellCorrector.fit(documents)
        corrected = [spell.correct(text) if text else " " for text in documents]
        encoder = embedder if embedder is not None else SentenceTransformerEmbedder()
        vectors = encoder.encode(corrected) if corrected else np.zeros((0, 0), dtype=float)

        client = chromadb.PersistentClient(path=str(path))
        _replace_collection(client)
        collection = _create_collection(client)
        if len(frame):
            collection.upsert(
                ids=[str(ticket_id) for ticket_id in frame["ticket_id"].tolist()],
                documents=corrected,
                embeddings=_rows(vectors),
                metadatas=[
                    {
                        "ticket_id": str(row["ticket_id"]),
                        "category": str(row["category"]),
                        "status": str(row["status"] or ""),
                    }
                    for _, row in frame.iterrows()
                ],
            )
        return cls(frame, collection, encoder, spell, path)

    def query(
        self,
        text: str,
        *,
        limit: int,
    ) -> list[tuple[str, float]]:
        """Return (ticket_id, cosine) pairs, best first. Cosine is about -1 to 1."""
        if not text or self.frame.empty or limit <= 0:
            return []
        count = int(self.collection.count())
        if count <= 0:
            return []
        # Caller passes already spell-corrected text. Correcting again can
        # rewrite a history word that the first pass just produced.
        vector = self.embedder.encode([text])
        if vector.size == 0:
            return []
        found = self.collection.query(
            query_embeddings=_rows(vector),
            n_results=min(limit, count),
            include=["distances"],
        )
        ids = (found.get("ids") or [[]])[0]
        distances = (found.get("distances") or [[]])[0]
        pairs: list[tuple[str, float]] = []
        for ticket_id, distance in zip(ids, distances):
            pairs.append((str(ticket_id), _cosine_from_distance(float(distance))))
        pairs.sort(key=lambda item: item[1], reverse=True)
        return pairs


def _replace_collection(client: Any) -> None:
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        return


def _create_collection(client: Any) -> Any:
    try:
        return client.get_or_create_collection(name=COLLECTION, metadata={"hnsw:space": "cosine"})
    except Exception:
        return client.get_or_create_collection(
            name=COLLECTION,
            configuration={"hnsw": {"space": "cosine"}},
        )


def _rows(vectors: np.ndarray) -> list[list[float]]:
    array = np.asarray(vectors, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    return array.tolist()


def _cosine_from_distance(distance: float) -> float:
    """Chroma's cosine space reports 1 - cosine_similarity."""
    similarity = 1.0 - distance
    if -1.0 <= similarity <= 1.0:
        return similarity
    return 1.0 - (distance / 2.0)
