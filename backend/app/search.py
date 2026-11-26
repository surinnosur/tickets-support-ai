"""Which rankers exist.

TF-IDF lives in tfidf_search.py. BM25 lives in bm25_search.py. Hybrid lives
in hybrid_search.py and reads the Chroma index built in dense_search.py.
Cross-encoder reranking lives in cross_encoder_search.py.
The language-model judge lives in llm_search.py and calls llm_client.py.
"""

from __future__ import annotations

from typing import Any

from .bm25_search import DEFAULT_MIN_SCORE as BM25_MIN_SCORE
from .bm25_search import Bm25Index
from .cross_encoder_search import DEFAULT_MIN_SCORE as CROSS_ENCODER_MIN_SCORE
from .llm_search import DEFAULT_MIN_SCORE as LLM_MIN_SCORE
from .hybrid_search import DEFAULT_MIN_SCORE as HYBRID_MIN_SCORE
from .hybrid_search import HybridIndex
from .tfidf_search import DEFAULT_MIN_SCORE as TFIDF_MIN_SCORE
from .tfidf_search import TfidfIndex

# Kept so existing callers that mean "the TF-IDF cut" do not have to change.
DEFAULT_MIN_SCORE = TFIDF_MIN_SCORE

APPROACHES: dict[str, dict[str, Any]] = {
    "tfidf": {
        "id": "tfidf",
        "label": "TF-IDF cosine",
        "implemented": True,
        "default_min_score": TFIDF_MIN_SCORE,
        "summary": (
            "Sparse bag-of-words. Spell-correct, then unigrams and bigrams, "
            "with the subject counted twice. Score is cosine similarity, "
            "about 0 to 1. The confidence cut is 0.28 on this seed and is "
            "not comparable to the BM25 cut."
        ),
    },
    "bm25": {
        "id": "bm25",
        "label": "BM25",
        "implemented": True,
        "default_min_score": BM25_MIN_SCORE,
        "summary": (
            "Separate sparse ranker (Okapi BM25, k1=1.5, b=0.75). Same "
            "cleaning and spell correction. Subject is indexed once, because "
            "BM25 already saturates repeats and penalizes long text. Scores "
            "are an unbounded sum. The confidence cut is its own number, "
            "not 0.28."
        ),
    },
    "hybrid": {
        "id": "hybrid",
        "label": "Hybrid sparse + dense",
        "implemented": True,
        "default_min_score": HYBRID_MIN_SCORE,
        "summary": (
            "BM25 fused with cosine from sentence-transformers "
            "(all-MiniLM-L6-v2), stored in a local Chroma directory. "
            "Order is reciprocal rank fusion. The score and the confidence "
            "cut are the embedding cosine, not the BM25 sum. Top 5 by default. "
            "The model is not fine-tuned."
        ),
    },
    "cross_encoder": {
        "id": "cross_encoder",
        "label": "Cross-encoder rerank",
        "implemented": True,
        "default_min_score": CROSS_ENCODER_MIN_SCORE,
        "summary": (
            "Union of the BM25 hits and the MiniLM hits, duplicates removed, "
            "then reranked by a cross-encoder (ms-marco MiniLM) instead of "
            "reciprocal rank fusion. The score is a sigmoid of that model's "
            "logit, about 0 to 1. The cut is 0.70 on this seed. Top 5. Below "
            "the cut the answer is insufficient data."
        ),
    },
    "llm": {
        "id": "llm",
        "label": "Resolution assistant",
        "implemented": True,
        "default_min_score": LLM_MIN_SCORE,
        "summary": (
            "Retrieves a short list, then asks a language model to rewrite "
            "the query and keep only the relevant tickets. The client is "
            "LangChain against LLM_COMPLETIONS_URL with LLM_SUBSCRIPTION_KEY. "
            "If that call cannot be made, the retrieved ranking is shown "
            "and labeled as a fallback."
        ),
    },
}


def unimplemented_result(approach: str, query_text: str) -> dict[str, Any]:
    meta = APPROACHES[approach]
    return {
        "approach": approach,
        "implemented": False,
        "message": meta["summary"],
        "query_text": query_text,
        "corrected_query": None,
        "spelling_edits": [],
        "min_score": None,
        "confident": False,
        "no_good_match": True,
        "matches": [],
    }
