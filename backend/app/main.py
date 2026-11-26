"""HTTP API for the ticket similarity assistant.

The React UI talks to this process. MySQL is started from Docker and holds
the cleaned tickets. TF-IDF and BM25 live in memory. Hybrid embeddings live
in a local Chroma directory and are rewritten whenever the table is reloaded.
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .cleaning import CleaningReport
from .config import settings
from .db import count_tickets, create_tables, load_frame, make_engine, reload_from_json, seed_if_empty, wait_until_ready
from .scenarios import SCENARIOS
from .bm25_search import Bm25Index
from .cross_encoder_search import CrossEncoderIndex
from .hybrid_search import HybridIndex
from .llm_client import build_language_model
from .llm_search import LlmIndex
from .search import APPROACHES, DEFAULT_MIN_SCORE
from .tfidf_search import TfidfIndex

logger = logging.getLogger("ticket_similarity")

ApproachId = Literal["tfidf", "bm25", "hybrid", "cross_encoder", "llm"]


class SearchRequest(BaseModel):
    subject: str = ""
    description: str = ""
    text: str = ""
    approach: ApproachId = "tfidf"
    top_n: int = Field(default=5, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=0.0)
    category: str | None = None
    resolved_only: bool = True


class AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.engine = None
        self.tfidf: TfidfIndex | None = None
        self.bm25: Bm25Index | None = None
        self.hybrid: HybridIndex | None = None
        self.cross_encoder: CrossEncoderIndex | None = None
        self.llm: LlmIndex | None = None
        self.report: CleaningReport | None = None
        self.ready = False
        self.error: str | None = None


state = AppState()


def _fit_from_database() -> None:
    frame = load_frame(state.engine)
    state.tfidf = TfidfIndex.fit(frame)
    state.bm25 = Bm25Index.fit(frame)
    state.hybrid = HybridIndex.fit(frame, settings.chroma_dir, bm25=state.bm25)
    state.cross_encoder = CrossEncoderIndex.fit(state.hybrid)
    state.llm = LlmIndex(state.cross_encoder, build_language_model())
    logger.info(
        "TF-IDF, BM25, hybrid, cross-encoder, and LLM judge fitted on %s tickets (chroma %s)",
        len(frame),
        settings.chroma_dir,
    )


def bootstrap() -> None:
    state.engine = make_engine()
    wait_until_ready(state.engine)
    create_tables(state.engine)
    report = seed_if_empty(state.engine)
    if report is not None:
        state.report = report
        for line in report.lines():
            logger.info("clean: %s", line)
    _fit_from_database()
    state.ready = True
    state.error = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    if os.getenv("SKIP_DB") == "1":
        logger.info("SKIP_DB=1, starting without MySQL")
        yield
        return
    try:
        bootstrap()
    except Exception as exc:
        state.error = str(exc)
        logger.exception("Startup failed")
    yield


app = FastAPI(title="Support Ticket Similarity", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    ticket_count = None
    if state.engine is not None and state.ready:
        try:
            ticket_count = count_tickets(state.engine)
        except Exception as exc:
            return {"status": "degraded", "error": str(exc), "tickets": None}
    return {
        "status": "ok" if state.ready else "starting",
        "ready": state.ready,
        "error": state.error,
        "tickets": ticket_count,
        "default_min_score": DEFAULT_MIN_SCORE,
    }


@app.get("/approaches")
def approaches() -> dict:
    return {"approaches": [APPROACHES["llm"]], "default": "llm"}


@app.get("/scenarios")
def scenarios() -> dict:
    return {"scenarios": SCENARIOS}


@app.get("/stats")
def stats() -> dict:
    if not state.ready or state.tfidf is None or state.bm25 is None:
        raise HTTPException(status_code=503, detail=state.error or "Index is not loaded")
    frame = state.tfidf.frame
    categories: dict[str, int] = {}
    if not frame.empty:
        categories = {str(key): int(value) for key, value in frame["category"].value_counts().items()}
    return {
        "tickets": int(len(frame)),
        "categories": categories,
        "vocabulary": int(len(state.tfidf.vectorizer.vocabulary_)) if not frame.empty else 0,
        "cleaning": state.report.as_dict() if state.report else None,
        "indexed_fields": ["subject (repeated)", "description", "tags"],
        "excluded_from_index": ["resolution_notes"],
        "default_min_score": DEFAULT_MIN_SCORE,
    }


@app.post("/search")
def search(body: SearchRequest) -> dict:
    if not state.ready or state.tfidf is None or state.bm25 is None:
        raise HTTPException(status_code=503, detail=state.error or "Index is not loaded. Is MySQL running?")
    if body.approach == "hybrid":
        if state.hybrid is None:
            raise HTTPException(status_code=503, detail=state.error or "Hybrid index is not loaded.")
        ranker = state.hybrid
    elif body.approach == "cross_encoder":
        if state.cross_encoder is None:
            raise HTTPException(status_code=503, detail=state.error or "Cross-encoder is not loaded.")
        ranker = state.cross_encoder
    elif body.approach == "llm":
        if state.llm is None:
            raise HTTPException(status_code=503, detail=state.error or "Language-model judge is not loaded.")
        ranker = state.llm
    elif body.approach == "bm25":
        ranker = state.bm25
    else:
        ranker = state.tfidf
    min_score = body.min_score
    if min_score is None:
        min_score = float(APPROACHES[body.approach]["default_min_score"])
    with state.lock:
        return ranker.search(
            subject=body.subject,
            description=body.description,
            text=body.text,
            top_n=body.top_n,
            min_score=min_score,
            category=body.category,
            resolved_only=body.resolved_only,
        )


@app.post("/reload")
def reload() -> dict:
    """Re-read the seed JSON, replace MySQL, and refit both rankers. Local demo only."""
    if state.engine is None:
        raise HTTPException(status_code=503, detail=state.error or "Database is not connected")
    with state.lock:
        report = reload_from_json(state.engine, settings)
        state.report = report
        _fit_from_database()
        state.ready = True
    return {"tickets": count_tickets(state.engine), "cleaning": report.as_dict()}
