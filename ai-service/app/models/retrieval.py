"""Boundary types for retrieval."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A slice of a note. The unit that gets embedded and indexed."""

    chunk_id: str
    note_id: str
    user_id: str
    text: str
    order: int


class ScoredChunk(BaseModel):
    """A chunk with a score from a single retriever.

    Scores are NOT comparable across retrievers: BM25 emits unbounded term
    scores, dense emits cosine similarity in [-1, 1]. That incomparability is
    the reason we fuse on rank (RRF) rather than normalising and adding.
    """

    chunk: Chunk
    score: float


class Hit(BaseModel):
    """A final retrieval result, after fusion and optional reranking."""

    note_id: str
    chunk_id: str
    text: str
    score: float
    # Set only when the reranker ran. sigmoid(logit), so bounded 0..1.
    rerank_score: float | None = None
    # Which retrievers surfaced this. Useful for eval error analysis --
    # "which category of query is BM25 carrying?" is answerable from this.
    sources: list[str] = Field(default_factory=list)


class RetrievalDebug(BaseModel):
    """Per-stage counts and timings. Mirrors the Langfuse span layout."""

    bm25_count: int = 0
    dense_count: int = 0
    fused_count: int = 0
    reranked_count: int = 0
    bm25_ms: float = 0.0
    dense_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


class RetrievalResult(BaseModel):
    hits: list[Hit]
    debug: RetrievalDebug = Field(default_factory=RetrievalDebug)
    # True when the top reranked score fell below the configured threshold.
    # /chat turns this into a refusal rather than a hallucinated answer.
    below_confidence_threshold: bool = False
