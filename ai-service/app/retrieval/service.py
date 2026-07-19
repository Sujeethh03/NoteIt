"""End-to-end retrieval.

    BM25 top-50  ─┐
                  ├─► RRF ─► top-20 ─► cross-encoder ─► top-5
    dense top-50 ─┘

Each stage is timed separately so the p95 budget can be attributed rather than
guessed at, and so the spans map onto Langfuse when Phase 4 wires it up.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from app.config import RetrievalConfig
from app.models.retrieval import Chunk, Hit, RetrievalDebug, RetrievalResult
from app.retrieval.bm25 import BM25Index
from app.retrieval.chunking import chunk_text
from app.retrieval.embeddings import Embedder
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker
from app.retrieval.store import VectorStore

logger = logging.getLogger(__name__)


def _one_hit_per_note(hits: list[Hit]) -> list[Hit]:
    """Keep only the best-ranked chunk from each note.

    A long note can otherwise fill every slot in the top-k with near-identical
    chunks, starving the result set of other notes. Callers here return notes,
    not passages, so one chunk per note is what they want.
    """
    seen: set[str] = set()
    kept: list[Hit] = []

    for hit in hits:
        if hit.note_id not in seen:
            seen.add(hit.note_id)
            kept.append(hit)

    return kept


@dataclass
class _Timer:
    """Wall-clock milliseconds for one stage."""

    start: float

    @classmethod
    def begin(cls) -> _Timer:
        return cls(start=time.perf_counter())

    def ms(self) -> float:
        return (time.perf_counter() - self.start) * 1000.0


class RetrievalService:
    def __init__(
        self,
        config: RetrievalConfig,
        embedder: Embedder,
        reranker: Reranker,
        store: VectorStore,
        bm25: BM25Index | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.reranker = reranker
        self.store = store
        self.bm25 = bm25 or BM25Index()

    def index_note(self, note_id: str, user_id: str, content: str) -> list[Chunk]:
        """Chunk, embed and index one note.

        Removes any existing chunks for the note first, so re-ingesting an
        edited note updates in place instead of leaving stale chunks behind.
        """
        self.bm25.remove_note(user_id, note_id)
        self.store.remove_note(user_id, note_id)

        chunks = chunk_text(
            content,
            note_id=note_id,
            user_id=user_id,
            target_tokens=self.config.chunking.target_tokens,
            overlap_tokens=self.config.chunking.overlap_tokens,
        )
        if not chunks:
            return []

        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.store.upsert(chunks, embeddings)
        self.bm25.add(chunks)

        return chunks

    def retrieve(
        self,
        user_id: str,
        query: str,
        top_k: int | None = None,
        use_reranker: bool = True,
    ) -> RetrievalResult:
        """Hybrid retrieval.

        use_reranker=False is what the eval harness drives for the
        no-reranker rows of the ablation table.
        """
        knobs = self.config.retrieval
        top_k = top_k or knobs.final_top_k
        debug = RetrievalDebug()
        total = _Timer.begin()

        bm25_timer = _Timer.begin()
        bm25_results = self.bm25.search(user_id, query, knobs.bm25_top_n)
        debug.bm25_ms = bm25_timer.ms()
        debug.bm25_count = len(bm25_results)

        dense_timer = _Timer.begin()
        query_vector = self.embedder.embed_query(query)
        dense_results = self.store.query(user_id, query_vector, knobs.dense_top_n)
        debug.dense_ms = dense_timer.ms()
        debug.dense_count = len(dense_results)

        fused = reciprocal_rank_fusion(
            {"bm25": bm25_results, "dense": dense_results},
            k=knobs.rrf_k,
            top_n=knobs.rerank_top_n,
        )
        debug.fused_count = len(fused)

        if not fused:
            debug.total_ms = total.ms()
            # No candidates at all is a refusal, not a confident empty answer.
            return RetrievalResult(hits=[], debug=debug, below_confidence_threshold=True)

        if use_reranker:
            hits, below_threshold = self._rerank(query, fused, debug)
        else:
            hits = [
                Hit(
                    note_id=chunk.note_id,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=score,
                    sources=sources,
                )
                for chunk, score, sources in fused
            ]
            # Without the reranker there is no calibrated score to threshold on.
            # Refusal accuracy is expected to be poor in this ablation row --
            # that is precisely the delta the eval is measuring.
            below_threshold = False

        final = _one_hit_per_note(hits)[:top_k]

        debug.total_ms = total.ms()

        return RetrievalResult(
            hits=final,
            debug=debug,
            below_confidence_threshold=below_threshold,
        )

    def _rerank(
        self,
        query: str,
        fused: list[tuple[Chunk, float, list[str]]],
        debug: RetrievalDebug,
    ) -> tuple[list[Hit], bool]:
        rerank_timer = _Timer.begin()

        try:
            scores = self.reranker.score(query, [chunk.text for chunk, _, _ in fused])
        except Exception:
            # Falling back to RRF order is better than failing the request.
            # Logged loudly because a silent degradation would quietly tank
            # the numbers the whole project is built on.
            logger.exception("reranker failed; falling back to RRF ordering")
            debug.rerank_ms = rerank_timer.ms()
            return (
                [
                    Hit(
                        note_id=chunk.note_id,
                        chunk_id=chunk.chunk_id,
                        text=chunk.text,
                        score=score,
                        sources=sources,
                    )
                    for chunk, score, sources in fused
                ],
                False,
            )

        debug.rerank_ms = rerank_timer.ms()
        debug.reranked_count = len(scores)

        reranked = sorted(
            (
                Hit(
                    note_id=chunk.note_id,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=fused_score,
                    rerank_score=rerank_score,
                    sources=sources,
                )
                for (chunk, fused_score, sources), rerank_score in zip(fused, scores, strict=True)
            ),
            key=lambda hit: (-(hit.rerank_score or 0.0), hit.chunk_id),
        )

        top_score = reranked[0].rerank_score or 0.0
        below = top_score < self.config.retrieval.rerank_score_threshold

        return reranked, below
