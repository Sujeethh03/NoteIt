"""Orchestration tests.

Uses a deterministic stub embedder rather than the real model: these assert
wiring (user scoping, fallback behaviour, threshold handling, dedup), not
embedding quality. Embedding quality is what the Phase 3 eval measures, and
it needs a labelled corpus, not unit tests.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from app.config import RetrievalConfig
from app.retrieval.service import RetrievalService
from app.retrieval.store import InMemoryVectorStore


class StubEmbedder:
    """Hash-based pseudo-embeddings: deterministic, no model download.

    Identical text embeds identically, so exact-duplicate retrieval works;
    unrelated text lands elsewhere. That is enough to exercise the pipeline.
    """

    dim = 16

    def __init__(self) -> None:
        self.query_calls = 0

    def _vector(self, text: str) -> NDArray[np.float32]:
        rng = np.random.default_rng(abs(hash(text.lower())) % (2**32))
        v = rng.standard_normal(self.dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> NDArray[np.float32]:
        self.query_calls += 1
        return self._vector(text)


class StubReranker:
    """Scores by keyword overlap. Monotonic and predictable."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def score(self, query: str, documents: list[str]) -> list[float]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("reranker exploded")

        terms = set(query.lower().split())
        scores = []
        for doc in documents:
            doc_terms = set(doc.lower().split())
            overlap = len(terms & doc_terms) / max(len(terms), 1)
            scores.append(min(overlap, 1.0))
        return scores


@pytest.fixture
def service() -> RetrievalService:
    return RetrievalService(
        config=RetrievalConfig(),
        embedder=StubEmbedder(),  # type: ignore[arg-type]
        reranker=StubReranker(),  # type: ignore[arg-type]
        store=InMemoryVectorStore(),
    )


def test_index_and_retrieve_round_trip(service: RetrievalService) -> None:
    service.index_note("n1", "u1", "The quarterly AWS cost review happened in Q2.")

    result = service.retrieve("u1", "AWS cost review")

    assert [h.note_id for h in result.hits] == ["n1"]


def test_empty_note_indexes_nothing(service: RetrievalService) -> None:
    assert service.index_note("n1", "u1", "   ") == []


def test_retrieval_is_scoped_to_the_user(service: RetrievalService) -> None:
    service.index_note("n1", "u1", "confidential pricing strategy for the client")
    service.index_note("n2", "u2", "confidential pricing strategy for the client")

    result = service.retrieve("u1", "confidential pricing strategy")

    assert {h.note_id for h in result.hits} == {"n1"}


def test_no_candidates_is_treated_as_a_refusal(service: RetrievalService) -> None:
    result = service.retrieve("u1", "anything at all")

    assert result.hits == []
    assert result.below_confidence_threshold is True


def test_low_reranker_score_trips_the_confidence_gate(service: RetrievalService) -> None:
    service.index_note("n1", "u1", "notes about gardening and tomatoes")

    result = service.retrieve("u1", "kubernetes ingress controller configuration")

    assert result.below_confidence_threshold is True


def test_strong_match_does_not_trip_the_gate(service: RetrievalService) -> None:
    service.index_note("n1", "u1", "kubernetes ingress controller configuration notes")

    result = service.retrieve("u1", "kubernetes ingress controller configuration")

    assert result.below_confidence_threshold is False


def test_reranker_failure_falls_back_to_rrf_order() -> None:
    service = RetrievalService(
        config=RetrievalConfig(),
        embedder=StubEmbedder(),  # type: ignore[arg-type]
        reranker=StubReranker(fail=True),  # type: ignore[arg-type]
        store=InMemoryVectorStore(),
    )
    service.index_note("n1", "u1", "the quarterly cost review")

    result = service.retrieve("u1", "quarterly cost review")

    assert len(result.hits) == 1
    assert result.hits[0].rerank_score is None


def test_reranker_can_be_disabled_for_ablation(service: RetrievalService) -> None:
    service.index_note("n1", "u1", "the quarterly cost review")

    result = service.retrieve("u1", "quarterly cost review", use_reranker=False)

    assert service.reranker.calls == 0  # type: ignore[attr-defined]
    assert all(h.rerank_score is None for h in result.hits)


def test_one_hit_per_note_even_when_a_note_has_many_chunks(
    service: RetrievalService,
) -> None:
    long_note = " ".join(f"Recurring pricing discussion point {i}." for i in range(60))
    service.index_note("n1", "u1", long_note)

    result = service.retrieve("u1", "recurring pricing discussion")

    assert len(result.hits) == len({h.note_id for h in result.hits})


def test_top_k_is_respected(service: RetrievalService) -> None:
    for i in range(10):
        service.index_note(f"n{i}", "u1", f"shared topic sentence number {i}.")

    result = service.retrieve("u1", "shared topic sentence", top_k=3)

    assert len(result.hits) <= 3


def test_reindexing_replaces_old_content(service: RetrievalService) -> None:
    """Editing a note must not leave the previous text retrievable.

    Asserted on returned text rather than on an empty result: dense retrieval
    returns nearest neighbours regardless of absolute similarity, so an
    irrelevant query still surfaces the surviving chunk. That is what the
    confidence gate is for, and it is covered separately.
    """
    service.index_note("n1", "u1", "the original text about penguins")
    service.index_note("n1", "u1", "the revised text about walruses")

    all_text = " ".join(h.text for h in service.retrieve("u1", "penguins").hits)

    assert "penguins" not in all_text
    assert "walruses" in all_text


def test_timings_are_recorded(service: RetrievalService) -> None:
    service.index_note("n1", "u1", "some indexed content here")

    debug = service.retrieve("u1", "indexed content").debug

    assert debug.total_ms > 0
    assert debug.bm25_ms >= 0
    assert debug.dense_ms >= 0


def test_hits_record_which_retriever_found_them(service: RetrievalService) -> None:
    service.index_note("n1", "u1", "distinctive keyword phrase here")

    result = service.retrieve("u1", "distinctive keyword phrase")

    assert "bm25" in result.hits[0].sources
