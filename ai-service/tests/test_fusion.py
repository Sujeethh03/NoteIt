from __future__ import annotations

import pytest

from app.models.retrieval import Chunk, ScoredChunk
from app.retrieval.fusion import deduplicate_by_note, reciprocal_rank_fusion


def make(chunk_id: str, note_id: str = "n1", score: float = 1.0) -> ScoredChunk:
    return ScoredChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            note_id=note_id,
            user_id="u1",
            text=f"text for {chunk_id}",
            order=0,
        ),
        score=score,
    )


def test_single_list_preserves_input_order() -> None:
    results = [make("a"), make("b"), make("c")]

    fused = reciprocal_rank_fusion({"bm25": results}, k=60)

    assert [c.chunk_id for c, _, _ in fused] == ["a", "b", "c"]


def test_agreement_between_retrievers_beats_a_single_top_rank() -> None:
    """The whole point of fusion: two retrievers agreeing at rank 2 should
    outrank a document only one retriever liked at rank 1."""
    bm25 = [make("only_bm25"), make("both")]
    dense = [make("only_dense"), make("both")]

    fused = reciprocal_rank_fusion({"bm25": bm25, "dense": dense}, k=60)

    assert fused[0][0].chunk_id == "both"


def test_score_matches_the_rrf_formula() -> None:
    bm25 = [make("x")]
    dense = [make("y"), make("x")]

    fused = dict(
        (c.chunk_id, score)
        for c, score, _ in reciprocal_rank_fusion({"bm25": bm25, "dense": dense}, k=60)
    )

    # x: rank 1 in bm25, rank 2 in dense
    assert fused["x"] == pytest.approx(1 / 61 + 1 / 62)
    # y: rank 1 in dense only
    assert fused["y"] == pytest.approx(1 / 61)


def test_sources_record_every_contributing_retriever() -> None:
    fused = reciprocal_rank_fusion({"bm25": [make("x")], "dense": [make("x")]}, k=60)

    assert sorted(fused[0][2]) == ["bm25", "dense"]


def test_input_scores_are_ignored_only_rank_matters() -> None:
    """BM25 and cosine scores are not comparable, so RRF must not read them."""
    high = [make("a", score=999.0), make("b", score=0.001)]
    low = [make("a", score=0.001), make("b", score=0.0001)]

    assert reciprocal_rank_fusion({"r": high}) == reciprocal_rank_fusion({"r": low})


def test_ties_break_deterministically() -> None:
    """Irreproducible ordering would make eval runs irreproducible."""
    first = reciprocal_rank_fusion({"a": [make("z")], "b": [make("y")]}, k=60)
    second = reciprocal_rank_fusion({"b": [make("y")], "a": [make("z")]}, k=60)

    assert [c.chunk_id for c, _, _ in first] == [c.chunk_id for c, _, _ in second]


def test_top_n_truncates() -> None:
    results = [make(c) for c in "abcde"]

    assert len(reciprocal_rank_fusion({"bm25": results}, top_n=3)) == 3


def test_empty_input_returns_empty() -> None:
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"bm25": []}) == []


def test_smaller_k_sharpens_the_top_rank_advantage() -> None:
    lists = {"a": [make("top"), make("second")]}

    sharp = dict((c.chunk_id, s) for c, s, _ in reciprocal_rank_fusion(lists, k=1))
    flat = dict((c.chunk_id, s) for c, s, _ in reciprocal_rank_fusion(lists, k=1000))

    assert sharp["top"] / sharp["second"] > flat["top"] / flat["second"]


def test_non_positive_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="rrf_k must be positive"):
        reciprocal_rank_fusion({"a": [make("x")]}, k=0)


def test_deduplicate_keeps_highest_ranked_chunk_per_note() -> None:
    hits = [
        (make("n1_c0", note_id="n1").chunk, 0.9, ["bm25"]),
        (make("n1_c1", note_id="n1").chunk, 0.8, ["bm25"]),
        (make("n2_c0", note_id="n2").chunk, 0.7, ["dense"]),
    ]

    kept = deduplicate_by_note(hits, max_per_note=1)

    assert [c.chunk_id for c, _, _ in kept] == ["n1_c0", "n2_c0"]


def test_deduplicate_respects_max_per_note() -> None:
    hits = [(make(f"n1_c{i}", note_id="n1").chunk, 1.0, ["bm25"]) for i in range(5)]

    assert len(deduplicate_by_note(hits, max_per_note=2)) == 2
