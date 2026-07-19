from __future__ import annotations

from app.models.retrieval import Chunk
from app.retrieval.bm25 import BM25Index, tokenize


def chunk(chunk_id: str, text: str, user_id: str = "u1", note_id: str = "n1") -> Chunk:
    return Chunk(chunk_id=chunk_id, note_id=note_id, user_id=user_id, text=text, order=0)


def test_tokenize_lowercases_and_strips_punctuation() -> None:
    assert tokenize("AWS Cost-Review, Q2!") == ["aws", "cost", "review", "q2"]


def test_exact_term_match_ranks_first() -> None:
    index = BM25Index()
    index.add(
        [
            chunk("c1", "The quarterly AWS cost review for Q2", note_id="n1"),
            chunk("c2", "Notes about lunch and the weather", note_id="n2"),
        ]
    )

    results = index.search("u1", "AWS cost review Q2", top_n=5)

    assert results[0].chunk.chunk_id == "c1"


def test_users_cannot_see_each_others_chunks() -> None:
    """Cross-user leakage would be the worst possible bug here."""
    index = BM25Index()
    index.add([chunk("mine", "pricing strategy notes", user_id="u1")])
    index.add([chunk("theirs", "pricing strategy notes", user_id="u2")])

    results = index.search("u1", "pricing strategy", top_n=10)

    assert [r.chunk.chunk_id for r in results] == ["mine"]


def test_unknown_user_returns_empty() -> None:
    index = BM25Index()
    index.add([chunk("c1", "some content")])

    assert index.search("nobody", "content", top_n=5) == []


def test_documents_sharing_no_query_term_are_excluded() -> None:
    """Padding candidates with non-matches would let RRF reward them for
    merely being present."""
    index = BM25Index()
    index.add([chunk("c1", "alpha beta gamma"), chunk("c2", "completely unrelated")])

    results = index.search("u1", "alpha", top_n=10)

    assert [r.chunk.chunk_id for r in results] == ["c1"]


def test_matching_document_survives_zero_idf_on_a_small_corpus() -> None:
    """BM25 IDF is exactly 0 for a term in 1 of 2 documents, so the matching
    document scores 0. Filtering on score would drop it and leave hybrid
    retrieval running dense-only -- the exact demo-account scenario."""
    index = BM25Index()
    index.add(
        [
            chunk("c1", "the quarterly AWS cost review for Q2", note_id="n1"),
            chunk("c2", "notes about lunch and the weather", note_id="n2"),
        ]
    )

    results = index.search("u1", "AWS cost review Q2", top_n=5)

    assert [r.chunk.chunk_id for r in results] == ["c1"]
    assert results[0].score == 0.0  # documents the zero-IDF behaviour


def test_empty_query_returns_empty() -> None:
    index = BM25Index()
    index.add([chunk("c1", "some content here")])

    assert index.search("u1", "", top_n=5) == []
    assert index.search("u1", "!!!", top_n=5) == []


def test_top_n_limits_results() -> None:
    index = BM25Index()
    index.add([chunk(f"c{i}", "shared keyword here") for i in range(10)])

    assert len(index.search("u1", "shared keyword", top_n=3)) == 3


def test_remove_note_drops_its_chunks() -> None:
    index = BM25Index()
    index.add(
        [
            chunk("c1", "target content", note_id="n1"),
            chunk("c2", "target content", note_id="n2"),
        ]
    )

    index.remove_note("u1", "n1")
    results = index.search("u1", "target content", top_n=10)

    assert [r.chunk.chunk_id for r in results] == ["c2"]
    assert index.chunk_count("u1") == 1


def test_reindexing_a_note_does_not_leave_stale_chunks() -> None:
    """Re-ingest must be idempotent, otherwise editing a note leaves the old
    text searchable forever."""
    index = BM25Index()
    index.add([chunk("n1::0", "original wording", note_id="n1")])

    index.remove_note("u1", "n1")
    index.add([chunk("n1::0", "revised wording", note_id="n1")])

    assert index.search("u1", "original", top_n=5) == []
    assert len(index.search("u1", "revised", top_n=5)) == 1


def test_index_rebuilds_after_additions() -> None:
    index = BM25Index()
    index.add([chunk("c1", "first document")])
    assert len(index.search("u1", "first", top_n=5)) == 1

    index.add([chunk("c2", "second document")])
    assert len(index.search("u1", "second", top_n=5)) == 1
