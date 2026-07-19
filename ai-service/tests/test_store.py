from __future__ import annotations

import numpy as np
import pytest

from app.models.retrieval import Chunk
from app.retrieval.store import InMemoryVectorStore


def chunk(chunk_id: str, user_id: str = "u1", note_id: str = "n1") -> Chunk:
    return Chunk(
        chunk_id=chunk_id, note_id=note_id, user_id=user_id, text=f"text {chunk_id}", order=0
    )


def unit(*values: float) -> np.ndarray:
    v = np.array(values, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_nearest_neighbour_ranks_first() -> None:
    store = InMemoryVectorStore()
    store.upsert(
        [chunk("close"), chunk("far")],
        np.stack([unit(1.0, 0.0), unit(0.0, 1.0)]),
    )

    results = store.query("u1", unit(0.95, 0.05), top_n=2)

    assert results[0].chunk.chunk_id == "close"


def test_users_are_isolated() -> None:
    store = InMemoryVectorStore()
    store.upsert([chunk("mine", user_id="u1")], np.stack([unit(1.0, 0.0)]))
    store.upsert([chunk("theirs", user_id="u2")], np.stack([unit(1.0, 0.0)]))

    results = store.query("u1", unit(1.0, 0.0), top_n=10)

    assert [r.chunk.chunk_id for r in results] == ["mine"]


def test_unknown_user_returns_empty() -> None:
    store = InMemoryVectorStore()
    store.upsert([chunk("c1")], np.stack([unit(1.0, 0.0)]))

    assert store.query("nobody", unit(1.0, 0.0), top_n=5) == []


def test_upsert_is_idempotent_on_chunk_id() -> None:
    """Re-ingesting an edited note must update in place, not duplicate."""
    store = InMemoryVectorStore()
    store.upsert([chunk("c1")], np.stack([unit(1.0, 0.0)]))
    store.upsert([chunk("c1")], np.stack([unit(0.0, 1.0)]))

    assert store.chunk_count("u1") == 1


def test_remove_note_drops_all_its_chunks() -> None:
    store = InMemoryVectorStore()
    store.upsert(
        [chunk("a", note_id="n1"), chunk("b", note_id="n1"), chunk("c", note_id="n2")],
        np.stack([unit(1.0, 0.0), unit(0.9, 0.1), unit(0.0, 1.0)]),
    )

    store.remove_note("u1", "n1")

    assert store.chunk_count("u1") == 1
    assert [r.chunk.chunk_id for r in store.query("u1", unit(1.0, 0.0), top_n=10)] == ["c"]


def test_mismatched_lengths_are_rejected() -> None:
    store = InMemoryVectorStore()

    with pytest.raises(ValueError, match="count mismatch"):
        store.upsert([chunk("a"), chunk("b")], np.stack([unit(1.0, 0.0)]))


def test_top_n_limits_results() -> None:
    store = InMemoryVectorStore()
    chunks = [chunk(f"c{i}") for i in range(10)]
    store.upsert(chunks, np.stack([unit(1.0, i * 0.1) for i in range(10)]))

    assert len(store.query("u1", unit(1.0, 0.0), top_n=3)) == 3
