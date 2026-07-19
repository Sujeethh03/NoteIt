"""Vector store interface and an in-memory implementation.

The concrete production backend (pgvector on the existing Neon instance, vs
Chroma on a Render disk) is still an open decision -- see docs/PROGRESS.md.
Everything downstream talks to the Protocol, so that decision does not reach
the retrieval orchestration.

InMemoryVectorStore is not a placeholder to be deleted. The Phase 3 eval
harness replays a few hundred notes across four ablation configs, and doing
that against a network-backed store would dominate the runtime for no benefit.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from app.models.retrieval import Chunk, ScoredChunk


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], embeddings: NDArray[np.float32]) -> None:
        """Insert or replace chunks. Must be idempotent on chunk_id so that
        re-ingesting an edited note updates in place."""
        ...

    def query(self, user_id: str, embedding: NDArray[np.float32], top_n: int) -> list[ScoredChunk]:
        """Nearest neighbours for one user, best-first."""
        ...

    def remove_note(self, user_id: str, note_id: str) -> None:
        """Drop every chunk belonging to a note."""
        ...


class InMemoryVectorStore:
    """Brute-force cosine similarity, scoped per user.

    Exact rather than approximate: at a few hundred notes an ANN index costs
    recall for a speedup that does not matter yet. This also gives the eval a
    ground-truth ceiling -- if recall is bad here, the problem is the embedding
    model or the chunking, not an index approximation.
    """

    def __init__(self) -> None:
        self._chunks: dict[str, dict[str, Chunk]] = {}
        self._vectors: dict[str, dict[str, NDArray[np.float32]]] = {}

    def upsert(self, chunks: list[Chunk], embeddings: NDArray[np.float32]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"chunk/embedding count mismatch: {len(chunks)} vs {len(embeddings)}")

        for chunk, vector in zip(chunks, embeddings, strict=True):
            self._chunks.setdefault(chunk.user_id, {})[chunk.chunk_id] = chunk
            self._vectors.setdefault(chunk.user_id, {})[chunk.chunk_id] = vector

    def remove_note(self, user_id: str, note_id: str) -> None:
        chunks = self._chunks.get(user_id)
        if not chunks:
            return

        doomed = [cid for cid, chunk in chunks.items() if chunk.note_id == note_id]
        for chunk_id in doomed:
            chunks.pop(chunk_id, None)
            self._vectors[user_id].pop(chunk_id, None)

    def query(self, user_id: str, embedding: NDArray[np.float32], top_n: int) -> list[ScoredChunk]:
        vectors = self._vectors.get(user_id)
        chunks = self._chunks.get(user_id)
        if not vectors or not chunks:
            return []

        chunk_ids = list(vectors.keys())
        matrix = np.stack([vectors[cid] for cid in chunk_ids])

        # Vectors are L2-normalised at embed time, so the dot product is cosine.
        scores = matrix @ embedding

        ranked = sorted(
            zip(chunk_ids, scores, strict=True),
            key=lambda pair: (-pair[1], pair[0]),
        )

        return [ScoredChunk(chunk=chunks[cid], score=float(score)) for cid, score in ranked[:top_n]]

    def chunk_count(self, user_id: str) -> int:
        return len(self._chunks.get(user_id, {}))
