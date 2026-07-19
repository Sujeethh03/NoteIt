"""Reciprocal Rank Fusion.

Merges ranked lists from retrievers whose scores are not comparable. Each
list contributes 1/(k + rank) per document; contributions are summed.

The k constant (default 60, from Cormack et al. 2009) damps the influence of
top ranks. Small k makes rank-1 dominate; large k flattens everything toward
a plain vote count. 60 is the widely reproduced default and a reasonable
starting point, but it is a knob in retrieval.yaml -- sweep it against the
eval set rather than assuming.

Pure functions, no I/O. Everything here is unit-tested.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from app.models.retrieval import Chunk, ScoredChunk


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[ScoredChunk]],
    k: int = 60,
    top_n: int | None = None,
) -> list[tuple[Chunk, float, list[str]]]:
    """Fuse named ranked lists into one.

    Args:
        ranked_lists: retriever name -> results, ordered best-first. Each list
            is assumed already sorted; RRF reads position, not score.
        k: rank damping constant.
        top_n: truncate the fused output. None returns everything.

    Returns:
        (chunk, fused_score, contributing_retriever_names), best-first.
        Ties break by chunk_id so the ordering is deterministic -- non-determinism
        here would make eval runs irreproducible.
    """
    if k <= 0:
        raise ValueError(f"rrf_k must be positive, got {k}")

    scores: dict[str, float] = {}
    sources: dict[str, list[str]] = {}
    chunks: dict[str, Chunk] = {}

    for retriever_name, results in ranked_lists.items():
        for rank, scored in enumerate(results, start=1):
            chunk_id = scored.chunk.chunk_id

            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            chunks.setdefault(chunk_id, scored.chunk)
            sources.setdefault(chunk_id, []).append(retriever_name)

    fused = sorted(
        ((chunks[cid], score, sources[cid]) for cid, score in scores.items()),
        key=lambda item: (-item[1], item[0].chunk_id),
    )

    return fused[:top_n] if top_n is not None else fused


def deduplicate_by_note(
    hits: Sequence[tuple[Chunk, float, list[str]]],
    max_per_note: int = 1,
) -> list[tuple[Chunk, float, list[str]]]:
    """Collapse multiple chunks from the same note.

    A long note can occupy every slot in the top-k with near-identical chunks,
    which starves the result set of other notes. Callers that return notes
    (rather than passages) generally want max_per_note=1.

    Input order is preserved, so the highest-ranked chunk per note survives.
    """
    if max_per_note < 1:
        raise ValueError(f"max_per_note must be >= 1, got {max_per_note}")

    seen: dict[str, int] = {}
    kept: list[tuple[Chunk, float, list[str]]] = []

    for chunk, score, srcs in hits:
        count = seen.get(chunk.note_id, 0)
        if count < max_per_note:
            kept.append((chunk, score, srcs))
            seen[chunk.note_id] = count + 1

    return kept
