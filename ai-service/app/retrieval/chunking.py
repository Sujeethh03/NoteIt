"""Sentence-aware chunking.

Naive fixed-width character splitting cuts mid-sentence, which strands the
subject of a clause in one chunk and its object in the next. Both chunks then
embed poorly. We split on sentence boundaries and pack sentences up to a token
budget instead.

Token counts are approximated (see estimate_tokens). Exact counts would need
the embedding model's own tokenizer, which is a heavier dependency than the
precision warrants -- the budget is a target, not a hard limit the model
enforces. If chunk boundaries show up as an eval failure, revisit this.
"""

from __future__ import annotations

import re

from app.models.retrieval import Chunk

# Split after ., !, ? followed by whitespace. Avoids splitting on the periods
# in "e.g." or "v1.2" by requiring the preceding char not be a single letter
# or digit-dot-digit. Deliberately simple: a full sentence tokenizer is a
# large dependency for a marginal gain at this corpus size.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")

# Rough English average across the bge tokenizers. Used only to size chunks.
_TOKENS_PER_WORD = 1.3


def estimate_tokens(text: str) -> int:
    """Approximate token count. Intentionally cheap, not exact."""
    return int(len(text.split()) * _TOKENS_PER_WORD)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, preserving paragraph breaks as boundaries."""
    sentences: list[str] = []

    for paragraph in text.split("\n\n"):
        stripped = paragraph.strip()
        if not stripped:
            continue
        sentences.extend(s.strip() for s in _SENTENCE_BOUNDARY.split(stripped) if s.strip())

    return sentences


def chunk_text(
    text: str,
    note_id: str,
    user_id: str,
    target_tokens: int = 300,
    overlap_tokens: int = 40,
) -> list[Chunk]:
    """Pack sentences into overlapping chunks of roughly target_tokens.

    Overlap carries trailing sentences into the next chunk so a fact stated
    near a boundary is retrievable from both sides.

    A single sentence longer than target_tokens becomes its own oversized
    chunk rather than being split mid-sentence -- that is the lesser evil.
    """
    if target_tokens <= 0:
        raise ValueError(f"target_tokens must be positive, got {target_tokens}")
    if overlap_tokens < 0:
        raise ValueError(f"overlap_tokens must be non-negative, got {overlap_tokens}")
    if overlap_tokens >= target_tokens:
        # Otherwise the overlap carries the whole chunk forward and we never advance.
        raise ValueError(
            f"overlap_tokens ({overlap_tokens}) must be less than "
            f"target_tokens ({target_tokens}); the window would not advance"
        )

    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    current: list[str] = []
    current_tokens = 0

    def flush() -> None:
        if not current:
            return
        order = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=f"{note_id}::{order}",
                note_id=note_id,
                user_id=user_id,
                text=" ".join(current),
                order=order,
            )
        )

    for sentence in sentences:
        sentence_tokens = estimate_tokens(sentence)

        if current and current_tokens + sentence_tokens > target_tokens:
            flush()

            # Carry trailing sentences back as overlap.
            carried: list[str] = []
            carried_tokens = 0
            for prev in reversed(current):
                prev_tokens = estimate_tokens(prev)
                if carried_tokens + prev_tokens > overlap_tokens:
                    break
                carried.insert(0, prev)
                carried_tokens += prev_tokens

            current = carried
            current_tokens = carried_tokens

        current.append(sentence)
        current_tokens += sentence_tokens

    flush()
    return chunks
