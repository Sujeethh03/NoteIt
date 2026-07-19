from __future__ import annotations

import pytest

from app.retrieval.chunking import chunk_text, estimate_tokens, split_sentences


def test_splits_on_sentence_boundaries() -> None:
    sentences = split_sentences("First one. Second one! Third one?")

    assert sentences == ["First one.", "Second one!", "Third one?"]


def test_paragraph_breaks_are_boundaries() -> None:
    assert len(split_sentences("Para one.\n\nPara two.")) == 2


def test_blank_input_yields_nothing() -> None:
    assert split_sentences("") == []
    assert split_sentences("   \n\n  ") == []
    assert chunk_text("", "n1", "u1") == []


def test_short_note_stays_one_chunk() -> None:
    chunks = chunk_text("A short note. Two sentences.", "n1", "u1", target_tokens=300)

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "n1::0"
    assert chunks[0].order == 0


def test_long_note_splits_into_ordered_chunks() -> None:
    text = " ".join(f"This is sentence number {i} in a fairly long note." for i in range(80))

    chunks = chunk_text(text, "n1", "u1", target_tokens=60, overlap_tokens=10)

    assert len(chunks) > 1
    assert [c.order for c in chunks] == list(range(len(chunks)))
    assert [c.chunk_id for c in chunks] == [f"n1::{i}" for i in range(len(chunks))]


def test_chunks_carry_note_and_user_identity() -> None:
    """user_id on the chunk is what scopes retrieval per user. If this is
    wrong, one user's notes surface in another's search."""
    chunks = chunk_text("Some content here. More content.", "note-42", "user-7")

    assert all(c.note_id == "note-42" for c in chunks)
    assert all(c.user_id == "user-7" for c in chunks)


def test_consecutive_chunks_overlap() -> None:
    text = " ".join(f"Sentence {i} carries some words along with it." for i in range(40))

    chunks = chunk_text(text, "n1", "u1", target_tokens=60, overlap_tokens=25)

    first_words = set(chunks[0].text.split())
    second_words = set(chunks[1].text.split())
    assert first_words & second_words


def test_zero_overlap_produces_disjoint_chunks() -> None:
    text = " ".join(f"Alpha{i} bravo charlie delta echo foxtrot." for i in range(30))

    chunks = chunk_text(text, "n1", "u1", target_tokens=40, overlap_tokens=0)

    markers = [{w for w in c.text.split() if w.startswith("Alpha")} for c in chunks]
    for earlier, later in zip(markers, markers[1:], strict=False):
        assert not (earlier & later)


def test_oversized_sentence_is_not_split_mid_sentence() -> None:
    long_sentence = " ".join(["word"] * 500) + "."

    chunks = chunk_text(long_sentence, "n1", "u1", target_tokens=50, overlap_tokens=10)

    assert len(chunks) == 1
    assert estimate_tokens(chunks[0].text) > 50


def test_overlap_not_less_than_target_is_rejected() -> None:
    """Guards a real infinite loop: the window would never advance."""
    with pytest.raises(ValueError, match="would not advance"):
        chunk_text("Some text here.", "n1", "u1", target_tokens=50, overlap_tokens=50)


def test_invalid_target_tokens_rejected() -> None:
    with pytest.raises(ValueError, match="target_tokens must be positive"):
        chunk_text("Some text.", "n1", "u1", target_tokens=0)


def test_no_content_is_dropped_at_zero_overlap() -> None:
    text = " ".join(f"Unique{i} filler words to pad the sentence out." for i in range(25))

    chunks = chunk_text(text, "n1", "u1", target_tokens=40, overlap_tokens=0)

    recombined = " ".join(c.text for c in chunks)
    for i in range(25):
        assert f"Unique{i}" in recombined
