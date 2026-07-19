"""BM25 keyword index.

Catches what dense retrieval misses: proper nouns, rare terms, exact phrases,
identifiers. "AWS cost review Q2" should hit the note containing those literal
tokens even if no embedding places it nearby.

One index per user. rank_bm25 has no filter support, so the alternative is a
single index plus post-hoc filtering -- but then top_n candidates might all
belong to other users and the caller silently gets fewer (or zero) results.
Per-user indexes make cross-user leakage structurally impossible, which is
worth more than the memory overhead at this corpus size. Revisit if the user
count grows into the thousands.

The index is in-memory and rebuilt on cold start. At a few hundred notes that
is well under a second, so it is not worth persisting yet.
"""

from __future__ import annotations

import re
from collections import defaultdict

from rank_bm25 import BM25Okapi

from app.models.retrieval import Chunk, ScoredChunk

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens.

    No stemming or stopword removal: BM25's IDF term already discounts common
    words, and stemming would blunt the exact-match behaviour that is the whole
    reason this retriever exists alongside the dense one.
    """
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self) -> None:
        self._chunks: dict[str, list[Chunk]] = defaultdict(list)
        self._indexes: dict[str, BM25Okapi] = {}
        self._token_sets: dict[str, list[set[str]]] = {}
        self._dirty: set[str] = set()

    def add(self, chunks: list[Chunk]) -> None:
        """Stage chunks. The index rebuilds lazily on the next search."""
        for chunk in chunks:
            self._chunks[chunk.user_id].append(chunk)
            self._dirty.add(chunk.user_id)

    def remove_note(self, user_id: str, note_id: str) -> None:
        """Drop every chunk of a note. Needed for re-ingest to be idempotent --
        without this, editing a note leaves its old chunks in the index."""
        existing = self._chunks.get(user_id)
        if not existing:
            return

        kept = [c for c in existing if c.note_id != note_id]
        if len(kept) != len(existing):
            self._chunks[user_id] = kept
            self._dirty.add(user_id)

    def _rebuild(self, user_id: str) -> None:
        chunks = self._chunks.get(user_id, [])
        if chunks:
            tokenized = [tokenize(c.text) for c in chunks]
            self._indexes[user_id] = BM25Okapi(tokenized)
            self._token_sets[user_id] = [set(tokens) for tokens in tokenized]
        else:
            self._indexes.pop(user_id, None)
            self._token_sets.pop(user_id, None)
        self._dirty.discard(user_id)

    def search(self, user_id: str, query: str, top_n: int) -> list[ScoredChunk]:
        """Return the top_n chunks for this user, best-first."""
        if user_id in self._dirty:
            self._rebuild(user_id)

        index = self._indexes.get(user_id)
        chunks = self._chunks.get(user_id, [])
        if index is None or not chunks:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        scores = index.get_scores(tokens)
        token_sets = self._token_sets[user_id]
        query_terms = set(tokens)

        # Filter on term overlap, NOT on score > 0. On a small corpus BM25's IDF
        # is legitimately 0 for a term appearing in half the documents
        # (log((N-df+0.5)/(df+0.5)) == 0 at N=2, df=1), so a genuinely matching
        # document can score exactly 0. Filtering by score there would return
        # nothing and silently degrade hybrid retrieval to dense-only -- which
        # is precisely the demo case of a user with a handful of notes.
        candidates = [
            (chunk, float(score))
            for chunk, score, doc_terms in zip(chunks, scores, token_sets, strict=True)
            if query_terms & doc_terms
        ]

        candidates.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))

        return [ScoredChunk(chunk=chunk, score=score) for chunk, score in candidates[:top_n]]

    def chunk_count(self, user_id: str) -> int:
        return len(self._chunks.get(user_id, []))
