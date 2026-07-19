"""Dense embeddings via fastembed (int8 ONNX).

Model weights load lazily on first use so importing this module stays cheap --
tests and the eval harness can import without pulling ~35MB off disk.

In production the model is baked into the image and warmed during the FastAPI
lifespan handler, so the first user query never pays the load cost. See
docs/DEPLOYMENT.md.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class Embedder:
    """Batched embeddings with an LRU cache for repeated queries.

    The cache matters mostly for eval runs: 100 queries replayed across four
    ablation configs is 400 embed calls for 100 distinct strings. Document
    embeddings are not cached -- they are embedded once at ingest and stored.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        normalize: bool = True,
        cache_size: int = 512,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self.cache_size = cache_size

        self._model: object | None = None
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, NDArray[np.float32]] = OrderedDict()

    def _ensure_model(self) -> object:
        # Double-checked locking: uvicorn runs one worker but the threadpool can
        # still land two requests here concurrently on a cold instance, and
        # loading the model twice would double resident memory.
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    logger.info("loading embedding model %s", self.model_name)
                    self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def warm(self) -> None:
        """Force the model to load. Called during app startup."""
        self._ensure_model()

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        """Embed a batch. Returns shape (len(texts), dim)."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        model = self._ensure_model()
        vectors = np.array(
            list(model.embed(texts, batch_size=self.batch_size)),  # type: ignore[attr-defined]
            dtype=np.float32,
        )
        return self._maybe_normalize(vectors)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        """Embed a single query, with caching. Returns shape (dim,)."""
        cached = self._cache.get(text)
        if cached is not None:
            self._cache.move_to_end(text)
            return cached

        vector: NDArray[np.float32] = self.embed_documents([text])[0]

        self._cache[text] = vector
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

        return vector

    def _maybe_normalize(self, vectors: NDArray[np.float32]) -> NDArray[np.float32]:
        """L2-normalise so cosine similarity reduces to a dot product."""
        if not self.normalize:
            return vectors

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # Guard against a zero vector (empty or all-unknown-token input).
        norms = np.where(norms == 0, 1.0, norms)
        return (vectors / norms).astype(np.float32)
