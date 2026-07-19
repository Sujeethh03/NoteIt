"""Cross-encoder reranking.

Bi-encoders (the dense retriever) embed query and document separately, so they
never see the pair together. A cross-encoder scores the concatenation, which
catches relationships the bi-encoder cannot -- at a cost high enough that it
only runs on the top ~20 candidates, never the full corpus.

This is the stage the ablation table exists to measure. There is no API
substitute worth using here: the whole point is owning the number.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

logger = logging.getLogger(__name__)


def sigmoid(x: float) -> float:
    """Map a raw cross-encoder logit to 0..1.

    bge-reranker emits unbounded logits, not probabilities. The confidence
    threshold in retrieval.yaml is expressed against this bounded value --
    comparing it to a raw logit would make the threshold meaningless.
    Written in the numerically stable form to avoid overflow on large |x|.
    """
    if x >= 0:
        return float(1.0 / (1.0 + np.exp(-x)))
    exp_x = np.exp(x)
    return float(exp_x / (1.0 + exp_x))


class Reranker:
    """Lazily-loaded cross-encoder. See Embedder for why loading is deferred."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size

        self._model: object | None = None
        self._lock = threading.Lock()

    def _ensure_model(self) -> object:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder

                    logger.info("loading reranker %s", self.model_name)
                    self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def warm(self) -> None:
        self._ensure_model()

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Score each document against the query. Returns bounded 0..1 scores,
        in the same order as the input documents."""
        if not documents:
            return []

        model = self._ensure_model()
        logits = model.rerank(query, documents, batch_size=self.batch_size)  # type: ignore[attr-defined]
        return [sigmoid(float(logit)) for logit in logits]
