from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import RetrievalConfig


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("INTERNAL_TOKEN", "test-token")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test/test")

    from app.config import get_retrieval_config, get_settings

    get_settings.cache_clear()
    get_retrieval_config.cache_clear()

    from app.main import app

    with TestClient(app) as c:
        yield c


def test_healthz_reports_ready_after_startup(client: TestClient) -> None:
    res = client.get("/healthz")
    assert res.status_code == 200

    body = res.json()
    assert body["status"] == "ok"
    assert body["models_ready"] is True


def test_shipped_retrieval_config_parses() -> None:
    """The committed YAML must load -- a typo here breaks the deploy, not a query."""
    config = RetrievalConfig.from_yaml(Path(__file__).parent.parent / "config" / "retrieval.yaml")

    assert config.retrieval.final_top_k == 5
    assert config.retrieval.rerank_top_n >= config.retrieval.final_top_k
    assert config.embeddings.model == "BAAI/bge-small-en-v1.5"


def test_rerank_candidate_pool_exceeds_final_k() -> None:
    """Reranking fewer candidates than we return would make the reranker a no-op."""
    config = RetrievalConfig()

    assert config.retrieval.bm25_top_n >= config.retrieval.rerank_top_n
    assert config.retrieval.dense_top_n >= config.retrieval.rerank_top_n
    assert 0.0 < config.retrieval.rerank_score_threshold < 1.0
