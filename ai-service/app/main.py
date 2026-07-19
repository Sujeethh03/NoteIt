"""FastAPI entrypoint.

Phase 0: /healthz only. Retrieval, ingestion and feature endpoints land in
later phases -- see PROGRESS.md. Do not add feature routes here before the
Phase 3 eval harness exists.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from app.config import get_retrieval_config, get_settings

logger = logging.getLogger(__name__)

# Flipped once models are resident. Render's health check gates traffic on this:
# reporting healthy before the models load routes requests to an instance that
# will stall or OOM on the first query. See DEPLOYMENT.md.
_models_ready = False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _models_ready

    settings = get_settings()
    logging.basicConfig(level=settings.log_level)

    # Validate the retrieval config at boot rather than on first query --
    # a malformed YAML should fail the deploy, not a user's search.
    config = get_retrieval_config()
    logger.info(
        "retrieval config loaded: embed=%s rerank=%s top_k=%d",
        config.embeddings.model,
        config.reranker.model,
        config.retrieval.final_top_k,
    )

    # Phase 1: warm the embedding + reranker models here, then set the flag.
    # Until those exist there is nothing to load, so we are ready immediately.
    _models_ready = True

    yield

    _models_ready = False


app = FastAPI(
    title="NoteFlow AI",
    version="0.1.0",
    description="Hybrid retrieval + LangGraph ingestion for NoteFlow.",
    lifespan=lifespan,
)


class HealthResponse(BaseModel):
    status: Literal["ok", "loading"]
    version: str
    models_ready: bool


@app.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse:
    """Readiness probe. 200 only once the service can actually serve a query."""
    return HealthResponse(
        status="ok" if _models_ready else "loading",
        version=app.version,
        models_ready=_models_ready,
    )
