"""Configuration: environment secrets and the retrieval knobs.

Two distinct sources, deliberately kept apart:
  - Settings  -> environment / secrets. Differs per deployment.
  - RetrievalConfig -> retrieval.yaml. Versioned in git, changed by eval runs.

Retrieval knobs live in exactly one file. If you find yourself adding a top_n
or a threshold to Settings, it belongs in the YAML instead.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-provided config. Missing required values fail at import."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Shared secret with the Next.js app. See INTEGRATION.md "Auth between services".
    internal_token: str

    database_url: str

    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # Used by the ingestion nodes and chat answering only.
    # Embeddings and reranking run locally and do not touch this.
    openai_api_key: str | None = None

    retrieval_config_path: Path = Path("config/retrieval.yaml")

    log_level: str = "INFO"


class RetrievalKnobs(BaseModel):
    bm25_top_n: int = 50
    dense_top_n: int = 50
    rrf_k: int = 60
    rerank_top_n: int = 20
    final_top_k: int = 5
    # Applied to the sigmoid of the reranker logit, not the raw score.
    # Calibrate against the negative-query slice of the eval set; do not guess.
    rerank_score_threshold: float = 0.35


class EmbeddingsConfig(BaseModel):
    model: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 32
    normalize: bool = True


class RerankerConfig(BaseModel):
    model: str = "BAAI/bge-reranker-base"
    batch_size: int = 16


class ChunkingConfig(BaseModel):
    target_tokens: int = 300
    overlap_tokens: int = 40
    strategy: str = "sentence-aware"


class LLMConfig(BaseModel):
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_retries: int = 3
    timeout_s: int = 30


class RetrievalConfig(BaseModel):
    retrieval: RetrievalKnobs = Field(default_factory=RetrievalKnobs)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> RetrievalConfig:
        with path.open() as f:
            raw = yaml.safe_load(f) or {}
        return cls.model_validate(raw)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]


@lru_cache
def get_retrieval_config() -> RetrievalConfig:
    return RetrievalConfig.from_yaml(get_settings().retrieval_config_path)
