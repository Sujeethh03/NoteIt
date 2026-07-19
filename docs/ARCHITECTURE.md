# ARCHITECTURE.md

## Service split (keep the existing app stable)

```
┌────────────────────┐        ┌───────────────────────┐
│  Existing Notes    │  HTTP  │   ai-service (new)    │
│  App (unchanged    │◄──────►│   FastAPI + LangGraph │
│  CRUD + auth + UI) │        │                       │
└─────────┬──────────┘        └───────┬───────────────┘
          │                           │
          │                           ├──► ChromaDB (vectors)
          │                           ├──► BM25 index (in-mem / Redis)
          │                           ├──► Postgres (metadata, links, action items)
          │                           └──► Langfuse (traces, cost, evals)
          │
          ▼
     Primary DB
     (notes source of truth)
```

The existing app is the source of truth for note content and user identity. `ai-service` maintains derived state: embeddings, BM25 index, extracted metadata, related-note links. If `ai-service` dies, notes still save.

## Write path (ingest)

```
User saves a note
     │
     ▼
Existing notes API  ── persists to primary DB
     │
     ▼
POST /ingest  →  ai-service
     │
     ▼
LangGraph ingestion:
  classify  →  extract  →  link  →  index
     │           │          │        │
     │           │          │        └─► ChromaDB upsert + BM25 update
     │           │          └─► related_to links → Postgres
     │           └─► entities, action_items → Postgres
     └─► note_type → Postgres
```

Errors at any node push the note_id + failed_node to a retry queue. Success is idempotent — re-running ingest on the same note_id updates in place.

## Read path (search / chat / related)

```
Query
     │
     ▼
┌────────────────────┐     ┌──────────────────────┐
│ BM25   top-50      │     │ Dense  top-50        │
│ (rank_bm25)        │     │ (bge-small)          │
└─────────┬──────────┘     └──────────┬───────────┘
          │                           │
          └────────► RRF fusion ◄─────┘
                         │
                    top-20 candidates
                         │
                         ▼
                Cross-encoder rerank
                 (bge-reranker-base)
                         │
                    top-k (default 5)
                         │
        ┌────────────────┼─────────────────┐
        ▼                ▼                 ▼
    /search       /chat (LLM +      /related
    (return       citations,        (drop current
     notes)       confidence gate)  note, return)
```

## LangGraph state

```python
from typing import Literal, TypedDict
from pydantic import BaseModel

class Entity(BaseModel):
    kind: Literal["person", "org", "date", "location", "project"]
    text: str
    normalized: str | None = None

class ActionItem(BaseModel):
    text: str
    owner: str | None = None
    due: str | None = None

class Chunk(BaseModel):
    text: str
    order: int
    embedding: list[float] | None = None

class NodeError(BaseModel):
    node: str
    message: str

class NoteState(TypedDict):
    note_id: str
    user_id: str
    raw_content: str
    note_type: Literal["meeting", "idea", "todo", "journal", "reference"] | None
    entities: list[Entity]
    action_items: list[ActionItem]
    related_note_ids: list[str]
    chunks: list[Chunk]
    errors: list[NodeError]
```

## Retrieval config (single source of truth)

`ai-service/config/retrieval.yaml`:

```yaml
retrieval:
  bm25_top_n: 50
  dense_top_n: 50
  rrf_k: 60
  rerank_top_n: 20
  final_top_k: 5
  rerank_score_threshold: 0.35  # below this, chat responds "insufficient context"

embeddings:
  model: BAAI/bge-small-en-v1.5
  batch_size: 32
  normalize: true

reranker:
  model: BAAI/bge-reranker-base
  batch_size: 16

chunking:
  target_tokens: 300
  overlap_tokens: 40
  strategy: sentence-aware  # not naive char split
```

Any change to a retrieval knob = one config edit + one eval run. No code changes.

## Directory layout (suggested)

```
ai-service/
  app/
    api/            # FastAPI routers
    ingest/         # LangGraph pipeline + nodes
    retrieval/      # BM25, dense, RRF, reranker
    features/       # chat, related, digest, writing assist
    obs/            # Langfuse wiring
    config/         # retrieval.yaml, settings
    models/         # pydantic schemas
  eval/
    data/           # notes.jsonl, qrels.jsonl
    configs/        # bm25_only.yaml, hybrid_rerank.yaml, ...
    results/        # history.jsonl + reports
    run.py
  tests/
  docker-compose.yml
  Dockerfile
  pyproject.toml
```

## API surface (v1)

| Method | Path | Purpose |
|---|---|---|
| POST | `/ingest` | Existing app calls this on note save. Fire-and-forget. |
| POST | `/search` | Hybrid retrieval + rerank. Returns ranked note_ids + snippets. |
| POST | `/chat` | RAG chat with citations + confidence gate. |
| GET | `/notes/{id}/related` | Related notes for the sidebar. |
| POST | `/assist/writing` | Debounced retrieval for the writing assistant. |
| GET | `/digest/weekly?user_id=...` | Latest weekly digest. |
| POST | `/qa/structured` | Structured queries (todos, "last time I talked to X"). |
| GET | `/healthz` | Health check. |

All responses include a `trace_id` that maps to Langfuse.
