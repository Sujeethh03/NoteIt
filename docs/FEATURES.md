# FEATURES.md

Features are split into **Core** (the portfolio differentiator — what recruiters and interviewers will actually probe) and **On-top** (what makes the product feel useful in a demo).

---

## Core — the engine

### 1. Hybrid Retrieval + Reranking
The system everything else depends on. Combines three signals:

- **BM25** (via `rank_bm25`) — exact keyword matching. Catches proper nouns, rare terms, exact phrases.
- **Dense embeddings** (`bge-small-en-v1.5` via `sentence-transformers`) — semantic matching. Catches synonyms and paraphrases.
- **RRF (Reciprocal Rank Fusion)** — merges the two ranked lists into one, without needing to normalize scores.
- **Cross-encoder reranker** (`bge-reranker-base`) — re-scores the top ~20 candidates with a stronger model. Slow, so we only run it on a small candidate set.

**Why it matters:** This is the hard, measurable engineering problem in every production RAG system. Real recall@10 and MRR numbers here are the interview-defensible artifact.

### 2. LangGraph Ingestion Pipeline
Every saved note runs through a typed multi-node graph:

1. **Classifier** — meeting / idea / todo / journal / reference.
2. **Extractor** — entities (people, orgs, dates), action items, decisions.
3. **Linker** — semantic search against existing notes, store top-k `related_to` links.
4. **Indexer** — chunk, embed, upsert into ChromaDB + BM25 index.

State is a pydantic model. Node failures don't fail the whole ingest — they push to a retry queue.

**Why it matters:** Same LangGraph pattern as your PR Review Agent, so you can talk about "when I reach for LangGraph and why" as a consistent design instinct across projects.

---

## On-top — the "why it's useful" features

### 3. Ask Your Notes (RAG Chat)
"What did I decide about pricing last month?" → retrieval finds the top-k notes → LLM answers with inline citations linking back to source notes.

**Confidence gate:** if the top reranker score is below a threshold, respond *"I don't have enough context to answer that"* instead of hallucinating. This is a big trust win and easy to demo.

### 4. Related Notes Sidebar
When viewing any note, show 5 semantically-related past notes. Same retrieval engine, current note as the query. Precomputed during ingest (Linker node) and refreshable on demand.

### 5. Weekly Digest
A scheduled job clusters the past week's notes by topic (embeddings + HDBSCAN or k-means), summarizes each cluster, and surfaces still-open action items. Delivered as a new note or an email.

### 6. Smart Writing Assistant
As the user types a new note, debounced background retrieval surfaces relevant past notes ("You've written about this before"). Prevents redundancy and contradictions.

### 7. Structured Q&A
"When did I last talk to Ramesh?" "What are my open todos across all notes?"

These aren't pure RAG — they need the structured metadata extracted in the Ingestion pipeline (feature 2) plus a small SQL/filter layer. Hybrid of retrieval and structured query.

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language / Runtime | Python 3.11+ | Async, type hints, huge ML ecosystem |
| API | FastAPI | Async, auto OpenAPI, clean typing |
| Orchestration | LangGraph | Typed multi-node graph, easy to reason about |
| Vector store | ChromaDB | Simple, embeddable, familiar |
| BM25 | `rank_bm25` | Zero-dep, in-process, good enough |
| Embeddings | `BAAI/bge-small-en-v1.5` (via `sentence-transformers`) | Best quality-per-MB, runs on CPU |
| Reranker | `BAAI/bge-reranker-base` (cross-encoder) | Meaningful precision lift on top-20 |
| LLM | OpenAI `gpt-4o-mini` | Reliable structured output; cheap enough to keep a public demo alive. Model name lives in `retrieval.yaml`, not code |
| Structured extraction | LLM + JSON mode / function calling | Reliable schema conformance |
| Metadata store | Postgres (or SQLite for MVP) | Structured Q&A, action items, links |
| Cache / queue | Redis (optional for MVP) | Retry queue, BM25 index cache |
| Observability | Langfuse (cloud or self-hosted) | Traces, cost, latency, eval integration |
| Eval | Custom harness (+ optionally `ragas`) | Own the metrics, avoid framework lock-in |
| Model runtime | int8 ONNX via `fastembed` (not fp32 PyTorch) | ~450MB vs ~2GB resident; 2–4× faster on CPU. See `DEPLOYMENT.md` |
| Deployment (backend) | Render, Docker | Real public URL, Blueprint config in git |
| Deployment (frontend) | Vercel | Already deployed there; do not rewrite the UI |

---

## Explicit non-goals
- Multi-tenancy at scale. Single-user or small-team is fine for the demo.
- Real-time collaboration.
- Mobile-native app.
- Fine-tuning a custom LLM (deferred — see the earlier discussion; not worth the timeline hit for portfolio impact).
