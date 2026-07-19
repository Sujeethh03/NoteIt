# PROGRESS.md

Living document. Update as work progresses.

**Legend:** `[ ]` todo · `[~]` in progress · `[x]` done · `[!]` blocked

---

## Phase 0 — Setup
- [x] Create `ai-service/` project (FastAPI, ruff, mypy strict, pytest, pyproject.toml)
- [x] `docker-compose.yml` for local Postgres (+ Chroma/Redis behind profiles, off by default)
- [x] `.env.example` with every env var referenced (fail fast on missing)
- [x] CI: lint + format + typecheck + tests on push (`.github/workflows/ai-service.yml`)
- [x] Basic FastAPI app with `/healthz` (gated on `models_ready`)
- [x] Retrieval config loader (`config/retrieval.yaml` → pydantic, validated at boot)
- [x] `Dockerfile` + `render.yaml` (model layer stubbed until Phase 1 adds fastembed)

Verified locally: `ruff check`, `ruff format --check`, `mypy app` (strict), `pytest` (3 passed),
service boots and `/healthz` returns 200.

## Phase 1 — Retrieval core (the portfolio star)
- [ ] Embedding wrapper (bge-small, batched, in-memory LRU cache)
- [ ] ChromaDB client + collection setup, `upsert` / `query` helpers
- [ ] BM25 index (rank_bm25) with disk persistence
- [x] RRF fusion function — pure, unit-tested (`app/retrieval/fusion.py`)
- [x] Sentence-aware chunking — pure, unit-tested (`app/retrieval/chunking.py`)
- [x] Boundary types: `Chunk`, `ScoredChunk`, `Hit`, `RetrievalResult`
- [x] Embedding wrapper (bge-small, int8 ONNX, batched, LRU query cache)
- [x] BM25 index (rank_bm25), per-user, rebuild-on-dirty
- [x] Vector store `Protocol` + `InMemoryVectorStore` (exact cosine)
- [x] Cross-encoder reranker wrapper (bge-reranker-base, sigmoid-bounded)
- [x] `retrieve(user_id, query, top_k) -> RetrievalResult` end-to-end
- [ ] Concrete production vector store (blocked on the open decision below)
- [ ] BM25 disk persistence (deferred: rebuild is <1s at this corpus size)
- [x] Retrieval config loader (YAML → pydantic settings) — done early in Phase 0
- [x] Unit tests: RRF fusion, chunking, config parsing (27 passing)

## Phase 2 — Ingestion pipeline
- [ ] LangGraph skeleton with typed `NoteState`
- [ ] Classifier node (LLM + structured output)
- [ ] Extractor node (entities, action items, decisions)
- [ ] Linker node (retrieval against existing notes, store top-k)
- [ ] Indexer node (chunk + embed + upsert to ChromaDB + update BM25)
- [ ] `POST /ingest` endpoint
- [ ] Retry queue for failed nodes (Redis list + worker)
- [ ] Idempotency: re-ingesting same note_id updates in place

## Phase 3 — Eval harness (do this BEFORE building features on top)
- [ ] Design query→relevant-notes labeling schema
- [ ] Curate 300–500 note dataset (`eval/data/notes.jsonl`)
- [ ] Build 100-query eval set with 5 categories (`eval/data/qrels.jsonl`) — see EVAL.md
- [ ] `eval/run.py` — recall@5, recall@10, MRR, p95 latency, $/1k queries, refusal accuracy
- [ ] Baseline: BM25 only
- [ ] Run: dense only
- [ ] Run: hybrid + RRF
- [ ] Run: hybrid + RRF + reranker
- [ ] Save ablation table to `eval/results/`
- [ ] Regression tracking: `eval/results/history.jsonl` appended per run

## Phase 4 — Observability
- [ ] Langfuse client wired into every LLM call
- [ ] Langfuse traces on every embedding call
- [ ] Whole retrieval pipeline emitted as one Langfuse trace (BM25 span, dense span, RRF span, rerank span)
- [ ] Cost + latency dashboard usable

## Phase 5 — Features on top
- [ ] `POST /search`
- [ ] `POST /chat` with confidence gating
- [ ] `GET /notes/{id}/related`
- [ ] Weekly digest job (clustering + summarization + open action items)
- [ ] `POST /assist/writing`
- [ ] `POST /qa/structured` (open todos, "last time I talked to X", etc.)

## Phase 6 — Integration with existing notes app
- [ ] Add save-hook (fire-and-forget POST /ingest) in existing app
- [ ] Backfill script for existing notes
- [ ] Wire frontend to `/search`
- [ ] Wire frontend to `/chat`
- [ ] Wire frontend to `/notes/{id}/related`
- [ ] Auth: shared-secret header v1

## Phase 7 — Deployment
See `DEPLOYMENT.md` for the full runbook.
- [ ] Decide vector store: Chroma + Render disk vs pgvector on Neon → log the decision
- [ ] Measure int8 ONNX vs fp32 recall@10 delta → log the decision (drives the Render plan)
- [ ] `ai-service/Dockerfile` (multi-stage, models baked in, `--workers 1`)
- [ ] `.dockerignore` (exclude `eval/data/`, `tests/`, `.venv/`)
- [ ] `ai-service/docker-compose.yml` for local dev
- [ ] `/healthz` returns 200 only after models are resident
- [ ] `ai-service/render.yaml` Blueprint, `autoDeploy: false`
- [ ] Render secrets set in dashboard (`sync: false` vars)
- [ ] Langfuse cloud project + keys wired
- [ ] Vercel env vars: `AI_SERVICE_URL`, `INTERNAL_TOKEN` (server-scope only)
- [ ] Next.js proxy route handlers (browser never calls `ai-service` directly)
- [ ] Save hook uses `waitUntil` from `@vercel/functions`
- [ ] Public demo URL
- [ ] Seed with sample notes so the demo works out-of-the-box for visitors

## Phase 8 — README + resume
- [ ] README leads with the eval ablation table
- [ ] Architecture diagram embedded in README
- [ ] Short demo video / GIF
- [ ] "Honest gaps / what I'd do next" section
- [ ] Add project bullet to resume with the actual recall@10 number

---

## Decisions log
Track any non-obvious decision here — model choice, threshold, config value. One line each.

- 2026-07-19 — Notes CRUD stays in Next.js; FastAPI owns the AI layer only. A CRUD port would put the whole app behind Render cold starts and move recall@10 by zero.
- 2026-07-19 — `uvicorn --workers 1`. Each worker loads its own models and its own in-memory BM25 index, which would diverge. Scale with Render instances.
- 2026-07-19 — `rerank_score_threshold` applies to `sigmoid(logit)`, not the raw reranker score; bge-reranker emits unbounded logits. Value 0.35 is a placeholder pending calibration on the negative-query slice.
- 2026-07-19 — `/healthz` gated on `models_ready` so Render doesn't route traffic to an instance that will OOM on first query.
- 2026-07-19 — LLM provider is OpenAI (`gpt-4o-mini`), model name in `retrieval.yaml`. Embeddings and reranking stay local: there is no OpenAI reranker endpoint, so ONNX Runtime is resident regardless, which makes local bge-small ~35MB marginal. Also keeps per-query network hops out of the p95 budget and keeps eval runs reproducible.
- 2026-07-19 — RRF ties break on `chunk_id`. Non-deterministic ordering would make eval runs irreproducible.
- 2026-07-19 — Chunk token counts are approximated (words × 1.3) rather than using the model tokenizer. The budget is a target, not enforced. Revisit if chunk boundaries show up as an eval failure.
- 2026-07-19 — BM25 candidates are filtered on query-term overlap, **not** on `score > 0`. On a small corpus BM25's IDF is legitimately 0 for a term in half the documents (`log((N-df+0.5)/(df+0.5)) == 0` at N=2, df=1), so a genuinely matching document scores 0. Score-filtering returned nothing and silently degraded hybrid retrieval to dense-only — exactly the demo-account case. Caught by unit tests, regression-locked.
- 2026-07-19 — One BM25 index per user rather than one global index with post-hoc filtering. Filtering after the fact means top_n candidates can all belong to other users, silently returning fewer results. Per-user indexes make cross-user leakage structurally impossible. Revisit above ~1k users.
- 2026-07-19 — Python floor raised 3.11 → 3.12. numpy's current stubs use `type` statements that older parsers reject under mypy strict.
- 2026-07-19 — Reranker failure falls back to RRF ordering rather than failing the request, logged at exception level. A silent degradation here would quietly tank the numbers the project is built on.

## Open decisions (blocking Phase 7)
- **Vector store**: Chroma + Render persistent disk vs pgvector on the existing Neon. Leaning pgvector — no disk, survives deploys, one less service. See `DEPLOYMENT.md`.
- **Model runtime**: int8 ONNX (~450MB, Render Starter) vs fp32 PyTorch (~2GB, Render Standard). Decide by measuring the recall@10 delta in Phase 3, not by assumption.

## Blockers
- **`rerank_score_threshold: 0.35` causes false refusals.** Measured on a 5-note smoke corpus: "cloud spending analysis" retrieves the right note at rank 1 but scores 0.014; "the pricing idea" ranks correctly at 0.307. Both fall under 0.35 and get refused despite correct top-1 retrieval — i.e. the gate would reject legitimate paraphrase and ambiguous queries, two of the five eval categories. Ranking is fine; the threshold is wrong. Do not ship the confidence gate until it is calibrated against the Phase 3 negative slice. Scores on a 5-note corpus are not representative — treat this as "the placeholder is disproven", not as the calibrated value.

## Measurements (2026-07-19, local, 5-note corpus)
Indicative only — real numbers come from the Phase 3 eval on the labelled corpus.
- End-to-end retrieve (BM25 + dense + RRF + rerank): **110–130ms** per query, against a 500ms p95 target.
- Warm model load: embedder 0.5s, reranker 1.6s (**~2.1s** total). First-ever load was 156s, nearly all weight download — this is the concrete argument for baking weights into the image rather than fetching at boot.
- Query embed 18ms cold, 0.003ms on an LRU cache hit.

## Working notes
- Do NOT jump ahead to Phase 5 features before Phase 3 eval is running. This is intentional.
- Each phase should end with a commit that leaves the repo in a runnable state.
- Keep the format when updating this file. Don't reorganize sections.
