# INTEGRATION.md

How to add the AI layer to the existing notes app with **minimal changes** to the existing code.

## Assumptions
- The existing app has: user auth, CRUD for notes, a database.
- We keep the existing app as the source of truth. `ai-service` maintains derived state (embeddings, indexes, extracted metadata).
- The existing app calls `ai-service` over HTTP. `ai-service` never writes back to the primary notes DB directly.

## Step 1 — Save hook (existing app → ai-service)

On every note create/update, POST to the AI service. Do this **after** the DB commit succeeds. Do it **fire-and-forget** (async task / queue), so if the AI service is slow or down, the note still saves.

```
POST /ingest
{
  "note_id": "uuid",
  "user_id": "uuid",
  "content": "raw note text",
  "title": "optional",
  "updated_at": "2026-07-19T12:34:56Z"
}
```

If the AI service is down: the save-hook just logs and drops the call. The AI service exposes a reconcile endpoint (below) for catching up.

## Step 2 — Backfill existing notes

One-time script inside `ai-service`:

```bash
python -m app.scripts.backfill --user-id all --batch-size 50
```

Reads notes from the existing app's API (or a read replica), POSTs each to `/ingest`, sleeps briefly between batches to avoid embedding model saturation.

## Step 3 — Search endpoint

Replace or supplement the existing keyword search:

```
POST /search
{ "user_id": "uuid", "query": "pricing idea from client meeting", "top_k": 5 }

→ {
    "trace_id": "...",
    "results": [
      { "note_id": "...", "score": 0.87, "snippet": "...", "matched_terms": ["pricing", "subscription"] },
      ...
    ]
  }
```

Frontend can call `ai-service` directly (simpler) or the existing app can proxy (single origin, easier auth). Pick one and stick with it.

## Step 4 — Chat endpoint

```
POST /chat
{
  "user_id": "uuid",
  "message": "What did I decide about pricing last month?",
  "history": [{"role":"user","content":"..."},{"role":"assistant","content":"..."}]
}

→ {
    "trace_id": "...",
    "answer": "You decided to move to tiered subscription pricing after the March 14 client call.",
    "citations": [
      { "note_id": "...", "snippet": "..." }
    ],
    "confidence": 0.82,
    "refused": false
  }
```

If reranker top score < threshold, `refused: true` and `answer: "I don't have enough context in your notes to answer that confidently."` Frontend can render this differently.

## Step 5 — Related-notes endpoint

Called when the user opens a note.

```
GET /notes/{note_id}/related?user_id=...&limit=5

→ {
    "results": [
      { "note_id": "...", "score": 0.79, "title": "..." }
    ]
  }
```

Served from precomputed links (Linker node) when possible; falls back to live retrieval.

## Step 6 — Writing assistant

Frontend debounces user input (e.g. 800ms) and sends the current draft:

```
POST /assist/writing
{ "user_id": "uuid", "draft": "we should reconsider the pricing model because..." }

→ { "related": [{ "note_id": "...", "snippet": "..." }] }
```

## Step 7 — Weekly digest

Cron in `ai-service` runs weekly per user. Writes the digest as either:
- A new note in the existing app (via the existing app's create-note API), or
- An email via a transactional email provider.

Prefer creating a note — it makes the digest itself searchable.

## Step 8 — Structured Q&A

```
POST /qa/structured
{ "user_id": "uuid", "query": "what are all my open todos?" }

→ {
    "action_items": [
      { "note_id": "...", "text": "reply to Ramesh about contract", "due": "2026-07-21" }
    ]
  }
```

Uses extracted metadata from Postgres, not RAG.

## What to change in the existing app (checklist)

- [ ] Add async save-hook after note create/update.
- [ ] Add search UI call to `POST /search`.
- [ ] Add chat page/panel calling `POST /chat`.
- [ ] Add "Related notes" sidebar on note view calling `GET /notes/{id}/related`.
- [ ] (Optional) Add writing-assistant hint bar calling `POST /assist/writing`.
- [ ] (Optional) Surface weekly digest note in the UI.

Everything else — auth, CRUD, DB schema, existing UI — stays untouched.

## Auth between services

- v1 (demo): shared secret header `X-Internal-Token`. Existing app injects the current `user_id`. AI service trusts it.
- v2 (public): per-user JWT signed by the existing app, verified by `ai-service`.

## Failure modes and what to do

| Failure | Behavior |
|---|---|
| `ai-service` down during save | Save hook drops, note saves. Reconcile job later. |
| Embedding model errors | Ingest node retries with backoff; on final failure, note flagged in Postgres, still searchable via BM25. |
| Reranker times out | Fall back to RRF ranking. Log the miss. |
| Chat confidence below threshold | Refuse to answer; return `refused: true` with source notes anyway. |
| LLM 5xx during chat | Return the retrieved notes as-is with a message; don't hallucinate a synthesized answer. |
