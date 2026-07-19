# Notes AI — Documentation Set

Design and implementation notes for the AI layer over the NoteFlow note-taking app.

## What these files are for

| File | Purpose |
|---|---|
| `ENGINEERING.md` | Project context, principles, coding standards, anti-goals |
| `FEATURES.md` | Full feature list + tech stack |
| `ARCHITECTURE.md` | System design, data flow, service split, config |
| `INTEGRATION.md` | How the AI layer bolts onto the existing app |
| `DEPLOYMENT.md` | Docker, Render (backend), Vercel (frontend), sizing, runbook |
| `EVAL.md` | Eval methodology, dataset construction, metrics |
| `PROGRESS.md` | Phased checklist, current state, decisions log |

## The one-line pitch

> A personal knowledge assistant over a note-taking app. Hybrid retrieval (BM25 + bge-small dense + RRF + bge-reranker cross-encoder) with a LangGraph ingestion pipeline. Instrumented end-to-end with Langfuse. Eval harness on 100 labeled queries with published ablation numbers.

## Reading order (first time)

1. `ENGINEERING.md` — principles.
2. `FEATURES.md` — what.
3. `ARCHITECTURE.md` — how.
4. `EVAL.md` — how it's proven to work.
5. `INTEGRATION.md` — how it ships.
6. `DEPLOYMENT.md` — where it runs and what it costs.
7. `PROGRESS.md` — current state.

## Working conventions

- Start from `PROGRESS.md`: take the next unchecked item in the current phase, and tick it when the change is verified (not when it's written).
- Any non-obvious decision — model choice, threshold, config value — gets a one-line entry in the `PROGRESS.md` decisions log with the reasoning.
- Retrieval changes are not done until an eval run backs them up.
