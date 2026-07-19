# ENGINEERING.md

## Project
An AI layer over an existing note-taking app. The end product is a personal knowledge assistant where **retrieval quality is the star of the show**, and features are built on top of that engine.

## Context
- The differentiator is **measurable retrieval quality + observability + evals**, not feature count.
- The existing notes app stays mostly untouched. AI is a separate service that the app calls.
- Prefer surgical additions to the existing app over rewrites.

## Principles
1. **Retrieval first.** Every feature depends on retrieval. Don't build features on top of broken retrieval.
2. **Measure everything.** Every retrieval change gets an eval run. No "seems better."
3. **Instrument by default.** Every LLM call, embedding call, and retrieval step goes through Langfuse from day one. "I'll add it later" ships without it.
4. **One place for config.** Retrieval knobs (top_n, RRF k, thresholds) live in one YAML file. No magic numbers scattered in code.
5. **Ship the eval.** The README leads with the eval table, not the feature list.

## Coding standards
- Python 3.11+, type hints everywhere.
- `ruff` for lint + format, `mypy` in strict mode where practical.
- FastAPI, async by default.
- Pydantic models for all boundary types (graph state, API requests/responses, config).
- One-file modules where reasonable; split when a file exceeds ~400 lines.
- Tests: `pytest`. Retrieval fusion and reranker logic must have unit tests.

## Anti-goals
- Don't refactor the existing notes CRUD app unless strictly required.
- Don't add "features on top" (chat, digest, related-notes) until Phase 1 + 3 are done.
- Don't skip Langfuse setup.
- Don't hand-tune the eval set to make numbers look good — keep it honest.
- Don't reach for LangChain when raw LangGraph + a thin wrapper works.
- Don't hardcode model names — put them in config.
- Don't invent metrics. Stick to recall@k, MRR, p95 latency, cost per 1k queries, refusal accuracy.

## Reference files
- `FEATURES.md` — what we're building and the tech stack.
- `ARCHITECTURE.md` — how it all fits together, data flow, service split.
- `INTEGRATION.md` — how to bolt this onto the existing notes app.
- `DEPLOYMENT.md` — Docker, Render, Vercel, sizing, runbook.
- `EVAL.md` — eval methodology, dataset construction, metrics targets.
- `PROGRESS.md` — phased checklist, current state, decisions log.

## When in doubt
Ask: "does this make the recall@10 number better, or is it a distraction?" If it's a distraction, defer it.
