# DEPLOYMENT.md

Two deploy targets, one Docker image.

| Component | Platform | Artifact |
|---|---|---|
| Notes app (Next.js) | Vercel | Git push, native build |
| `ai-service` (FastAPI) | Render | Docker image built from `ai-service/Dockerfile` |
| Postgres (notes, source of truth) | Neon | Already provisioned |
| Postgres (AI metadata) | Neon or Render Postgres | Separate database |
| Vector store | See "Vector store decision" below | — |
| Langfuse | Langfuse Cloud | Hosted, free tier |

```
┌──────────────┐   HTTPS    ┌────────────────────┐
│   Vercel     │  (proxy)   │      Render        │
│  Next.js app │───────────►│  ai-service:8000   │
│              │  X-Internal│  Docker            │
└──────┬───────┘   -Token   └─────────┬──────────┘
       │                              │
       ▼                              ▼
  Neon (notes)              Neon (AI metadata) + vectors
                                      │
                                      └──► Langfuse Cloud
```

The browser never talks to `ai-service` directly. All AI calls go through Next.js route handlers that inject the Clerk `userId` server-side. This is deliberate — see "Auth between services" in `INTEGRATION.md`; a browser that supplies its own `user_id` to a service that trusts it is a data leak.

---

## Sizing: read this before picking a Render plan

The reranker drives the memory budget, and the free tier does not fit.

| Component | fp32 resident |
|---|---|
| PyTorch CPU runtime | ~400–800 MB |
| `bge-small-en-v1.5` (33M params) | ~130 MB |
| `bge-reranker-base` (278M params) | ~1.1 GB |

That is ~2 GB, against 512 MB on Render Free and Starter. Naively deploying the stack in `FEATURES.md` gets you an OOM kill on first request, not a slow response.

**Recommendation: serve both models as int8 ONNX rather than fp32 PyTorch.** Use `fastembed` (or `optimum.onnxruntime`), which ships quantized ONNX builds of exactly these two models and drops `torch` from the image entirely:

| Component | int8 ONNX resident |
|---|---|
| ONNX Runtime | ~100 MB |
| `bge-small-en-v1.5` | ~35 MB |
| `bge-reranker-base` | ~300 MB |

~450 MB, and int8 ONNX is typically **2–4× faster than fp32 PyTorch on CPU** — which is also how the `p95 < 500ms` target in `EVAL.md` becomes reachable on a shared vCPU. Image size drops from ~4 GB to well under 1 GB, which materially improves cold starts.

This is a decision with a quality cost (int8 quantization loses a little reranker precision). Measure it: run the Phase 3 ablation once with fp32 and once with int8 and record the delta. If recall@10 moves less than ~0.01, ship int8. **Log the outcome in the `PROGRESS.md` decisions log** — it is a good interview answer either way.

**Plan floor:** Render Standard (2 GB) with fp32, or Render Starter (512 MB) with int8 ONNX if you keep the rest of the image lean. Do not plan on Free: it has no persistent disk and spins down after 15 minutes of inactivity, which for a public portfolio demo means the first visitor waits through a cold start plus model load.

---

## Vector store decision

`ARCHITECTURE.md` commits to ChromaDB. On Render that has a catch: local-persistent Chroma needs a **persistent disk**, disks are paid-tier only, and attaching one disables zero-downtime deploys and pins you to a single instance. Without a disk, every deploy wipes the index and you re-run backfill.

Three options:

1. **Chroma with a Render persistent disk** — closest to the docs. Accept single-instance and brief deploy downtime. Fine for a portfolio demo.
2. **pgvector on the Neon Postgres you already run** — one less service, survives deploys for free, no disk, scales horizontally. You already need Postgres for metadata; this collapses two dependencies into one.
3. **Chroma Cloud** — managed, but another vendor and another bill.

**Recommendation: (2), pgvector on Neon.** It removes the disk constraint entirely and the retrieval code sits behind your own `retrieve()` interface anyway, so the swap is contained. `ARCHITECTURE.md` and `FEATURES.md` both name Chroma — if you take this route, update them and log it, rather than leaving the docs lying.

Whichever you pick: the `rank_bm25` index is in-process and rebuilds on every cold start. At 400 notes that is well under a second, so leave it in memory and skip the Redis cache until it actually hurts.

---

## Local development

`ai-service/docker-compose.yml` — for local work only. Nothing here deploys to Render.

```yaml
services:
  ai-service:
    build: .
    ports: ["8000:8000"]
    env_file: .env
    volumes:
      - ./app:/app/app          # hot reload
      - hf-cache:/root/.cache/huggingface
    command: uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
    depends_on: [postgres, chroma]

  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: ai
      POSTGRES_PASSWORD: ai
      POSTGRES_DB: ai_service
    ports: ["5433:5432"]        # 5433 to avoid clashing with a local Postgres
    volumes: [pgdata:/var/lib/postgresql/data]

  chroma:
    image: chromadb/chroma:latest
    ports: ["8001:8000"]
    volumes: [chromadata:/chroma/chroma]

  redis:
    image: redis:7-alpine
    ports: ["6379:6379"]

volumes: { pgdata: {}, chromadata: {}, hf-cache: {} }
```

The `hf-cache` volume matters: without it every container rebuild re-downloads ~1.5 GB of model weights.

Langfuse: use the cloud free tier locally too. Self-hosting it adds Clickhouse and a worker to this file for no benefit at this stage.

---

## Dockerfile (`ai-service/Dockerfile`)

Multi-stage, models baked into the image at build time. **Do not download weights at container start** — on Render that turns every cold start into a multi-minute stall and a failed health check.

```dockerfile
# ---- builder ----
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN pip install uv && \
    uv export --frozen --no-dev --format requirements-txt > requirements.txt && \
    pip install --prefix=/install -r requirements.txt

# ---- model layer ----
FROM builder AS models
ENV HF_HOME=/models
RUN python -c "\
from fastembed import TextEmbedding, TextCrossEncoder; \
TextEmbedding('BAAI/bge-small-en-v1.5'); \
TextCrossEncoder('BAAI/bge-reranker-base')"

# ---- runtime ----
FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=1

RUN useradd -m -u 1000 app
WORKDIR /app

COPY --from=builder /install /usr/local
COPY --from=models  /models  /models
COPY app/ ./app/
COPY config/ ./config/

RUN chown -R app:app /app /models
USER app

EXPOSE 8000
# Render injects $PORT. Default to 8000 for local runs.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
```

Notes on the non-obvious bits:

- **`HF_HUB_OFFLINE=1`** turns a missing model into a loud startup failure instead of a silent runtime download. You want that failure at deploy time.
- **`--workers 1`.** Each worker loads its own copy of both models. Two workers doubles your memory and gives each worker a divergent in-memory BM25 index. Scale with Render instances, not workers.
- **`OMP_NUM_THREADS=1`** stops ONNX/torch from spawning a thread per core on a shared vCPU, where oversubscription makes p95 worse, not better.
- Non-root `app` user, because there is no reason not to.

Add a `.dockerignore` (`eval/data/`, `.venv/`, `tests/`, `.git/`, `**/__pycache__/`) — the eval corpus has no business in a production image.

---

## Render deployment

Commit `ai-service/render.yaml` as a Blueprint so the config is in git rather than clicked into a dashboard:

```yaml
services:
  - type: web
    name: noteflow-ai
    runtime: docker
    dockerfilePath: ./Dockerfile
    dockerContext: .
    rootDir: ai-service
    plan: starter                  # standard if you stay on fp32 — see Sizing
    region: oregon                 # keep near your Neon region
    healthCheckPath: /healthz
    autoDeploy: false              # deliberate: see runbook
    envVars:
      - key: INTERNAL_TOKEN
        generateValue: true        # Render generates; copy into Vercel
      - key: DATABASE_URL
        sync: false                # set in dashboard, never in git
      - key: LANGFUSE_PUBLIC_KEY
        sync: false
      - key: LANGFUSE_SECRET_KEY
        sync: false
      - key: LANGFUSE_HOST
        value: https://cloud.langfuse.com
      - key: OPENAI_API_KEY
        sync: false
      - key: RETRIEVAL_CONFIG_PATH
        value: /app/config/retrieval.yaml
```

`healthCheckPath` needs `/healthz` to return 200 **only after the models are resident** — otherwise Render routes traffic to an instance that will OOM or stall on the first query. Load the models at import time (or in a FastAPI lifespan handler) and let the health check fail until they are ready.

`autoDeploy: false` is intentional. Every deploy without a persistent disk drops the BM25 index and, on Chroma-with-no-disk, the vectors too. Deploys should be a decision, not a side effect of pushing a README fix.

**Sequencing note:** the reconcile/backfill endpoint is what makes a deploy recoverable. Get `POST /ingest` idempotent (Phase 2) and the backfill script working (Phase 6) *before* the first Render deploy, or you will have no way to repopulate an index you just wiped.

---

## Vercel deployment

The Next.js app already deploys here. Three additions:

**1. Environment variables** (Project Settings → Environment Variables):

| Var | Scope | Notes |
|---|---|---|
| `AI_SERVICE_URL` | Server only | `https://noteflow-ai.onrender.com`. No `NEXT_PUBLIC_` prefix — this must not reach the browser. |
| `INTERNAL_TOKEN` | Server only | Copy from the value Render generated. |

**2. A proxy route handler.** The browser calls `/api/ai/search`; Next.js attaches the Clerk `userId` server-side and forwards. The client never chooses its own identity:

```ts
// src/app/api/ai/search/route.ts
import { auth } from "@clerk/nextjs/server";
import { NextResponse } from "next/server";

export async function POST(req: Request) {
  const { userId } = await auth();
  if (!userId) return NextResponse.json({ message: "Unauthorized" }, { status: 401 });

  const { query, top_k } = await req.json();

  const res = await fetch(`${process.env.AI_SERVICE_URL}/search`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Internal-Token": process.env.INTERNAL_TOKEN!,
    },
    body: JSON.stringify({ user_id: userId, query, top_k }),
  });

  return NextResponse.json(await res.json(), { status: res.status });
}
```

**3. The save hook needs `waitUntil`.** This is the one that silently does nothing if you get it wrong. On Vercel a floating promise is killed the moment the response is returned, so the fire-and-forget POST in `INTEGRATION.md` never lands:

```ts
import { waitUntil } from "@vercel/functions";

// after the DB commit succeeds, inside the saveNote handler:
waitUntil(
  fetch(`${process.env.AI_SERVICE_URL}/ingest`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Internal-Token": process.env.INTERNAL_TOKEN!,
    },
    body: JSON.stringify({ note_id: notesId, user_id: userId, content: editorState }),
  }).catch((e) => console.error("ingest failed", e))
);
```

Requires `npm i @vercel/functions`. Note that `createNoteBook` is currently `runtime = "edge"`; keep the ingest hook on the Node runtime unless you have confirmed the edge behaviour you need.

**Build-config warning:** `next.config.ts` sets `typescript.ignoreBuildErrors` and `eslint.ignoreDuringBuilds`. Vercel will deploy code that does not typecheck. Type errors in the proxy routes — a wrong response shape, a missing env var type — will reach production as runtime 500s instead of failing the build. Consider running `tsc --noEmit` in CI even if you leave the Next config as-is.

---

## Deploy runbook (first time)

Order matters; each step verifies before the next.

1. Provision the AI Postgres database and run migrations. Confirm connectivity from your machine.
2. `docker build` locally, run the image, hit `/healthz`. Watch `docker stats` — if RSS is near your Render plan's limit locally, it will OOM there.
3. Create the Render Blueprint. Set the `sync: false` secrets in the dashboard. Deploy.
4. Hit the public `/healthz`. Then `/search` with a hand-crafted `X-Internal-Token` and a known `user_id`. Confirm a trace lands in Langfuse.
5. Run the backfill script against production to populate the index.
6. Add the Vercel env vars, deploy the proxy route, verify end-to-end from the browser.
7. Confirm a note save produces a fresh ingest trace in Langfuse. If it does not, the `waitUntil` is wrong.

---

## Failure modes

| Symptom | Likely cause |
|---|---|
| Render deploy OOMs during startup | fp32 models on a 512 MB plan. See Sizing. |
| Health check times out on deploy | Models downloading at runtime instead of baked into the image. Check `HF_HUB_OFFLINE`. |
| First request after idle takes 30s+ | Free/Starter spin-down. Expected. Use an uptime pinger, or accept it and say so in the README. |
| Search returns empty after every deploy | Vector store had no persistent disk. Re-run backfill, then revisit the vector store decision. |
| Notes save fine, nothing ever gets indexed | Missing `waitUntil` on Vercel. The promise is being killed. |
| `401` from `ai-service` | `INTERNAL_TOKEN` drifted between Render and Vercel after a `generateValue` regeneration. |
| Memory climbs steadily until restart | More than one uvicorn worker, or BM25 index rebuilt per request instead of cached. |

---

## Cost

| Item | Plan | Monthly |
|---|---|---|
| Vercel | Hobby | $0 |
| Render web service | Starter (int8 ONNX) | ~$7 |
| Render web service | Standard (fp32) | ~$25 |
| Neon Postgres | Free | $0 |
| Langfuse Cloud | Free tier | $0 |
| OpenAI `gpt-4o-mini` (ingestion + chat, demo traffic) | Pay-as-you-go | ~$1–5 |

The int8 ONNX decision is worth roughly $18/month on top of the latency win, which is the practical argument for measuring the quality delta rather than assuming it is unacceptable.
