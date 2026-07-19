# See DEPLOYMENT.md for the reasoning behind the layer split and the runtime env.
#
# Phase 0: no model layer yet. Once Phase 1 adds fastembed, insert a build stage
# that pre-downloads the weights into /models so cold starts don't pay for it:
#
#   FROM builder AS models
#   ENV HF_HOME=/models
#   RUN python -c "from fastembed import TextEmbedding, TextCrossEncoder; \
#       TextEmbedding('BAAI/bge-small-en-v1.5'); TextCrossEncoder('BAAI/bge-reranker-base')"

# ---- builder ----
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
COPY pyproject.toml ./
RUN pip install --prefix=/install .

# ---- runtime ----
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=1

RUN useradd -m -u 1000 app
WORKDIR /app

COPY --from=builder /install /usr/local
COPY app/ ./app/
COPY config/ ./config/

RUN mkdir -p /models && chown -R app:app /app /models
USER app

EXPOSE 8000

# --workers 1 is deliberate: each worker loads its own copy of the models and
# keeps its own in-memory BM25 index, which would diverge between workers.
# Scale with Render instances, not uvicorn workers.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
