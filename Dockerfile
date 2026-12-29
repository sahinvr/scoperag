FROM python:3.11-slim AS base

ARG PREFETCH_MODELS=true

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SCOPERAG_CACHE_DIR=/home/scoperag/.cache/scoperag/models

WORKDIR /app

# Create non-root runtime user
RUN groupadd --system scoperag && useradd --system --gid scoperag --create-home scoperag

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY alembic.ini ./
COPY alembic ./alembic

RUN pip install --upgrade pip && pip install . \
    && mkdir -p /home/scoperag/.cache/scoperag/models \
    && chown -R scoperag:scoperag /app /home/scoperag/.cache

USER scoperag

# Prefetch small quantized ONNX models into image cache for fast cold-starts on Render Free.
RUN if [ "$PREFETCH_MODELS" = "true" ]; then \
      python -c "from scoperag.constants import DEFAULT_EMBEDDING_REPO_ID, DEFAULT_EMBEDDING_ONNX_FILE, DEFAULT_RERANKER_REPO_ID, DEFAULT_RERANKER_ONNX_FILE; from scoperag.ingest.embedder import resolve_embedding_model_files; resolve_embedding_model_files(DEFAULT_EMBEDDING_REPO_ID, DEFAULT_EMBEDDING_ONNX_FILE); resolve_embedding_model_files(DEFAULT_RERANKER_REPO_ID, DEFAULT_RERANKER_ONNX_FILE)"; \
    fi

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn scoperag.api.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
