# ScopeRAG

**Production-grade, RBAC- and version-aware hybrid RAG engine** powered by **PostgreSQL 16 + `pgvector`**, **fail-closed Row-Level Security (RLS)**, **PostgreSQL FTS (`tsvector`)**, **local ONNX Runtime** (no PyTorch), and **offline `VeriDiff` faithfulness CI gating**.

> **Current status:** `v0.1.0` — Foundation, strict Pydantic v2 contracts, PostgreSQL 16 + `pgvector` schema, Alembic migrations with fail-closed RLS (`USING` + `WITH CHECK` on `documents`, `chunks`, and `query_logs`), Docker Compose, and GitHub Actions CI. See [ROADMAP.md](ROADMAP.md) for the full `v0.1.0` → `v0.1.6` plan.

## Why ScopeRAG?

Most demo RAG apps skip the exact failure modes that break enterprise systems:
- **Unauthorized data leakage:** ScopeRAG enforces tenant and hierarchical role isolation (`public` ⊂ `engineering` ⊂ `admin`) inside PostgreSQL via `FORCE ROW LEVEL SECURITY` and a `NOBYPASSRLS` role — using transaction-local `set_config(..., true)` so connection pooling cannot leak context.
- **Stale document versions:** Atomic `SHA-256` versioning marks superseded documents `is_active = false`, excluded from the partial HNSW index (`WHERE is_active = true`).
- **Naive vector-only search & filter truncation:** Combines `pgvector` HNSW (with `pgvector >= 0.8` `hnsw.iterative_scan = 'relaxed_order'`) and honest **PostgreSQL FTS (`tsvector` + `ts_rank_cd`)** via RRF, followed by a local quantized ONNX cross-encoder reranker (no PyTorch required).
- **Zero-leakage evaluation:** Separates external retrieval benchmarking (`BEIR SciFact + NFCorpus`, optional `FiQA`) from the enterprise RBAC/version/abstention test suite and offline `VeriDiff` CI regression gate.

## Architecture Overview

```mermaid
flowchart LR
    C["Client / JWT"] --> A["FastAPI Async API"]
    A -->|"set_config(..., true)"| P["PostgreSQL 16 + pgvector"]
    subgraph P["PostgreSQL 16 + pgvector (NOBYPASSRLS + FORCE RLS)"]
        D["documents"]
        CH["chunks (HNSW active + GIN tsvector)"]
        QL["query_logs"]
    end
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for complete locked contracts, Neon SQL-role notes, and the SSE streaming citation protocol.

## Quickstart

### Option A: Docker Compose (Recommended)

```bash
cp .env.example .env
docker compose up --build
curl http://localhost:8000/health
```

### Option B: Local Development (macOS `Postgres.app` + Python 3.11)

1. Install and start [Postgres.app](https://postgresapp.com/) (PostgreSQL 16 or 17 includes `pgvector` out of the box).
2. Create the database and restricted `NOBYPASSRLS` role:
   ```bash
   createdb scoperag
   psql -d scoperag -f docker/init-db.sql
   ```
3. Set up the Python 3.11 environment and run migrations:
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   alembic upgrade head
   ```
4. Run quality gates (including live PostgreSQL RLS tests when `SCOPERAG_TEST_DATABASE_URL` is set):
   ```bash
   ruff check .
   ruff format --check .
   mypy src tests
   SCOPERAG_TEST_DATABASE_URL=postgresql+asyncpg://scoperag_app:scoperag_app_dev@localhost:5432/scoperag \
     SCOPERAG_TEST_ADMIN_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/scoperag \
     pytest -v --cov=scoperag --cov-report=term-missing --cov-fail-under=85
   ```
5. Start the API:
   ```bash
   uvicorn scoperag.api.app:create_app --factory --reload
   ```

## License

MIT — see [LICENSE](LICENSE).
