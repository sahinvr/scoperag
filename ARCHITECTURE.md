# ScopeRAG Architecture

ScopeRAG is a **2-service, production-grade, RBAC- and version-aware hybrid RAG engine** built on **FastAPI** and **PostgreSQL 16 + `pgvector`**.

Every core architectural guarantee ships inside the `v0.1.x` release line (`v0.1.0` → `v0.1.6`). No core security, retrieval, evaluation, or deployment capability is deferred to `v0.2`.

## High-Level System Architecture

```mermaid
flowchart TB
    Client["Client / Embedded Split-Pane UI / REST API"]
    Client -->|"Authorization: Bearer JWT"| API["FastAPI Async Service"]

    subgraph API_BOX["FastAPI Service (Python 3.11+, <450 MB RAM)"]
        Auth["HS256 JWT Auth -> Principal(sub, tenant_id, role)"]
        Ingest["Ingestion: MD / TXT / PDF -> <=384-tok Chunker + SHA-256 Versioning"]
        Embed["ONNX Embedder: Xenova/bge-small-en-v1.5 (CLS + L2 norm, 384d)"]
        Retrieve["Hybrid Retriever: PG FTS (tsvector) + pgvector HNSW + RRF (k=60)"]
        Rerank["ONNX Reranker: Xenova/ms-marco-MiniLM-L-6-v2 (sigmoid prob)"]
        Gate["Abstention Gate + Pluggable LLM (Gemini / OpenAI-compat / Extractive)"]
        SSE["SSE Stream: sources -> token -> done + Citation Check"]
    end

    API --> Auth
    Auth --> Ingest
    Ingest --> Embed
    Auth --> Retrieve
    Retrieve --> Rerank --> Gate --> SSE

    subgraph DB_BOX["PostgreSQL 16 + pgvector (Unified Database)"]
        Docs["documents (active | superseded, version, sha256)"]
        Chunks["chunks (embedding vector(384), generated tsv, is_active)"]
        Logs["query_logs (trace_id, latencies, abstained, tokens)"]
        RLS["FORCE ROW LEVEL SECURITY (USING + WITH CHECK, NOBYPASSRLS)"]
    end

    Embed -->|"set_config(..., true)"| DB_BOX
    Retrieve -->|"set_config(..., true) + iterative_scan"| DB_BOX
    SSE -->|"set_config(..., true)"| Logs
```

## Locked Design Contracts

### 1. Unified 2-Service Topology
- **Service 1 (`api`):** Async FastAPI service with embedded zero-Node Split-Pane Web UI (added in `v0.1.5`).
- **Service 2 (`db`):** PostgreSQL 16 + `pgvector` storing relational metadata, versioning state, `vector(384)` HNSW embeddings, generated `tsvector` FTS columns, and `query_logs` inside a single transactional database.
- No Redis, Celery, Chroma, or external vector DB required.

### 2. Fail-Closed PostgreSQL Row-Level Security (RLS)
- The application connects strictly as `scoperag_app` (`NOBYPASSRLS`). Admin credentials are reserved exclusively for Alembic migrations.
- **All three tables** (`documents`, `chunks`, `query_logs`) enforce:
  - `ENABLE ROW LEVEL SECURITY`
  - `FORCE ROW LEVEL SECURITY`
  - Fail-closed policy with **both** `USING` (reads/updates/deletes) and `WITH CHECK` (inserts/updates):
    ```sql
    tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
    AND access_level = ANY(string_to_array(COALESCE(current_setting('app.current_roles', true), ''), ','))
    ```
- Session context is set exclusively via parameterized **transaction-local** `SELECT set_config('app.current_tenant', :tenant, true)` and `SELECT set_config('app.current_roles', :roles, true)` inside `rls_session()`. Session-level `SET` is forbidden to guarantee zero leakage across `asyncpg` connection pools.
- Role hierarchy expansion is performed server-side:
  - `public` → `("public",)`
  - `engineering` → `("public", "engineering")`
  - `admin` → `("public", "engineering", "admin")`
- **Managed Postgres (Neon) Pitfall:** Roles created via the Neon Console/API inherit `neon_superuser`, which can bypass RLS. In Neon deployments, `scoperag_app` **must** be created directly via SQL (`CREATE ROLE scoperag_app LOGIN PASSWORD '...';` — omitting superuser-only flags so managed `neondb_owner` succeeds while PostgreSQL defaults both `rolsuper` and `rolbypassrls` to `false`; verify with `SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = 'scoperag_app';`). See `docker/neon-setup.sql`.

### 3. Vector Index & RLS Post-Filtering Protection
- **Partial HNSW Index:** `ix_chunks_embedding_hnsw_active` indexes only `WHERE is_active = true` (`m=16`, `ef_construction=64`, `vector_cosine_ops`) so superseded document versions never pollute the active nearest-neighbor graph.
- **Iterative Index Scans (`pgvector >= 0.8`):** `rls_session()` sets `SET LOCAL hnsw.iterative_scan = 'relaxed_order'` (allowlist-validated) inside a `begin_nested()` savepoint so RLS/metadata predicates cannot silently truncate top-k recall, while degrading safely on older `pgvector` builds without aborting the transaction.

### 4. Honest Sparse Retrieval Naming
- Sparse retrieval uses **PostgreSQL Full-Text Search (`tsvector` generated column + GIN index + `ts_rank_cd`)**.
- It is explicitly **not** Okapi BM25 (different IDF and length-normalization behavior). All docs, UI labels, and benchmark tables refer to it honestly as **`PG FTS (tsvector)`**.

### 5. Local ONNX Runtime & Chunking Contracts (`<450 MB` RAM)
- **Zero PyTorch dependency:** Core server targets `<450 MB` peak RSS RAM on 8 GB Apple Silicon and modest cloud containers.
- **Embedder (`v0.1.1`):** `Xenova/bge-small-en-v1.5` (quantized ONNX, 384d, **CLS pooling** per `1_Pooling/config.json`, L2 normalized, BGE query prefix on queries).
- **Reranker (`v0.1.2`):** `Xenova/ms-marco-MiniLM-L-6-v2` (quantized ONNX, sigmoid probability `0.0–1.0` for calibrated abstention).
- **Chunker (`v0.1.1`):** Structure-aware Markdown/text/PDF (`pypdf` with page numbers), hard cap **`<= 384` tokens including section breadcrumb**, `48`-token intra-section overlap, never crossing heading boundaries, keeping code fences intact and repeating table headers when splitting oversized tables.

### 6. Authentication, Streaming Citations & Safety Controls
- Every `/v1/*` endpoint requires a signed **HS256 JWT** (`sub`, `tenant_id`, `role`).
- Demo role-switcher tokens are issued **only** when `SCOPERAG_DEMO_MODE=true` (default `False`), and public demos run with `SCOPERAG_DEMO_READ_ONLY=true`.
- **SSE Protocol (`v0.1.3`):** `event: sources` (evidence spans + retrieval/rerank scores) → `event: token` (streamed answer deltas) → `event: done` (verified `[1][2]` citations, out-of-range citation warning, stage latencies, token usage).
- **Abstention & Fallback:** Requests below `dev`-calibrated `tau_abstain` (reranker sigmoid probability) abstain without hallucinating. If no LLM key is configured or the daily LLM quota is reached, ScopeRAG falls back cleanly to grounded extractive output.
- **Rate Limiting:** IP-based request limit (`15 req/min` default) + daily LLM quota (`200 req/day` default).

### 7. Two-Suite Zero-Leakage Evaluation & `VeriDiff` CI Gate
- `RESERVED_TEST_SEEDS = {42, 43, 44, 45}` guarded via `assert_not_reserved_seed()`.
- **Suite 1 — External Retrieval Benchmark (`v0.1.4`):** `BEIR SciFact` (5,183 docs, 300 test queries) and `NFCorpus` (3,633 docs, separate `dev` calibration and 323 held-out test queries). Optional cached `FiQA` (57,638 docs) scale script. 4-way ablation via `--backend inmemory`: `lexical_tfidf` vs `vector_bge` vs `hybrid_rrf` vs `hybrid_rerank_minilm` (`nDCG@10`, `Recall@5`, `Recall@10`, `MRR@10`, `p50/p95 ms`, peak RSS MB). Live PostgreSQL 16 `PG FTS (tsvector)` + `pgvector` HNSW + RLS retrieval is verified separately on every push in GitHub Actions CI (`tests/test_rls_integration.py`).
- **Suite 2 — Enterprise Functional & Safety Suite (`v0.1.4`):** Separate 18-document corporate knowledge base (including 3 `v1 → v2` versioned policy pairs) + 50 test cases across 5 categories (Normal QA, Exact Code/Term, Superseded Version Trap, RBAC Leak Trap, Unanswerable Abstention) — asserting **0.0% RBAC leakage**, plus offline **`VeriDiff`** faithfulness/contradiction CI regression gating (kept out of the live serving process to preserve the `<450 MB` RAM budget).
