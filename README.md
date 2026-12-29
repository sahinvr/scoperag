# ScopeRAG

**Production-grade, RBAC- and version-aware hybrid RAG engine** powered by **PostgreSQL 16 + `pgvector`**, **fail-closed Row-Level Security (RLS)**, **PostgreSQL FTS (`tsvector`)**, **local quantized ONNX Runtime** (no PyTorch), a **zero-Node split-pane Web UI**, and an **offline `VeriDiff` faithfulness CI gate**.

> **Live Demo:** **[https://scoperag-demo.onrender.com](https://scoperag-demo.onrender.com)** *(Hosted on Neon Free `pgvector 0.8.7` with `FORCE RLS` + Render Free Docker + Gemini 2.5 Flash with automatic `extractive_fallback`. Render Free spins down after 15 min idle; first wake takes ~45–60s.)*

## Why ScopeRAG?

Most demo RAG apps skip the exact failure modes that break enterprise deployments:

- **Database-enforced RBAC & tenant isolation:** Hierarchical access (`public` ⊂ `engineering` ⊂ `admin`) and multi-tenant isolation are enforced inside PostgreSQL via `FORCE ROW LEVEL SECURITY` (`USING` + `WITH CHECK`) across `documents`, `chunks`, and `query_logs` using a `NOBYPASSRLS` runtime role and transaction-local `set_config(..., true)` — zero cross-tenant or cross-role leakage even across pooled `asyncpg` connections.
- **Atomic version superseding (`v1 → v2`):** Re-ingesting a logical document key computes `SHA-256` (no-op on unchanged content) and atomically marks the old version `is_active = false`, excluding superseded chunks from the partial HNSW index (`WHERE is_active = true`).
- **Two-stage hybrid retrieval + local ONNX reranking:** Combines `pgvector` HNSW (with `pgvector >= 0.8` `hnsw.iterative_scan = 'relaxed_order'`) and honest **PostgreSQL FTS (`tsvector` + `ts_rank_cd` with `AND → OR` fallback)** via Reciprocal Rank Fusion (`k=60`), reranked locally by quantized **`Xenova/ms-marco-MiniLM-L-6-v2`**.
- **Grounded streaming & security guardrails:** HS256 JWT auth, opt-in read-only demo tokens, strict CSP with per-request nonces + `require-trusted-types-for 'script'`, zero dangerous DOM sinks, SSE streaming (`sources → token → done`), `[1][2]` citation validation, prompt-injection escaping, confidence-based abstention gate, IP rate limiting, and daily UTC LLM quota with automatic extractive fallback.
- **Zero-leakage evaluation:** Separates external **BEIR** retrieval ablation (`NFCorpus`, `SciFact`) from the 18-doc / 50-case enterprise RBAC/version/abstention suite and verifies both **positive** and **synthetic hallucination negative controls** with offline `VeriDiff`.

## Live Split-Pane UI & PostgreSQL RLS Proof

Both screenshots below are captured directly from **[https://scoperag-demo.onrender.com](https://scoperag-demo.onrender.com)** running the exact same query (`"What is the Senior Software Engineer L5 salary band?"`) under two different signed JWT roles:

### `role: admin` (Light Theme) — Grounded Answer & Retrieval Inspector
![ScopeRAG Admin Light Mode — Grounded answer with verified citation and Retrieval Inspector](docs/screenshots/live-admin-light.png)
*Authorized corpus `18` active (`21` total versions). `gemini:gemini-2.5-flash` streams the cited answer with inline `[1]` inspection, `Vector #1 (0.839)`, `PG FTS #1`, `RRF 0.0328`, and `Rerank 1.000`.*

### `role: public` (Dark Theme) — Fail-Closed RBAC & Abstention Gate
![ScopeRAG Public Dark Mode — Abstained with zero unauthorized salary leakage](docs/screenshots/live-public-abstained-dark.png)
*Authorized corpus `7` active (`9` total versions). PostgreSQL RLS excludes admin chunks before search, returning `Rerank 0.000` on public rows and triggering `low_rerank_confidence (0.000 < 0.250)` with zero leakage.*

## Architecture

```mermaid
flowchart LR
    UI["Split-Pane Web UI (Zero Node, Strict CSP)"] --> API["FastAPI Async API (JWT, Rate Limit, Quota)"]
    API --> EMB["ONNX BGE-small-en-v1.5 (384-d)"]
    API -->|"set_config(..., true)"| PG["PostgreSQL 16 + pgvector (NOBYPASSRLS + FORCE RLS)"]
    subgraph PG
        DOCS["documents (SHA-256 v1 -> v2)"]
        CHUNKS["chunks (Partial HNSW + GIN tsvector)"]
        LOGS["query_logs"]
    end
    PG --> RRF["Reciprocal Rank Fusion (k=60)"]
    RRF --> RR["ONNX MiniLM-L-6-v2 Reranker"]
    RR --> GATE["Abstention Gate (rerank_prob)"]
    GATE --> GEN["Gemini / OpenAI-Compat / Extractive SSE"]
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for locked schema contracts and [ROADMAP.md](ROADMAP.md) for the full `v0.1.0` → `v0.1.6` history.

## Verified Benchmarks

### 1. External BEIR 4-Way Retrieval Ablation

Evaluated with ScopeRAG's real quantized ONNX `Xenova/bge-small-en-v1.5` embedder, real `reciprocal_rank_fusion(rrf_k=60)`, and real quantized ONNX `Xenova/ms-marco-MiniLM-L-6-v2` reranker (`top-20`).

> **Honest baseline note:** `--backend inmemory` pairs an in-memory TF-IDF lexical baseline with ScopeRAG's exact ONNX models and RRF fusion. Live PostgreSQL 16 (`pgvector` HNSW + 2-stage `PG FTS (tsvector)` + RLS) is verified separately on every push in GitHub Actions CI (`tests/test_rls_integration.py`).

- **Dev-calibrated `tau_abstain` (top-1 `rerank_prob`, `NFCorpus dev`, seed=101):** **`0.175`** (`F1 = 0.6950`)
- **Benchmark peak RSS RAM (combined ONNX + full corpus):** **`1297.5 MB`**

**NFCorpus (`test` — 3,633 docs, 323 queries)**

| Method | nDCG@10 | Recall@5 | Recall@10 | MRR@10 | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical_tfidf` | 0.3068 | 0.1210 | 0.1522 | 0.5048 | 1.1 | 13.3 |
| `vector_bge` | 0.3438 | 0.1270 | 0.1616 | 0.5294 | 4.3 | 15.0 |
| `hybrid_rrf` | 0.3581 | 0.1393 | 0.1722 | 0.5615 | 6.6 | 22.1 |
| `hybrid_rerank_minilm` | **0.3650** | 0.1381 | 0.1712 | **0.5836** | 708.1 | 942.0 |

**SciFact (`test` — 5,183 docs, 300 queries)**

| Method | nDCG@10 | Recall@5 | Recall@10 | MRR@10 | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical_tfidf` | 0.6444 | 0.7259 | 0.7921 | 0.6035 | 6.8 | 28.2 |
| `vector_bge` | 0.7088 | 0.7607 | 0.8346 | 0.6759 | 6.7 | 13.4 |
| `hybrid_rrf` | **0.7089** | 0.7517 | 0.8436 | 0.6712 | 13.8 | 42.7 |
| `hybrid_rerank_minilm` | 0.7005 | 0.7477 | **0.8518** | 0.6607 | 723.9 | 973.3 |

### 2. Enterprise 18-Doc (21 Versions) / 50-Case Safety & Quality Suite

Source report: [v0.1.4_enterprise_report.md](benchmarks/results/v0.1.4_enterprise_report.md) (`tau_abstain = 0.250`, runtime peak RSS **`287.8 MB`**; combined ONNX model-only footprint **`196.5 MB`**).

| Category | Passed | Total | Rate |
| :--- | ---: | ---: | ---: |
| `normal_qa` | 10 | 10 | 100.0% |
| `exact_code` | 10 | 10 | 100.0% |
| `version_trap` | 10 | 10 | 100.0% |
| `rbac_leak_trap` | 10 | 10 | 100.0% |
| `abstention_trap` | 10 | 10 | 100.0% |
| **Overall** | **50** | **50** | **100.0%** |

- **RBAC leakage:** **`0 / 10` (0.0%)** · **Superseded `v1` leakage:** **`0 / 10` (0.0%)**
- **Answerable retrieval quality (30 cases):** `Hit@1 = 1.0000`, `Hit@5 = 1.0000`, `MRR@5 = 1.0000`
- **Abstention confusion matrix (50 cases, `abstain=True` positive):** `TP=20, FP=0, TN=30, FN=0` (**Precision / Recall / F1 = `1.0000`**)

### 3. Offline `VeriDiff v0.1.12` Faithfulness CI Gate (`en_accurate`)

| Control Set | Cases | Mean Faithfulness | Mean Contradiction | Gate Outcome |
| :--- | ---: | ---: | ---: | :--- |
| Positive (grounded extractive answers) | 30 | **1.0000** | **0.0000** | `PASS` |
| Negative (synthetic contradicted hallucinations) | 5 | **0.0000** | **1.0000** | `REJECTED` (5/5 caught) |

## API Endpoints

| Method | Path | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Public | Zero-Node Split-Pane Web UI (per-request CSP nonce + Trusted Types) |
| `GET` | `/health` | Public | Live PostgreSQL connectivity, `pgvector` version & `FORCE RLS` probe |
| `POST` | `/v1/demo/tokens` | Public (opt-in) | Short-lived read-only demo JWTs (`404` when `SCOPERAG_DEMO_MODE=false`) |
| `GET` | `/v1/documents` | Bearer JWT | RLS-filtered catalog (`?include_superseded=true` supported) |
| `POST` | `/v1/documents` | Write JWT | JSON ingest with atomic `SHA-256` `v1 → v2` superseding |
| `POST` | `/v1/documents/upload` | Write JWT | Streaming `.md`/`.txt`/`.pdf` upload (`413` byte cap) |
| `POST` | `/v1/query` | Bearer JWT | Hybrid RAG query (`JSON` or SSE `sources → token → done`) |

## Quickstart (Docker Compose)

```bash
cp .env.example .env
# Optional: enable interactive demo UI & seed the 18-doc NovaCloud corpus
SCOPERAG_DEMO_MODE=true docker compose up --build -d
docker compose --profile demo run --rm seed
open http://localhost:8000
```

## Zero-Cost Cloud Deploy (Neon Free + Render Free)

1. **Neon PostgreSQL (Free Tier, `pgvector 0.8+`, no card required):**
   - Create a Neon project and open the **SQL Editor**.
   - Run [docker/neon-setup.sql](docker/neon-setup.sql) after replacing `CHANGE_ME_STRONG_PASSWORD` with a unique random password.
   - Confirm the final query prints `rolbypassrls = false` for `scoperag_app`.
2. **Run migrations and seed once from your machine (never commit secrets):**
   ```bash
   export SCOPERAG_ADMIN_DATABASE_URL="postgresql://neondb_owner:<OWNER_PW>@<NEON_HOST>/neondb?sslmode=require"
   export SCOPERAG_DATABASE_URL="postgresql://scoperag_app:<APP_PW>@<NEON_HOST>/neondb?sslmode=require"
   .venv/bin/alembic upgrade head
   .venv/bin/scoperag-seed
   ```
   *(ScopeRAG automatically normalizes Neon `sslmode=require`, `channel_binding=require`, and `-pooler.` statement cache settings for `asyncpg`.)*
3. **Render Free Web Service (Docker, 512 MB RAM, no card required):**
   - Connect the repository via [render.yaml](render.yaml) (Blueprint deploy).
   - Fill in the 3 secret env vars directly in the Render dashboard:
     - `SCOPERAG_DATABASE_URL` (the restricted `scoperag_app` Neon connection string — **never** the owner/admin URL)
     - `SCOPERAG_JWT_SECRET` (random 32+ byte string, e.g. `openssl rand -hex 32`)
     - `SCOPERAG_LLM_API_KEY` (optional free Gemini AI Studio key; or set `SCOPERAG_LLM_PROVIDER=extractive`)
   - Verify `https://<your-service>.onrender.com/health` returns `"status": "ok"` and `"rls_enforced": true`.

## Local Development & Quality Gates

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests benchmarks
ruff format --check src tests benchmarks
mypy --strict src tests benchmarks
HF_HUB_OFFLINE=1 pytest -v --cov=scoperag --cov-fail-under=85
```

## License

MIT — see [LICENSE](LICENSE).
