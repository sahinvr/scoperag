# ScopeRAG Roadmap (`v0.1.0` → `v0.1.6`)

ScopeRAG ships sequentially with atomic, verified patch releases. **All core production, security, retrieval, evaluation, UI, and deployment capabilities land in `v0.1.x` — nothing critical is deferred to `v0.2`.**

## Active Status

- **Current version:** `v0.1.6` (complete, deployed live on Neon Free + Render Free)
- **Live Demo:** [https://scoperag-demo.onrender.com](https://scoperag-demo.onrender.com)
- **Status:** All `v0.1.0` → `v0.1.6` milestones shipped and verified

## Sequential Release Tracker

| Version | Scope | Key Deliverables | Status | Proof |
| :--- | :--- | :--- | :--- | :--- |
| **`v0.1.0`** | Foundation, PostgreSQL 16 + `pgvector` Schema, RLS & CI | Repo scaffold, strict Pydantic v2 contracts, Alembic migration with `FORCE ROW LEVEL SECURITY` (`USING` + `WITH CHECK`) across `documents`, `chunks`, `query_logs`, partial HNSW + GIN `tsvector`, `rls_session` (`set_config(..., true)` + `hnsw.iterative_scan`), `/health`, Dockerfile, Docker Compose, GitHub Actions CI | Done | 20 passed, 2 PG integration skipped (CI live), 97.75% cov, `ruff` + `mypy --strict` green |
| **`v0.1.1`** | Structure-Aware Ingestion, Versioning & ONNX Embedding | MD/TXT/PDF (`pypdf`) parser, `<=384`-token breadcrumb chunker (code/table-safe), atomic `SHA-256` idempotent `v1 → v2` versioning, `Xenova/bge-small-en-v1.5` quantized ONNX embedder (CLS pooling + L2 norm, `HF_HUB_OFFLINE=1` tests) | Done | 40 passed, 3 PG integration live in CI, 94.44% cov, `ruff` + `mypy --strict` green; live ONNX BGE-small `delta=+0.2329`, `q_norm=1.00000`, `peak_rss=163.2 MB`; pre-`v0.1.2` review hardened (`PASS`) |
| **`v0.1.2`** | Hybrid Retrieval, ONNX Reranker & RLS Proof | `pgvector` HNSW + 2-stage `PG FTS (tsvector)` (`AND` → `OR` fallback, length norm) + RRF (`k=60`), `Xenova/ms-marco-MiniLM-L-6-v2` quantized ONNX reranker (finite-checked sigmoid prob), `RetrievalResult` trace, connection-pool & 0% RBAC leak integration tests | Done | 50 passed, 4 PG integration live in CI, 95.52% cov (`retriever.py` 100%, `fusion.py` 100%), `ruff` + `mypy --strict` green; combined ONNX `rerank_rel=0.9904` vs `rerank_irr=0.0000` (`delta=+0.9903`), `combined_peak_rss=196.5 MB`; `v0.1.2` review hardened (`PASS`) |
| **`v0.1.3`** | JWT Auth, Grounded SSE Streaming & Guardrails | HS256 JWT middleware (`Principal → SET LOCAL`), opt-in read-only demo tokens, `/v1/documents`, `/v1/documents/upload`, `/v1/query` JSON + SSE (`sources → token → done`), `[1][2]` citation check, prompt-injection boundary, abstention gate, pluggable `httpx` LLM (`gemini` / `openai_compat` / `extractive`), IP rate limit & daily quota | Done | 60 passed, 5 PG integration live in CI, 93.94% cov, `ruff` + `mypy --strict` green; `v0.1.3` review hardened (`PASS`) |
| **`v0.1.4`** | BEIR Benchmark & `VeriDiff` CI Gate | External `BEIR SciFact + NFCorpus` 4-way ablation (top-1 `NFCorpus dev` calibration, optional `FiQA`), separate 18-doc (21 versions) / 50-case Enterprise suite (strict RBAC, versions, exact codes, abstention confusion matrix), offline `VeriDiff` positive + 5-case hallucination negative-control CI gate | Done | 67 passed, 6 PG integration live in CI, 93.35% cov, `ruff` + `mypy --strict` green; `NFCorpus` nDCG@10 `0.3650` (`hybrid_rerank`), `SciFact` `0.7089` (`hybrid_rrf`), `peak_rss=1297.5 MB`; Enterprise `50/50` (`Hit@1/Hit@5/MRR@5=1.0000`, abstention `F1=1.0000`, `0%` RBAC / `0%` v1 leak); `VeriDiff v0.1.12` `en_accurate` pos `faith=1.0000` (`PASS`) & neg 5/5 `contra=1.0000` (`REJECTED`) |
| **`v0.1.5`** | Zero-Node Split-Pane Web UI & Demo Corpus | Embedded HTML/CSS/JS UI with per-request nonce CSP & Trusted Types, zero DOM HTML sinks, 2-state dark/light theme toggle, role switcher (`public`/`engineering`/`admin`), streaming answer + clickable `[1][2]` sources, Retrieval Inspector (Vector/FTS/RRF/Rerank & latency), RLS `GET /v1/documents`, idempotent `scoperag-seed` CLI (18 docs / 21 versions) | Done | 72 passed, 7 PG integration live in CI, 92.98% cov (`ui/routes.py` 100%, `schemas.py` 100%), `ruff` + `mypy --strict` green; browser verified desktop & 390px mobile (0 console/CSP/Trusted Types errors) |
| **`v0.1.6`** | Hardening, Live Deploy & Release | Neon `asyncpg` TLS/pooler normalizer, `docker/neon-setup.sql`, Render Free Blueprint (`render.yaml`), dynamic `$PORT` + ONNX prefetch `Dockerfile`, `SCOPERAG_REQUIRE_PRODUCTION_SECRET` & `SCOPERAG_RERANK_TOP_N`, rightmost `X-Forwarded-For` anti-spoofing, bounded `max_buckets=4096` rate limiter, streaming `token_usage` telemetry, `app.js` abort/`401`-refresh/CRLF fixes, `[hidden]` CSS fix, live Neon+Render deploy, refreshed UI screenshots & user-friendly `README.md` | Done | 76 passed, 7 PG integration live in CI, 92.79% cov, `ruff` + `mypy --strict` green; live at `https://scoperag-demo.onrender.com`: `/health` `ok` (`pgvector 0.8.7`, `rls_enforced: true`, `app_role_bypassrls: false`), RLS catalog `7/13/18`, RBAC public abstain (`0.000`) vs admin `$145k–$175k [1]` (`1.000`), Gemini 2.5 Flash streaming `token_usage` + `extractive_fallback`, `403` read-only block |

## Per-Version Exit Gate

Every `v0.1.N` release must pass:
1. `ruff check .`
2. `ruff format --check .`
3. `mypy src tests` (strict mode)
4. `HF_HUB_OFFLINE=1 pytest -v --cov=scoperag --cov-report=term-missing --cov-fail-under=85`
5. **Mandatory Independent Review & Hardening:** Inspect the full diff for correctness, security, edge cases, and coverage gaps; fix all P1/P2 findings before advancing to `v0.1.(N+1)`.
6. Conventional commit (`feat(v0.1.N): ...`), push, and verify green GitHub Actions CI (Python 3.11 & 3.12, live PostgreSQL 16 + `pgvector`).
