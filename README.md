# ScopeRAG

**Ask questions across company documents without leaking confidential data to the wrong role or citing outdated policies.** ScopeRAG is a lightweight, self-hostable AI search and Q&A engine built on PostgreSQL, hybrid search, and local ONNX models — with a live interactive web UI and strict database-level access control.

> **Try the Live Demo:** **[https://scoperag-demo.onrender.com](https://scoperag-demo.onrender.com)**
> *Hosted on free-tier infrastructure (Neon PostgreSQL + Render + Gemini 2.5 Flash with automatic offline fallback). If the app has been idle for 15 minutes, the first load takes ~45–60 seconds to wake up.*

---

## Try the Live Demo in 30 Seconds

The demo comes preloaded with **NovaCloud**, a fictional company knowledge base containing **18 documents** across **3 access levels** (`public`, `engineering`, `admin`), including **3 older policy versions (`v1`) replaced by newer ones (`v2`)**.

1. **Pick a clearance role on the 2.5D Access Gate:** preview the 3 PostgreSQL RLS strata (`Public: 7` · `Engineering: 13` · `Admin: 18`) and live `SET LOCAL app.current_roles` readout, then click **Enter workspace as Public** (or **Test RBAC trap** to jump straight into the salary test). Self-hosted deployments with `SCOPERAG_DEMO_MODE=false` can sign in on the **Bearer JWT** tab.
2. **Test the RBAC trap as `Public` (`7` visible documents):** ask *"What is the Senior Software Engineer L5 salary band?"*.
   → ScopeRAG refuses to answer (`Abstained`) because `public` users cannot access `admin` salary docs.
3. **Switch the top bar to `Admin` (`18` visible documents):** the same question runs automatically.
   → ScopeRAG answers **`$145,000 to $175,000 USD [1]`** with verified source citations.
4. **Click `[1]` inside the answer:** the right-hand **Retrieval Inspector** highlights and opens the exact paragraph that backs the answer, along with its search scores and stage latencies.
5. **Inspect `v1 → v2` diffs & RLS audit logs:**
   - Click **`Corpus`** → **`Compare v1→v2`** on *Refund Policy* to inspect the line-by-line policy update (`30 days` → `14 days`).
   - Click **`Audit`** to open the live RLS-filtered query log with timestamps, outcomes, rerank probabilities, latencies, token usage, and an **Abstained only** filter.
   - Click **`Gate`** anytime to return to the 2.5D Access Clearance Gate.

---

## See It in Action

All screenshots below are captured directly from **[https://scoperag-demo.onrender.com](https://scoperag-demo.onrender.com)** running `v0.2.1` live on Neon PostgreSQL + Render Free:

### 2.5D Access Clearance Gate (Dark theme) — Preview RLS strata before entering
![ScopeRAG 2.5D Isometric Access Clearance Gate — Admin role dark mode with live PostgreSQL RLS strata preview](docs/screenshots/live-access-gate-dark.png)
*Interactive pure CSS/SVG 2.5D clearance selector with live `SET LOCAL app.current_roles` readout, one-click **Test RBAC trap**, and a **Bearer JWT** tab for self-hosted deployments.*

### `Admin` role (Light theme) — Grounded answer & source inspector
![ScopeRAG Admin Light Mode — Grounded answer with verified citation and Retrieval Inspector](docs/screenshots/live-admin-light.png)
*Single-row workspace topbar (`Corpus (18)`, `Audit`, `Gate`). Answers `$145,000 to $175,000 USD [1]` using `gemini-2.5-flash` (`Citations: verified`, `Rerank 1.000`, `18568 ms` total on a 0.1-vCPU free container) and opens chunk `#1` on click.*

### `Public` role (Dark theme) — Access blocked & zero leakage
![ScopeRAG Public Dark Mode — Abstained with zero unauthorized salary leakage](docs/screenshots/live-public-abstained-dark.png)
*Sees only 7 active documents (9 total versions). Admin documents are excluded by PostgreSQL before search, scoring `Rerank 0.000` and triggering safe abstention (`LLM 0.0 ms`, `8313 ms` total, zero salary leaked).*

<details>
<summary><strong>View live v1 → v2 Version Diff &amp; RLS Audit Log screenshots</strong></summary>

### `v1 → v2` Version Diff (`Corpus` modal, Light theme)
![ScopeRAG Version Diff — Refund Policy v1 to v2 line-level diff inside Authorized Corpus modal](docs/screenshots/live-version-diff-light.png)
*Line-by-line `difflib` diff rendered under PostgreSQL RLS (`policy/refund`, `+6 -4`), clearly contrasting the superseded `30 days` rule against the active `14 days` policy.*

### RLS Query Audit Log (`Audit` modal, Dark theme)
![ScopeRAG RLS Query Audit Log — Live PostgreSQL query_logs table filtered by role](docs/screenshots/live-audit-log-dark.png)
*Live `query_logs` rows filtered by PostgreSQL RLS (`19` queries, `8` abstained visible to `admin`) showing role, outcome, rerank probability, latency, and streaming token usage (`552/33`), with an **Abstained only** filter.*

</details>

---

## What ScopeRAG Solves

Most starter RAG demos skip the problems that actually break real company deployments:

- **Role-based security inside the database:** Access rules (`public` ⊂ `engineering` ⊂ `admin`) are enforced directly by PostgreSQL Row-Level Security — even if application code has a bug, the database refuses to return unauthorized rows.
- **No outdated answers:** Uploading an updated document automatically detects changes (`SHA-256`), creates a new version (`v2`), and excludes the old version (`v1`) from active search.
- **Answers you can trust (and safe refusals):** Every claim carries inline `[1][2]` citations pointing to exact source chunks. When evidence is weak or hidden by permissions, ScopeRAG says *"I cannot answer"* instead of guessing.
- **Small, simple footprint:** Runs as just **2 services** (FastAPI + PostgreSQL with `pgvector`). No PyTorch, no GPU, and no separate vector database — ~288 MB peak RSS in eval (runs comfortably on free 512 MB cloud tiers).

---

## Key Results at a Glance

| Check | Result | What It Means |
| :--- | :--- | :--- |
| Unauthorized role leaks (RBAC traps) | **`0 / 10` (0.0%)** | Zero confidential rows leaked to lower roles |
| Outdated `v1` policy leaks | **`0 / 10` (0.0%)** | Only the latest active document version is retrieved |
| Enterprise safety & QA suite | **`50 / 50` (100%)** | `Hit@1 = 1.0000`, `MRR@5 = 1.0000`, abstention `F1 = 1.0000` |
| Hallucination detection (`VeriDiff`) | **`5 / 5` caught** | Flags contradicted answers (`1.0000` contradiction rate); grounded answers pass at `1.0000` |
| Eval process peak RSS (same ONNX models) | **`287.8 MB` RSS** | Both local ONNX models loaded (combined model footprint: `196.5 MB`; runs on free 512 MB Render tier) |

<details>
<summary><strong>View full BEIR (NFCorpus &amp; SciFact), Enterprise &amp; VeriDiff benchmark tables</strong></summary>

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

Source report: [v0.1.4_enterprise_report.md](benchmarks/results/v0.1.4_enterprise_report.md) (`tau_abstain = 0.250`, eval process peak RSS **`287.8 MB`**).

| Category | Passed | Total | Rate |
| :--- | ---: | ---: | ---: |
| `normal_qa` | 10 | 10 | 100.0% |
| `exact_code` | 10 | 10 | 100.0% |
| `version_trap` | 10 | 10 | 100.0% |
| `rbac_leak_trap` | 10 | 10 | 100.0% |
| `abstention_trap` | 10 | 10 | 100.0% |
| **Overall** | **50** | **50** | **100.0%** |

- **Abstention confusion matrix (50 cases, `abstain=True` positive):** `TP=20, FP=0, TN=30, FN=0` (**Precision / Recall / F1 = `1.0000`**)

### 3. Offline `VeriDiff v0.1.12` Faithfulness CI Gate (`en_accurate`)

| Control Set | Cases | Mean Faithfulness | Mean Contradiction | Gate Outcome |
| :--- | ---: | ---: | ---: | :--- |
| Positive (grounded extractive answers) | 30 | **1.0000** | **0.0000** | `PASS` |
| Negative (synthetic contradicted hallucinations) | 5 | **0.0000** | **1.0000** | `REJECTED` (5/5 caught) |

</details>

---

## How to Use ScopeRAG

### Option 1: Run Locally with Docker (3 Commands)

Requires Docker Desktop. Starts PostgreSQL 16 (`pgvector`), runs migrations, loads the 18-document NovaCloud demo corpus, and opens the Web UI.

```bash
cp .env.example .env
SCOPERAG_DEMO_MODE=true docker compose up --build -d
docker compose --profile demo run --rm seed
```

Open **`http://localhost:8000`** in your browser. Interactive API docs are available at **`http://localhost:8000/docs`**.

*(To use an LLM like Gemini locally, add `SCOPERAG_LLM_PROVIDER=gemini` and `SCOPERAG_LLM_API_KEY=...` to `.env`. Without an API key, ScopeRAG automatically runs in zero-cost `extractive` mode.)*

### Option 2: Call the REST API (`curl` Examples)

**1. Grab a short-lived read-only demo token** (when `SCOPERAG_DEMO_MODE=true`):

```bash
curl -s -X POST http://localhost:8000/v1/demo/tokens | python3 -m json.tool
```

**2. List documents visible to your role:**

```bash
export TOKEN="<paste-token-here>"
curl -s -H "Authorization: Bearer $TOKEN" \
  "http://localhost:8000/v1/documents?include_superseded=true" | python3 -m json.tool
```

**3. Ask a question and get a cited answer:**

```bash
curl -s -X POST http://localhost:8000/v1/query \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the standard customer refund window?", "mode": "hybrid_rerank", "top_k": 5, "stream": false}' \
  | python3 -m json.tool
```

*(Set `"stream": true` for Server-Sent Events: `sources → token → done`.)*

**4. Add or update a document (requires a write-enabled JWT):**

```bash
curl -s -X POST http://localhost:8000/v1/documents \
  -H "Authorization: Bearer $WRITE_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "logical_doc_key": "policy/refund",
    "title": "Refund Policy",
    "access_level": "public",
    "content": "# Refund Policy\nStandard refunds are valid for 14 days."
  }'
```

Re-sending the same `logical_doc_key` with new text automatically creates `v2` and hides `v1` from search. Sending identical text is a safe no-op.

<details>
<summary><strong>API Endpoints Reference</strong></summary>

| Method | Path | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Public | Interactive split-pane Web UI |
| `GET` | `/health` | Public | Database connectivity, `pgvector` version & RLS enforcement check |
| `POST` | `/v1/demo/tokens` | Public (opt-in) | Read-only demo JWTs (`404` when `SCOPERAG_DEMO_MODE=false`) |
| `GET` | `/v1/documents` | Bearer JWT | Role-filtered document catalog (`?include_superseded=true` supported) |
| `GET` | `/v1/documents/diff` | Bearer JWT | Line-level diff between two authorized versions (`?logical_doc_key=...`) |
| `POST` | `/v1/documents` | Write JWT | Ingest or atomically update a Markdown/text document |
| `POST` | `/v1/documents/upload` | Write JWT | Upload a `.md`, `.txt`, or `.pdf` file (5 MB default cap) |
| `POST` | `/v1/query` | Bearer JWT | Hybrid RAG query (`JSON` or SSE streaming) |
| `GET` | `/v1/audit` | Bearer JWT | RLS-filtered recent query telemetry (`?limit=25&abstained_only=false`) |

</details>

<details>
<summary><strong>Deploy Free to Neon + Render (No Credit Card Required)</strong></summary>

1. **Create a Neon PostgreSQL 16 project** and run [docker/neon-setup.sql](docker/neon-setup.sql) in the SQL Editor (replace `CHANGE_ME_STRONG_PASSWORD` with a random alphanumeric password). Confirm the final query shows both `rolsuper = false` and `rolbypassrls = false`.
2. **Create tables and load the demo corpus once from your machine** (never commit credentials):
   ```bash
   export SCOPERAG_ADMIN_DATABASE_URL="postgresql://neondb_owner:<OWNER_PW>@<NEON_HOST>/neondb?sslmode=require"
   export SCOPERAG_DATABASE_URL="postgresql://scoperag_app:<APP_PW>@<NEON_HOST>/neondb?sslmode=require"
   .venv/bin/alembic upgrade head
   .venv/bin/python -m scoperag.demo.seed
   ```
3. **Deploy on Render using [render.yaml](render.yaml)** (**New → Blueprint** → select your repo), then fill in the 3 secret variables in the Render dashboard:
   - `SCOPERAG_DATABASE_URL` (the restricted `scoperag_app` URL — never `neondb_owner`)
   - `SCOPERAG_JWT_SECRET` (e.g. `openssl rand -hex 32`)
   - `SCOPERAG_LLM_API_KEY` (optional free Gemini AI Studio key; or change `SCOPERAG_LLM_PROVIDER` to `extractive`)
4. Confirm `https://<your-service>.onrender.com/health` returns `"status": "ok"` and `"rls_enforced": true`.

</details>

<details>
<summary><strong>Local Development &amp; Quality Gates</strong></summary>

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests benchmarks
ruff format --check src tests benchmarks
mypy --strict src tests benchmarks
HF_HUB_OFFLINE=1 pytest -v --cov=scoperag --cov-fail-under=85
```

</details>

---

## How It Works (Architecture)

```mermaid
flowchart LR
    UI["Split-Pane Web UI"] --> API["FastAPI API (Auth, Rate Limit, Quota)"]
    API --> EMB["Local ONNX Embedder (384-d)"]
    API -->|"Scoped RLS session"| PG["PostgreSQL 16 + pgvector"]
    subgraph PG
        DOCS["documents (v1 -> v2)"]
        CHUNKS["chunks (Vector + Text Search)"]
        LOGS["query_logs"]
    end
    PG --> RRF["Hybrid Rank Fusion"]
    RRF --> RR["Local ONNX Reranker"]
    RR --> GATE["Confidence Gate"]
    GATE --> GEN["Gemini / OpenAI-Compat / Extractive"]
```

For deep engineering details (RLS policy SQL, partial HNSW indexes, iterative scans, CSP/Trusted Types headers, and evaluation contracts), see [ARCHITECTURE.md](ARCHITECTURE.md) and [ROADMAP.md](ROADMAP.md).

## License

MIT — see [LICENSE](LICENSE).
