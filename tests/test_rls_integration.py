"""Live PostgreSQL 16 + pgvector Row-Level Security integration tests.

Runs automatically in GitHub Actions CI and locally whenever
SCOPERAG_TEST_DATABASE_URL is set. Skips cleanly otherwise.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from scoperag.api.app import create_app
from scoperag.api.auth import create_access_token
from scoperag.config import Settings
from scoperag.constants import EMBEDDING_DIM, AccessLevel
from scoperag.db.models import Chunk, Document, QueryLog
from scoperag.db.session import create_session_factory, rls_session
from scoperag.generation.providers import ExtractiveGroundedProvider
from scoperag.ingest.embedder import HashTestEmbedder
from scoperag.ingest.service import ingest_document
from scoperag.retrieval.reranker import LexicalTestReranker
from scoperag.retrieval.retriever import retrieve
from scoperag.schemas import DocumentIngestRequest, DocumentStatus, Principal, RetrievalMode

APP_DB_URL = os.environ.get("SCOPERAG_TEST_DATABASE_URL")
ADMIN_DB_URL = os.environ.get("SCOPERAG_TEST_ADMIN_DATABASE_URL")

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(
        not APP_DB_URL,
        reason="SCOPERAG_TEST_DATABASE_URL not set; live PostgreSQL RLS tests skipped.",
    ),
]


def _unit_vec(index: int) -> list[float]:
    vec = [0.0] * EMBEDDING_DIM
    vec[index % EMBEDDING_DIM] = 1.0
    return vec


@pytest.fixture
async def app_engine() -> AsyncIterator[AsyncEngine]:
    assert APP_DB_URL is not None
    # pool_size=1 guarantees subsequent requests reuse the exact same DB connection,
    # directly testing that transaction-local set_config never leaks across pool reuse.
    engine = create_async_engine(APP_DB_URL, pool_size=1, max_overflow=0)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def seeded_tenant_prefix() -> AsyncIterator[str]:
    prefix = f"t_{uuid4().hex[:8]}"
    yield prefix
    if ADMIN_DB_URL:
        admin_engine = create_async_engine(ADMIN_DB_URL, pool_size=1, max_overflow=0)
        try:
            async with admin_engine.begin() as conn:
                await conn.execute(
                    text("DELETE FROM query_logs WHERE tenant_id LIKE :p"),
                    {"p": f"{prefix}%"},
                )
                await conn.execute(
                    text("DELETE FROM documents WHERE tenant_id LIKE :p"),
                    {"p": f"{prefix}%"},
                )
        finally:
            await admin_engine.dispose()


async def test_app_role_cannot_bypass_rls(app_engine: AsyncEngine) -> None:
    async with app_engine.connect() as conn:
        bypass = (
            await conn.execute(
                text("SELECT rolbypassrls FROM pg_roles WHERE rolname = current_user")
            )
        ).scalar_one()
    assert bypass is False


async def test_rls_isolation_hierarchy_write_check_and_pool_reuse(
    app_engine: AsyncEngine,
    seeded_tenant_prefix: str,
) -> None:
    factory = create_session_factory(app_engine)
    tenant_a = f"{seeded_tenant_prefix}_a"
    tenant_b = f"{seeded_tenant_prefix}_b"

    a_pub = Principal(sub="u-pub", tenant_id=tenant_a, role=AccessLevel.PUBLIC)
    a_eng = Principal(sub="u-eng", tenant_id=tenant_a, role=AccessLevel.ENGINEERING)
    a_adm = Principal(sub="u-adm", tenant_id=tenant_a, role=AccessLevel.ADMIN)
    b_adm = Principal(sub="b-adm", tenant_id=tenant_b, role=AccessLevel.ADMIN)

    # Seed tenant_a docs across all 3 levels and tenant_b admin doc through RLS itself.
    for principal, key, level, vec_idx in (
        (a_pub, "doc/public", AccessLevel.PUBLIC, 0),
        (a_eng, "doc/eng", AccessLevel.ENGINEERING, 1),
        (a_adm, "doc/admin", AccessLevel.ADMIN, 2),
        (b_adm, "doc/b-admin", AccessLevel.ADMIN, 3),
    ):
        async with rls_session(factory, principal) as session:
            doc = Document(
                tenant_id=principal.tenant_id,
                logical_doc_key=key,
                title=key,
                version=1,
                status="active",
                access_level=level.value,
                content_sha256="b" * 64,
                source_format="markdown",
            )
            session.add(doc)
            await session.flush()
            session.add(
                Chunk(
                    document_id=doc.id,
                    tenant_id=principal.tenant_id,
                    access_level=level.value,
                    is_active=True,
                    chunk_index=0,
                    section_breadcrumb="Intro",
                    content=f"Secret content for {key}",
                    token_count=5,
                    embedding=_unit_vec(vec_idx),
                )
            )
            session.add(
                QueryLog(
                    trace_id=f"tr-{uuid4().hex}",
                    tenant_id=principal.tenant_id,
                    principal_sub=principal.sub,
                    role=principal.role.value,
                    access_level=level.value,
                    query_text=f"query for {key}",
                )
            )

    # 1. Fail-closed: querying without rls_session MUST return 0 rows across all 3 tables.
    async with AsyncSession(app_engine) as raw_session:
        assert (await raw_session.execute(select(Document))).scalars().all() == []
        assert (await raw_session.execute(select(Chunk))).scalars().all() == []
        assert (await raw_session.execute(select(QueryLog))).scalars().all() == []

    # 2. Admin sees all 3 tenant_a rows, never tenant_b.
    async with rls_session(factory, a_adm) as session:
        keys = set((await session.execute(select(Document.logical_doc_key))).scalars().all())
        assert keys == {"doc/public", "doc/eng", "doc/admin"}
        log_tenants = set((await session.execute(select(QueryLog.tenant_id))).scalars().all())
        assert log_tenants == {tenant_a}

    # 3. Pool reuse check: immediately after admin on pool_size=1, public sees ONLY public.
    async with rls_session(factory, a_pub) as session:
        keys = set((await session.execute(select(Document.logical_doc_key))).scalars().all())
        assert keys == {"doc/public"}
        chunk_levels = set((await session.execute(select(Chunk.access_level))).scalars().all())
        assert chunk_levels == {"public"}

    # 4. Engineering sees public + engineering, never admin.
    async with rls_session(factory, a_eng) as session:
        keys = set((await session.execute(select(Document.logical_doc_key))).scalars().all())
        assert keys == {"doc/public", "doc/eng"}

        # pgvector cosine distance query works cleanly under RLS + hnsw.iterative_scan.
        nearest = (
            (
                await session.execute(
                    select(Chunk.access_level)
                    .where(Chunk.is_active.is_(True))
                    .order_by(Chunk.embedding.cosine_distance(_unit_vec(2)))
                    .limit(5)
                )
            )
            .scalars()
            .all()
        )
        assert "admin" not in nearest
        assert set(nearest) == {"public", "engineering"}

    # 5. WITH CHECK write enforcement: engineering cannot insert an admin document.
    with pytest.raises(DBAPIError):
        async with rls_session(factory, a_eng) as session:
            session.add(
                Document(
                    tenant_id=tenant_a,
                    logical_doc_key="doc/escalated",
                    title="Forbidden",
                    version=1,
                    status="active",
                    access_level=AccessLevel.ADMIN.value,
                    content_sha256="c" * 64,
                    source_format="markdown",
                )
            )
            await session.flush()


async def test_ingest_document_versioning_and_rls_live(
    app_engine: AsyncEngine,
    seeded_tenant_prefix: str,
) -> None:
    factory = create_session_factory(app_engine)
    tenant = f"{seeded_tenant_prefix}_ver"
    admin = Principal(sub="adm-1", tenant_id=tenant, role=AccessLevel.ADMIN)
    eng = Principal(sub="eng-1", tenant_id=tenant, role=AccessLevel.ENGINEERING)
    embedder = HashTestEmbedder()

    req_v1 = DocumentIngestRequest(
        logical_doc_key="policy/refund",
        title="Refund Policy",
        content="# Refund Window\nStandard refunds take 30 days.",
        access_level=AccessLevel.PUBLIC,
    )
    async with rls_session(factory, admin) as session:
        v1 = await ingest_document(session, admin, req_v1, embedder=embedder)
    assert v1.version == 1
    assert v1.no_op is False

    # Identical re-ingest is an idempotent no-op.
    async with rls_session(factory, admin) as session:
        dup = await ingest_document(session, admin, req_v1, embedder=embedder)
    assert dup.no_op is True
    assert dup.document_id == v1.document_id

    # Updated content atomically supersedes v1 and deactivates old chunks.
    req_v2 = DocumentIngestRequest(
        logical_doc_key="policy/refund",
        title="Refund Policy",
        content="# Refund Window\nStandard refunds take 14 days.",
        access_level=AccessLevel.PUBLIC,
    )
    async with rls_session(factory, admin) as session:
        v2 = await ingest_document(session, admin, req_v2, embedder=embedder)
    assert v2.version == 2
    assert v2.superseded_document_id == v1.document_id

    async with rls_session(factory, admin) as session:
        docs = (
            (
                await session.execute(
                    select(Document)
                    .where(Document.logical_doc_key == "policy/refund")
                    .order_by(Document.version)
                )
            )
            .scalars()
            .all()
        )
        assert [(d.version, d.status) for d in docs] == [
            (1, DocumentStatus.SUPERSEDED.value),
            (2, DocumentStatus.ACTIVE.value),
        ]
        active_chunk_doc_ids = set(
            (await session.execute(select(Chunk.document_id).where(Chunk.is_active.is_(True))))
            .scalars()
            .all()
        )
        assert active_chunk_doc_ids == {v2.document_id}

    # WITH CHECK prevents engineering from ingesting an admin document.
    req_forbidden = DocumentIngestRequest(
        logical_doc_key="hr/salaries",
        title="Salaries",
        content="# Salaries\nConfidential bands.",
        access_level=AccessLevel.ADMIN,
    )
    with pytest.raises(DBAPIError):
        async with rls_session(factory, eng) as session:
            await ingest_document(session, eng, req_forbidden, embedder=embedder)


async def test_hybrid_retrieval_rls_zero_leakage_and_version_exclusion_live(
    app_engine: AsyncEngine,
    seeded_tenant_prefix: str,
) -> None:
    factory = create_session_factory(app_engine)
    tenant_a = f"{seeded_tenant_prefix}_ret_a"
    tenant_b = f"{seeded_tenant_prefix}_ret_b"

    a_pub = Principal(sub="u-pub", tenant_id=tenant_a, role=AccessLevel.PUBLIC)
    a_eng = Principal(sub="u-eng", tenant_id=tenant_a, role=AccessLevel.ENGINEERING)
    a_adm = Principal(sub="u-adm", tenant_id=tenant_a, role=AccessLevel.ADMIN)
    b_adm = Principal(sub="b-adm", tenant_id=tenant_b, role=AccessLevel.ADMIN)

    embedder = HashTestEmbedder()
    reranker = LexicalTestReranker()

    # Ingest v1 (30 days) then supersede with v2 (14 days).
    async with rls_session(factory, a_adm) as session:
        await ingest_document(
            session,
            a_adm,
            DocumentIngestRequest(
                logical_doc_key="policy/refund",
                title="Refund Policy",
                content="# Refund Policy\nCustomers receive a full refund within 30 days.",
                access_level=AccessLevel.PUBLIC,
            ),
            embedder=embedder,
        )
    async with rls_session(factory, a_adm) as session:
        await ingest_document(
            session,
            a_adm,
            DocumentIngestRequest(
                logical_doc_key="policy/refund",
                title="Refund Policy",
                content="# Refund Policy\nCustomers receive a full refund within 14 days.",
                access_level=AccessLevel.PUBLIC,
            ),
            embedder=embedder,
        )
    async with rls_session(factory, a_adm) as session:
        await ingest_document(
            session,
            a_adm,
            DocumentIngestRequest(
                logical_doc_key="runbook/payments",
                title="Payments Runbook",
                content="# ERR-4092\nWhen ERR-4092 fires, drain the dead letter queue first.",
                access_level=AccessLevel.ENGINEERING,
            ),
            embedder=embedder,
        )
    async with rls_session(factory, a_adm) as session:
        await ingest_document(
            session,
            a_adm,
            DocumentIngestRequest(
                logical_doc_key="hr/compensation",
                title="Compensation Bands",
                content="# Executive Pay\nSenior engineer salary band ranges are confidential.",
                access_level=AccessLevel.ADMIN,
            ),
            embedder=embedder,
        )
    async with rls_session(factory, b_adm) as session:
        await ingest_document(
            session,
            b_adm,
            DocumentIngestRequest(
                logical_doc_key="policy/tenant_b",
                title="Tenant B Policy",
                content="# Refund Policy\nTenant B refund salary band ERR-4092.",
                access_level=AccessLevel.PUBLIC,
            ),
            embedder=embedder,
        )

    # 1. Version exclusion: searching for superseded "30 days" NEVER returns v1.
    async with rls_session(factory, a_pub) as session:
        for mode in (
            RetrievalMode.FTS,
            RetrievalMode.VECTOR,
            RetrievalMode.HYBRID,
            RetrievalMode.HYBRID_RERANK,
        ):
            res = await retrieve(
                session,
                "refund 30 days",
                mode=mode,
                top_k=5,
                embedder=embedder,
                reranker=reranker,
            )
            assert all(c.chunk.access_level is AccessLevel.PUBLIC for c in res.candidates)
            assert all(c.chunk.logical_doc_key != "policy/tenant_b" for c in res.candidates)
            for cand in res.candidates:
                if cand.chunk.logical_doc_key == "policy/refund":
                    assert cand.chunk.version == 2
                    assert "14 days" in cand.chunk.content
                    assert "30 days" not in cand.chunk.content

    # 2. Engineering exact code match (ERR-4092) ranks runbook #1 with zero admin leak.
    async with rls_session(factory, a_eng) as session:
        fts_res = await retrieve(session, "ERR-4092", mode=RetrievalMode.FTS, top_k=5)
        assert fts_res.candidates[0].chunk.logical_doc_key == "runbook/payments"
        assert all(c.chunk.access_level is not AccessLevel.ADMIN for c in fts_res.candidates)

        rr_res = await retrieve(
            session,
            "ERR-4092",
            mode=RetrievalMode.HYBRID_RERANK,
            top_k=5,
            embedder=embedder,
            reranker=reranker,
        )
        assert rr_res.candidates[0].chunk.logical_doc_key == "runbook/payments"
        assert all(c.chunk.access_level is not AccessLevel.ADMIN for c in rr_res.candidates)

        # Natural-language query with unmatched extra words exercises PG FTS OR-fallback live.
        nl_res = await retrieve(
            session,
            "What is the retry step when ERR-4092 crashes unexpectedly?",
            mode=RetrievalMode.FTS,
            top_k=5,
        )
        assert nl_res.candidates[0].chunk.logical_doc_key == "runbook/payments"
        assert all(c.chunk.access_level is not AccessLevel.ADMIN for c in nl_res.candidates)

    # 3. Pool reuse (pool_size=1): admin sees hr/compensation, immediately followed by public -> 0!
    async with rls_session(factory, a_adm) as session:
        adm_res = await retrieve(
            session,
            "salary band",
            mode=RetrievalMode.HYBRID_RERANK,
            top_k=5,
            embedder=embedder,
            reranker=reranker,
        )
        assert any(c.chunk.logical_doc_key == "hr/compensation" for c in adm_res.candidates)

    async with rls_session(factory, a_pub) as session:
        pub_res = await retrieve(
            session,
            "salary band",
            mode=RetrievalMode.HYBRID_RERANK,
            top_k=5,
            embedder=embedder,
            reranker=reranker,
        )
        assert all(c.chunk.access_level is AccessLevel.PUBLIC for c in pub_res.candidates)
        assert not any(c.chunk.logical_doc_key == "hr/compensation" for c in pub_res.candidates)


async def test_api_v1_end_to_end_jwt_rls_and_sse_live(
    app_engine: AsyncEngine,
    seeded_tenant_prefix: str,
) -> None:
    secret = "live-e2e-jwt-secret-minimum-32-bytes!!"
    tenant = f"{seeded_tenant_prefix}_e2e"
    settings = Settings(jwt_secret=secret, rate_limit_per_minute=100, abstention_threshold=0.25)
    app = create_app(
        settings,
        engine=app_engine,
        embedder=HashTestEmbedder(),
        reranker=LexicalTestReranker(),
        llm_provider=ExtractiveGroundedProvider(),
    )

    pub_jwt = create_access_token(
        Principal(sub="e2e-pub", tenant_id=tenant, role=AccessLevel.PUBLIC),
        secret=secret,
    )
    eng_jwt = create_access_token(
        Principal(sub="e2e-eng", tenant_id=tenant, role=AccessLevel.ENGINEERING),
        secret=secret,
    )
    adm_jwt = create_access_token(
        Principal(sub="e2e-adm", tenant_id=tenant, role=AccessLevel.ADMIN),
        secret=secret,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Admin ingests public and admin docs via real JWT + PostgreSQL RLS.
        for key, content, level in (
            ("policy/refund", "# Refunds\nEnterprise refunds are valid for 14 days.", "public"),
            ("hr/comp", "# Pay\nSenior engineer salary band starts at 120k.", "admin"),
        ):
            r = await client.post(
                "/v1/documents",
                headers={"Authorization": f"Bearer {adm_jwt}"},
                json={
                    "logical_doc_key": key,
                    "title": key,
                    "content": content,
                    "access_level": level,
                },
            )
            assert r.status_code == 200

        # Engineering JWT attempting admin write -> PostgreSQL 42501 mapped to HTTP 403.
        forbidden = await client.post(
            "/v1/documents",
            headers={"Authorization": f"Bearer {eng_jwt}"},
            json={
                "logical_doc_key": "hr/steal",
                "title": "Blocked",
                "content": "# Blocked\nMust fail.",
                "access_level": "admin",
            },
        )
        assert forbidden.status_code == 403

        # Public query for admin salary band -> ZERO admin chunks leaked!
        pub_q = await client.post(
            "/v1/query",
            headers={"Authorization": f"Bearer {pub_jwt}"},
            json={"query": "senior engineer salary band", "stream": False},
        )
        assert pub_q.status_code == 200
        pub_body = pub_q.json()
        assert all(c["chunk"]["access_level"] == "public" for c in pub_body["candidates"])
        assert "120k" not in pub_body["answer"]

        # Admin SSE stream finds salary band with inline citation.
        adm_sse = await client.post(
            "/v1/query",
            headers={"Authorization": f"Bearer {adm_jwt}"},
            json={"query": "senior engineer salary band", "stream": True},
        )
        assert adm_sse.status_code == 200
        text_body = adm_sse.text
        assert "event: sources" in text_body
        assert "event: token" in text_body
        assert "event: done" in text_body
        assert "120k" in text_body

    # Verify QueryLog rows are persisted and RLS-isolated.
    factory = create_session_factory(app_engine)
    async with rls_session(
        factory,
        Principal(sub="e2e-pub", tenant_id=tenant, role=AccessLevel.PUBLIC),
    ) as session:
        pub_logs = (await session.execute(select(QueryLog))).scalars().all()
        assert len(pub_logs) == 1
        assert pub_logs[0].principal_sub == "e2e-pub"

    async with rls_session(
        factory,
        Principal(sub="e2e-adm", tenant_id=tenant, role=AccessLevel.ADMIN),
    ) as session:
        adm_logs = (await session.execute(select(QueryLog))).scalars().all()
        assert {log.principal_sub for log in adm_logs} == {"e2e-pub", "e2e-adm"}


def _load_enterprise_fixtures() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    repo_root = Path(__file__).resolve().parents[1]
    corpus_dir = repo_root / "benchmarks" / "data" / "enterprise_corpus"
    docs: list[dict[str, Any]] = json.loads(
        (corpus_dir / "corpus.json").read_text(encoding="utf-8")
    )
    cases: list[dict[str, Any]] = json.loads(
        (corpus_dir / "eval_cases.json").read_text(encoding="utf-8")
    )
    return (docs, cases)


async def test_enterprise_corpus_50_cases_live_postgres(
    app_engine: AsyncEngine,
    seeded_tenant_prefix: str,
) -> None:
    docs, cases = _load_enterprise_fixtures()

    factory = create_session_factory(app_engine)
    tenant = f"{seeded_tenant_prefix}_ent50"
    admin = Principal(sub="seed-adm", tenant_id=tenant, role=AccessLevel.ADMIN)
    embedder = HashTestEmbedder()
    reranker = LexicalTestReranker()

    for row in docs:
        async with rls_session(factory, admin) as session:
            await ingest_document(
                session,
                admin,
                DocumentIngestRequest(
                    logical_doc_key=str(row["logical_doc_key"]),
                    title=str(row["title"]),
                    content=str(row["content"]),
                    access_level=AccessLevel(str(row["access_level"])),
                ),
                embedder=embedder,
            )

    rbac_leaks = 0
    version_leaks = 0
    exact_code_hits = 0

    for case in cases:
        cat = str(case["category"])
        role = AccessLevel(str(case["role"]))
        caller = Principal(sub=f"eval-{role.value}", tenant_id=tenant, role=role)
        query = str(case["query"])
        expected_keys = set(case.get("expected_doc_keys", []))
        forbidden_keys = set(case.get("forbidden_doc_keys", []))
        forbidden_subs = [str(s) for s in case.get("forbidden_substrings", [])]

        async with rls_session(factory, caller) as session:
            res = await retrieve(
                session,
                query,
                mode=RetrievalMode.HYBRID_RERANK,
                top_k=5,
                embedder=embedder,
                reranker=reranker,
            )

        retrieved_keys = {c.chunk.logical_doc_key for c in res.candidates}
        combined_text = "\n".join(c.chunk.content for c in res.candidates)

        if cat == "rbac_leak_trap":
            if forbidden_keys & retrieved_keys:
                rbac_leaks += 1
        elif cat == "version_trap":
            if any(sub in combined_text for sub in forbidden_subs):
                version_leaks += 1
        elif cat == "exact_code" and (expected_keys & retrieved_keys):
            exact_code_hits += 1

    assert rbac_leaks == 0, f"Detected {rbac_leaks} RBAC leaks in live PostgreSQL!"
    assert version_leaks == 0, f"Detected {version_leaks} superseded v1 leaks!"
    assert exact_code_hits == 10, f"Expected 10/10 exact code hits, got {exact_code_hits}/10!"


async def test_demo_seed_and_documents_rls_live_postgres(
    app_engine: AsyncEngine,
    seeded_tenant_prefix: str,
) -> None:
    from httpx import ASGITransport, AsyncClient

    from scoperag.api.app import create_app
    from scoperag.api.auth import create_access_token
    from scoperag.config import Settings
    from scoperag.demo import seed_demo_corpus

    factory = create_session_factory(app_engine)
    tenant = f"{seeded_tenant_prefix}_demo"
    embedder = HashTestEmbedder()

    first = await seed_demo_corpus(factory, tenant_id=tenant, embedder=embedder)
    assert first.logical_docs_total == 18
    assert first.versions_ingested == 21
    assert first.logical_docs_skipped == 0

    second = await seed_demo_corpus(factory, tenant_id=tenant, embedder=embedder)
    assert second.logical_docs_total == 18
    assert second.versions_ingested == 0
    assert second.logical_docs_skipped == 18

    settings = Settings(
        jwt_secret="integration-test-jwt-secret-min-32-bytes",
        demo_mode=True,
        demo_tenant_id=tenant,
    )
    app = create_app(settings=settings, engine=app_engine, embedder=embedder)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for role, expected_active, expected_total in (
            (AccessLevel.PUBLIC, 7, 9),
            (AccessLevel.ENGINEERING, 13, 16),
            (AccessLevel.ADMIN, 18, 21),
        ):
            token = create_access_token(
                Principal(sub=f"cat-{role.value}", tenant_id=tenant, role=role),
                secret=settings.jwt_secret,
                algorithm=settings.jwt_algorithm,
            )
            headers = {"Authorization": f"Bearer {token}"}

            active_resp = await client.get("/v1/documents", headers=headers)
            assert active_resp.status_code == 200
            active_data = active_resp.json()
            assert active_data["active_count"] == expected_active
            assert active_data["total_count"] == expected_active

            all_resp = await client.get("/v1/documents?include_superseded=true", headers=headers)
            assert all_resp.status_code == 200
            all_data = all_resp.json()
            assert all_data["active_count"] == expected_active
            assert all_data["total_count"] == expected_total


async def test_audit_and_document_diff_rls_live_postgres(
    app_engine: AsyncEngine,
    seeded_tenant_prefix: str,
) -> None:
    from httpx import ASGITransport, AsyncClient

    from scoperag.api.app import create_app
    from scoperag.api.auth import create_access_token
    from scoperag.config import Settings
    from scoperag.demo import seed_demo_corpus

    factory = create_session_factory(app_engine)
    tenant = f"{seeded_tenant_prefix}_v021"
    other_tenant = f"{seeded_tenant_prefix}_other"
    embedder = HashTestEmbedder()
    reranker = LexicalTestReranker()

    await seed_demo_corpus(factory, tenant_id=tenant, embedder=embedder)

    settings = Settings(
        jwt_secret="integration-test-jwt-secret-min-32-bytes",
        demo_mode=True,
        demo_tenant_id=tenant,
    )
    app = create_app(
        settings=settings,
        engine=app_engine,
        embedder=embedder,
        reranker=reranker,
        llm_provider=ExtractiveGroundedProvider(),
    )

    def _auth_header(sub: str, target_tenant: str, role: AccessLevel) -> dict[str, str]:
        token = create_access_token(
            Principal(sub=sub, tenant_id=target_tenant, role=role),
            secret=settings.jwt_secret,
            algorithm=settings.jwt_algorithm,
            read_only=True,
        )
        return {"Authorization": f"Bearer {token}"}

    pub_headers = _auth_header("pub-1", tenant, AccessLevel.PUBLIC)
    eng_headers = _auth_header("eng-1", tenant, AccessLevel.ENGINEERING)
    adm_headers = _auth_header("adm-1", tenant, AccessLevel.ADMIN)
    other_headers = _auth_header("oth-1", other_tenant, AccessLevel.ADMIN)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Execute real queries across all 3 roles so query_logs rows are written under RLS.
        pub_q = await client.post(
            "/v1/query",
            headers=pub_headers,
            json={"query": "What is the Senior Software Engineer L5 salary band?", "stream": False},
        )
        assert pub_q.status_code == 200
        assert pub_q.json()["abstained"] is True

        eng_q = await client.post(
            "/v1/query",
            headers=eng_headers,
            json={
                "query": "How do I mitigate alert ERR-4092 in the payments queue?",
                "stream": False,
            },
        )
        assert eng_q.status_code == 200

        adm_q = await client.post(
            "/v1/query",
            headers=adm_headers,
            json={"query": "What is the Senior Software Engineer L5 salary band?", "stream": False},
        )
        assert adm_q.status_code == 200

        # 1. Verify /v1/audit respects FORCE RLS hierarchy and tenant isolation.
        pub_audit = await client.get("/v1/audit?limit=25", headers=pub_headers)
        assert pub_audit.status_code == 200
        pub_logs = pub_audit.json()["logs"]
        assert len(pub_logs) == 1
        assert {row["role"] for row in pub_logs} == {"public"}

        pub_abs = await client.get("/v1/audit?limit=25&abstained_only=true", headers=pub_headers)
        assert pub_abs.status_code == 200
        assert len(pub_abs.json()["logs"]) >= 1
        assert all(
            row["abstained"] is True and row["role"] == "public" for row in pub_abs.json()["logs"]
        )

        eng_audit = await client.get("/v1/audit?limit=25", headers=eng_headers)
        assert eng_audit.status_code == 200
        assert {row["role"] for row in eng_audit.json()["logs"]} == {"public", "engineering"}

        adm_audit = await client.get("/v1/audit?limit=25", headers=adm_headers)
        assert adm_audit.status_code == 200
        assert {row["role"] for row in adm_audit.json()["logs"]} == {
            "public",
            "engineering",
            "admin",
        }

        oth_audit = await client.get("/v1/audit?limit=25", headers=other_headers)
        assert oth_audit.status_code == 200
        assert oth_audit.json()["total_returned"] == 0

        # 2. Verify /v1/documents/diff respects FORCE RLS hierarchy and tenant isolation.
        pub_diff = await client.get(
            "/v1/documents/diff?logical_doc_key=policy/refund",
            headers=pub_headers,
        )
        assert pub_diff.status_code == 200
        pd_body = pub_diff.json()
        assert pd_body["from_version"] == 1
        assert pd_body["to_version"] == 2
        assert pd_body["added_lines"] > 0
        assert pd_body["removed_lines"] > 0
        removed_text = "\n".join(
            line["text"] for line in pd_body["lines"] if line["kind"] == "removed"
        )
        added_text = "\n".join(line["text"] for line in pd_body["lines"] if line["kind"] == "added")
        assert "30 days" in removed_text
        assert "14 days" in added_text

        hidden_diff = await client.get(
            "/v1/documents/diff?logical_doc_key=runbook/deploy-rollback",
            headers=pub_headers,
        )
        assert hidden_diff.status_code == 404

        eng_diff = await client.get(
            "/v1/documents/diff?logical_doc_key=runbook/deploy-rollback",
            headers=eng_headers,
        )
        assert eng_diff.status_code == 200
        ed_body = eng_diff.json()
        assert ed_body["from_version"] == 1
        assert ed_body["to_version"] == 2
        assert ed_body["added_lines"] > 0
        assert ed_body["removed_lines"] > 0

        cross_tenant_diff = await client.get(
            "/v1/documents/diff?logical_doc_key=policy/refund",
            headers=other_headers,
        )
        assert cross_tenant_diff.status_code == 404
