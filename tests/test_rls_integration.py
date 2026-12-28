"""Live PostgreSQL 16 + pgvector Row-Level Security integration tests.

Runs automatically in GitHub Actions CI and locally whenever
SCOPERAG_TEST_DATABASE_URL is set. Skips cleanly otherwise.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from scoperag.constants import EMBEDDING_DIM, AccessLevel
from scoperag.db.models import Chunk, Document, QueryLog
from scoperag.db.session import create_session_factory, rls_session
from scoperag.schemas import Principal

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
