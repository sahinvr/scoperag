"""Unit tests verifying ORM metadata, Alembic RLS SQL, rls_session, and /health."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError

from scoperag import __version__
from scoperag.api.app import create_app, probe_database_health
from scoperag.config import Settings
from scoperag.constants import EMBEDDING_DIM, RLS_PROTECTED_TABLES, AccessLevel
from scoperag.db.models import Base
from scoperag.db.session import rls_session
from scoperag.schemas import Principal

REPO_ROOT = Path(__file__).resolve().parents[1]
MIGRATION_FILE = REPO_ROOT / "alembic" / "versions" / "0001_initial_schema_and_rls.py"


class _FakeScalarResult:
    def __init__(self, value: Any) -> None:
        self._value = value

    def scalar_one_or_none(self) -> Any:
        return self._value

    def scalars(self) -> _FakeScalarResult:
        return self

    def all(self) -> list[Any]:
        return list(self._value) if isinstance(self._value, (list, tuple)) else [self._value]


class _FakeSession:
    def __init__(
        self,
        *,
        fail_iterative_scan: bool = False,
        responses: list[Any] | None = None,
        fail_execute: Exception | None = None,
    ) -> None:
        self.calls: list[tuple[str, dict[str, Any] | None]] = []
        self.fail_iterative_scan = fail_iterative_scan
        self._responses = list(responses or [])
        self._fail_execute = fail_execute

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        sql_text = str(statement)
        self.calls.append((sql_text, params))
        if self._fail_execute is not None:
            raise self._fail_execute
        if self.fail_iterative_scan and "hnsw.iterative_scan" in sql_text:
            raise OperationalError("SET LOCAL", {}, Exception("unrecognized parameter"))
        if self._responses:
            return _FakeScalarResult(self._responses.pop(0))
        return _FakeScalarResult(None)

    @asynccontextmanager
    async def begin(self) -> AsyncIterator[None]:
        yield

    @asynccontextmanager
    async def begin_nested(self) -> AsyncIterator[None]:
        yield


def _make_session_factory(fake: _FakeSession) -> Any:
    @asynccontextmanager
    async def _factory() -> AsyncIterator[_FakeSession]:
        yield fake

    return _factory


def test_orm_metadata_contracts() -> None:
    assert set(RLS_PROTECTED_TABLES).issubset(Base.metadata.tables.keys())

    docs = Base.metadata.tables["documents"]
    chunks = Base.metadata.tables["chunks"]

    doc_index_names = {idx.name for idx in docs.indexes}
    assert "uq_documents_one_active_version" in doc_index_names

    active_idx = next(idx for idx in docs.indexes if idx.name == "uq_documents_one_active_version")
    assert active_idx.unique is True
    assert "status = 'active'" in str(active_idx.dialect_options["postgresql"]["where"])

    assert getattr(chunks.c.embedding.type, "dim", None) == EMBEDDING_DIM
    assert chunks.c.tsv.computed is not None
    assert chunks.c.tsv.computed.persisted is True

    chunk_indexes = {str(idx.name): idx for idx in chunks.indexes}
    assert "ix_chunks_tsv_gin" in chunk_indexes
    assert chunk_indexes["ix_chunks_tsv_gin"].dialect_options["postgresql"]["using"] == "gin"

    hnsw_idx = chunk_indexes["ix_chunks_embedding_hnsw_active"]
    assert hnsw_idx.dialect_options["postgresql"]["using"] == "hnsw"
    assert "is_active = true" in str(hnsw_idx.dialect_options["postgresql"]["where"])


def test_migration_enforces_force_rls_using_and_with_check() -> None:
    sql_source = MIGRATION_FILE.read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql_source
    assert '_RLS_TABLES = ("documents", "chunks", "query_logs")' in sql_source
    assert "ENABLE ROW LEVEL SECURITY" in sql_source
    assert "FORCE ROW LEVEL SECURITY" in sql_source
    assert "USING (" in sql_source
    assert "WITH CHECK (" in sql_source
    assert "NULLIF(current_setting('app.current_tenant', true), '')" in sql_source
    assert "current_setting('app.current_roles', true)" in sql_source
    assert "hnsw" in sql_source
    assert "is_active = true" in sql_source


async def test_rls_session_sets_transaction_local_config_and_iterative_scan() -> None:
    fake = _FakeSession()
    principal = Principal(sub="eng-1", tenant_id="acme", role=AccessLevel.ENGINEERING)

    async with rls_session(_make_session_factory(fake), principal, iterative_scan="relaxed_order"):
        pass

    assert len(fake.calls) == 3
    assert "set_config('app.current_tenant', :tenant, true)" in fake.calls[0][0]
    assert fake.calls[0][1] == {"tenant": "acme"}
    assert "set_config('app.current_roles', :roles, true)" in fake.calls[1][0]
    assert fake.calls[1][1] == {"roles": "public,engineering"}
    assert "SET LOCAL hnsw.iterative_scan = 'relaxed_order'" in fake.calls[2][0]


async def test_rls_session_handles_older_pgvector_gracefully() -> None:
    fake = _FakeSession(fail_iterative_scan=True)
    principal = Principal(sub="pub-1", tenant_id="acme", role=AccessLevel.PUBLIC)

    async with rls_session(_make_session_factory(fake), principal, iterative_scan="relaxed_order"):
        assert fake.calls[0][1] == {"tenant": "acme"}


async def test_rls_session_skips_iterative_scan_when_off() -> None:
    fake = _FakeSession()
    principal = Principal(sub="adm-1", tenant_id="acme", role=AccessLevel.ADMIN)

    async with rls_session(_make_session_factory(fake), principal, iterative_scan="off"):
        pass

    assert len(fake.calls) == 2


async def test_rls_session_rejects_invalid_iterative_scan_mode() -> None:
    fake = _FakeSession()
    principal = Principal(sub="pub-1", tenant_id="acme", role=AccessLevel.PUBLIC)

    with pytest.raises(ValueError, match="Invalid iterative_scan"):
        async with rls_session(
            _make_session_factory(fake),
            principal,
            iterative_scan="relaxed_order; DROP TABLE documents;--",
        ):
            pass


async def test_probe_database_health_states() -> None:
    ok_fake = _FakeSession(responses=[1, "0.8.0", False, list(RLS_PROTECTED_TABLES)])
    ok = await probe_database_health(_make_session_factory(ok_fake), "0.1.4")
    assert ok.status == "ok"
    assert ok.rls_enforced is True
    assert ok.pgvector_version == "0.8.0"
    assert ok.app_role_bypassrls is False
    assert ok.detail is None

    no_vec = await probe_database_health(
        _make_session_factory(_FakeSession(responses=[1, None, False, list(RLS_PROTECTED_TABLES)])),
        "0.1.4",
    )
    assert no_vec.status == "degraded"
    assert no_vec.detail == "pgvector extension not installed"

    bypass = await probe_database_health(
        _make_session_factory(
            _FakeSession(responses=[1, "0.8.0", True, list(RLS_PROTECTED_TABLES)])
        ),
        "0.1.4",
    )
    assert bypass.status == "degraded"
    assert bypass.rls_enforced is False
    assert "BYPASSRLS" in (bypass.detail or "")

    missing_tbl = await probe_database_health(
        _make_session_factory(_FakeSession(responses=[1, "0.8.0", False, ["documents"]])),
        "0.1.4",
    )
    assert missing_tbl.status == "degraded"
    assert "chunks" in (missing_tbl.detail or "")

    down = await probe_database_health(
        _make_session_factory(
            _FakeSession(fail_execute=OperationalError("SELECT 1", {}, Exception("conn refused")))
        ),
        "0.1.4",
    )
    assert down.status == "degraded"
    assert down.db_connected is False


async def test_health_endpoint_via_http() -> None:
    app = create_app(Settings())
    app.state.session_factory = _make_session_factory(
        _FakeSession(responses=[1, "0.8.0", False, list(RLS_PROTECTED_TABLES)])
    )
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["version"] == __version__
    assert payload["rls_enforced"] is True
    await app.state.engine.dispose()
