"""FastAPI /v1/* HTTP tests covering JWT auth, demo tokens, RBAC, 413, 429, and SSE."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import DBAPIError

from scoperag.api import routes as routes_mod
from scoperag.api.app import create_app
from scoperag.api.auth import create_access_token
from scoperag.config import Settings
from scoperag.constants import AccessLevel
from scoperag.generation import service as gen_svc
from scoperag.generation.providers import ExtractiveGroundedProvider
from scoperag.ingest.embedder import HashTestEmbedder
from scoperag.retrieval.reranker import LexicalTestReranker
from scoperag.schemas import (
    ChunkRecord,
    DocumentIngestResponse,
    DocumentStatus,
    Principal,
    RetrievalCandidate,
    RetrievalMode,
    RetrievalResult,
    StageLatenciesMs,
)

_SECRET = "api-test-secret-with-at-least-32-chars!"


def _make_fake_session_factory() -> Any:
    class _Sess:
        def add(self, _obj: Any) -> None:
            return None

        async def execute(self, *_args: Any, **_kwargs: Any) -> Any:
            return None

        @asynccontextmanager
        async def begin(self) -> AsyncIterator[None]:
            yield

        @asynccontextmanager
        async def begin_nested(self) -> AsyncIterator[None]:
            yield

    @asynccontextmanager
    async def _factory() -> AsyncIterator[_Sess]:
        yield _Sess()

    return _factory


def _build_test_app(**overrides: Any) -> Any:
    settings = Settings(jwt_secret=_SECRET, **overrides)
    app = create_app(
        settings,
        embedder=HashTestEmbedder(),
        reranker=LexicalTestReranker(),
        llm_provider=ExtractiveGroundedProvider(),
    )
    app.state.session_factory = _make_fake_session_factory()
    return app


async def test_demo_tokens_disabled_by_default_and_read_only_when_enabled() -> None:
    app_off = _build_test_app(demo_mode=False)
    async with AsyncClient(transport=ASGITransport(app=app_off), base_url="http://test") as client:
        assert (await client.post("/v1/demo/tokens")).status_code == 404
    await app_off.state.engine.dispose()

    app_on = _build_test_app(demo_mode=True, demo_read_only=True)
    async with AsyncClient(transport=ASGITransport(app=app_on), base_url="http://test") as client:
        resp = await client.post("/v1/demo/tokens")
        assert resp.status_code == 200
        body = resp.json()
        assert body["read_only"] is True
        assert [t["role"] for t in body["tokens"]] == ["public", "engineering", "admin"]

        # Read-only demo token MUST be rejected on document write (403).
        admin_demo_jwt = body["tokens"][2]["token"]
        write_resp = await client.post(
            "/v1/documents",
            headers={"Authorization": f"Bearer {admin_demo_jwt}"},
            json={
                "logical_doc_key": "doc/1",
                "title": "Doc 1",
                "content": "Forbidden write",
                "access_level": "public",
            },
        )
        assert write_resp.status_code == 403
    await app_on.state.engine.dispose()


async def test_auth_401_413_429_and_rls_403_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _build_test_app(max_ingest_bytes=1024, rate_limit_per_minute=2)
    writer = Principal(sub="eng-1", tenant_id="acme", role=AccessLevel.ENGINEERING)
    token = create_access_token(writer, secret=_SECRET, read_only=False)
    headers = {"Authorization": f"Bearer {token}"}

    class _FakePgPrivError(Exception):
        sqlstate = "42501"

    async def _raise_rls(*_args: Any, **_kwargs: Any) -> DocumentIngestResponse:
        raise DBAPIError("INSERT", {}, _FakePgPrivError("new row violates RLS"))

    monkeypatch.setattr(routes_mod, "ingest_document", _raise_rls)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 1. Missing JWT -> 401
        assert (await client.post("/v1/query", json={"query": "hi"})).status_code == 401

        # 2. Oversized JSON payload -> 413 (consumes rate limit hit #1)
        big = await client.post(
            "/v1/documents",
            headers=headers,
            json={"logical_doc_key": "d/1", "title": "Big", "content": "x" * 2048},
        )
        assert big.status_code == 413

        # 3. RLS WITH CHECK violation -> 403 (consumes rate limit hit #2)
        rls_err = await client.post(
            "/v1/documents",
            headers=headers,
            json={
                "logical_doc_key": "hr/sal",
                "title": "Sal",
                "content": "Secret",
                "access_level": "admin",
            },
        )
        assert rls_err.status_code == 403

        # 4. Third request within 60s -> 429 with Retry-After header
        limited = await client.post("/v1/query", headers=headers, json={"query": "hi"})
        assert limited.status_code == 429
        assert "retry-after" in limited.headers
    await app.state.engine.dispose()


async def test_upload_and_query_json_and_sse(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _build_test_app()
    user = Principal(sub="adm-1", tenant_id="acme", role=AccessLevel.ADMIN)
    token = create_access_token(user, secret=_SECRET, read_only=False)
    headers = {"Authorization": f"Bearer {token}"}

    async def _fake_ingest(*_args: Any, **_kwargs: Any) -> DocumentIngestResponse:
        return DocumentIngestResponse(
            document_id=uuid4(),
            logical_doc_key="policy/refund",
            version=1,
            status=DocumentStatus.ACTIVE,
            access_level=AccessLevel.PUBLIC,
            content_sha256="a" * 64,
            chunks_created=1,
        )

    fake_cand = RetrievalCandidate(
        chunk=ChunkRecord(
            id=uuid4(),
            document_id=uuid4(),
            logical_doc_key="policy/refund",
            title="Refund Policy",
            version=1,
            access_level=AccessLevel.PUBLIC,
            chunk_index=0,
            section_breadcrumb="Refunds",
            page_num=1,
            content="Refunds are valid for 14 days.",
            token_count=8,
        ),
        rrf_score=0.032,
        rerank_logit=2.0,
        rerank_prob=0.88,
        final_rank=1,
    )

    async def _fake_retrieve(*_args: Any, **_kwargs: Any) -> RetrievalResult:
        return RetrievalResult(
            query="refund window",
            mode=RetrievalMode.HYBRID_RERANK,
            candidates=[fake_cand],
            latencies_ms=StageLatenciesMs(embed_ms=1.0, search_ms=2.0, rerank_ms=3.0, total_ms=6.0),
            fts_hits=1,
            vector_hits=1,
            fused_candidates=1,
            reranked_candidates=1,
        )

    monkeypatch.setattr(routes_mod, "ingest_document", _fake_ingest)
    monkeypatch.setattr(gen_svc, "retrieve", _fake_retrieve)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        up = await client.post(
            "/v1/documents/upload",
            headers=headers,
            files={"file": ("refund.md", b"# Refund\n14 days.", "text/markdown")},
            data={
                "logical_doc_key": "policy/refund",
                "title": "Refund Policy",
                "access_level": "public",
            },
        )
        assert up.status_code == 200
        assert up.json()["version"] == 1

        q_json = await client.post(
            "/v1/query",
            headers=headers,
            json={"query": "refund window", "stream": False},
        )
        assert q_json.status_code == 200
        assert q_json.json()["abstained"] is False
        assert "14 days" in q_json.json()["answer"]

        q_sse = await client.post(
            "/v1/query",
            headers=headers,
            json={"query": "refund window", "stream": True},
        )
        assert q_sse.status_code == 200
        assert q_sse.headers["content-type"].startswith("text/event-stream")
        body = q_sse.text
        assert "event: sources" in body
        assert "event: token" in body
        assert "event: done" in body
        assert body.index("event: sources") < body.index("event: token") < body.index("event: done")
    await app.state.engine.dispose()


async def test_audit_endpoint_auth_and_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _build_test_app()
    user = Principal(sub="adm-1", tenant_id="acme", role=AccessLevel.ADMIN)
    token = create_access_token(user, secret=_SECRET, read_only=True)
    headers = {"Authorization": f"Bearer {token}"}

    now = datetime.now(UTC)
    row_answered = SimpleNamespace(
        trace_id="tr_1",
        principal_sub="adm-1",
        role=AccessLevel.ADMIN.value,
        access_level=AccessLevel.ADMIN.value,
        query_text="What is the L5 band?",
        abstained=False,
        top_rerank_prob=0.98,
        latencies_json={
            "embed_ms": 4.0,
            "search_ms": 6.0,
            "rerank_ms": 18.0,
            "llm_ms": 120.0,
            "total_ms": 148.0,
        },
        token_usage_json={"input_tokens": 110, "output_tokens": 14},
        created_at=now,
    )
    row_abstained = SimpleNamespace(
        trace_id="tr_2",
        principal_sub="pub-1",
        role=AccessLevel.PUBLIC.value,
        access_level=AccessLevel.PUBLIC.value,
        query_text="What is the L5 band?",
        abstained=True,
        top_rerank_prob=0.01,
        latencies_json="malformed",
        token_usage_json={"input_tokens": True, "output_tokens": 0},
        created_at=now,
    )

    class _FakeScalarResult:
        def __init__(self, rows: list[Any]) -> None:
            self._rows = rows

        def scalars(self) -> _FakeScalarResult:
            return self

        def all(self) -> list[Any]:
            return self._rows

    @asynccontextmanager
    async def _fake_rls(_factory: Any, _principal: Principal, **_kw: Any) -> AsyncIterator[Any]:
        class _Sess:
            async def execute(self, stmt: Any, _params: Any = None) -> _FakeScalarResult:
                sql_str = str(stmt)
                if "abstained IS true" in sql_str:
                    return _FakeScalarResult([row_abstained])
                return _FakeScalarResult([row_answered, row_abstained])

        yield _Sess()

    monkeypatch.setattr(routes_mod, "rls_session", _fake_rls)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/v1/audit")).status_code == 401

        resp = await client.get("/v1/audit?limit=10", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_returned"] == 2
        assert body["abstained_count"] == 1
        assert body["logs"][0]["trace_id"] == "tr_1"
        assert body["logs"][0]["token_usage"] == {"input_tokens": 110, "output_tokens": 14}
        assert body["logs"][1]["latencies_ms"]["total_ms"] == 0.0
        assert body["logs"][1]["token_usage"] == {"output_tokens": 0}

        filtered = await client.get("/v1/audit?abstained_only=true", headers=headers)
        assert filtered.status_code == 200
        fbody = filtered.json()
        assert fbody["total_returned"] == 1
        assert fbody["abstained_count"] == 1
        assert fbody["logs"][0]["trace_id"] == "tr_2"

    await app.state.engine.dispose()


async def test_document_diff_endpoint_auth_v1_v2_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_test_app()
    user = Principal(sub="pub-1", tenant_id="acme", role=AccessLevel.PUBLIC)
    token = create_access_token(user, secret=_SECRET, read_only=True)
    headers = {"Authorization": f"Bearer {token}"}

    v1_id = uuid4()
    v2_id = uuid4()
    doc_v1 = SimpleNamespace(
        id=v1_id,
        logical_doc_key="policy/refund",
        title="Refund Policy",
        version=1,
        status=DocumentStatus.SUPERSEDED.value,
        access_level=AccessLevel.PUBLIC.value,
    )
    doc_v2 = SimpleNamespace(
        id=v2_id,
        logical_doc_key="policy/refund",
        title="Refund Policy",
        version=2,
        status=DocumentStatus.ACTIVE.value,
        access_level=AccessLevel.PUBLIC.value,
    )
    chunk_v1 = SimpleNamespace(
        document_id=v1_id,
        chunk_index=0,
        section_breadcrumb="Refund Policy > Window",
        content="Standard refunds are valid for 30 days.\nContact billing@novacloud.example.",
    )
    chunk_v2 = SimpleNamespace(
        document_id=v2_id,
        chunk_index=0,
        section_breadcrumb="Refund Policy > Window",
        content=(
            "Standard refunds are valid for 14 days.\n"
            "Contact billing@novacloud.example.\n"
            "Processing takes 5 business days."
        ),
    )

    class _FakeScalarResult:
        def __init__(self, rows: list[Any]) -> None:
            self._rows = rows

        def scalars(self) -> _FakeScalarResult:
            return self

        def all(self) -> list[Any]:
            return self._rows

    current_docs: list[Any] = [doc_v1, doc_v2]

    @asynccontextmanager
    async def _fake_rls(_factory: Any, _principal: Principal, **_kw: Any) -> AsyncIterator[Any]:
        class _Sess:
            async def execute(self, stmt: Any, _params: Any = None) -> _FakeScalarResult:
                if "FROM chunks" in str(stmt):
                    return _FakeScalarResult([chunk_v1, chunk_v2])
                return _FakeScalarResult(current_docs)

        yield _Sess()

    monkeypatch.setattr(routes_mod, "rls_session", _fake_rls)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (
            await client.get("/v1/documents/diff?logical_doc_key=policy/refund")
        ).status_code == 401

        resp = await client.get(
            "/v1/documents/diff?logical_doc_key=policy/refund",
            headers=headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["from_version"] == 1
        assert body["to_version"] == 2
        assert body["added_lines"] == 2
        assert body["removed_lines"] == 1
        kinds = [line["kind"] for line in body["lines"]]
        assert "context" in kinds
        assert "added" in kinds
        assert "removed" in kinds

        same_ver = await client.get(
            "/v1/documents/diff?logical_doc_key=policy/refund&from_version=2&to_version=2",
            headers=headers,
        )
        assert same_ver.status_code == 422

        missing_ver = await client.get(
            "/v1/documents/diff?logical_doc_key=policy/refund&from_version=1&to_version=9",
            headers=headers,
        )
        assert missing_ver.status_code == 404

        current_docs = [doc_v2]
        too_few = await client.get(
            "/v1/documents/diff?logical_doc_key=policy/refund",
            headers=headers,
        )
        assert too_few.status_code == 404

    await app.state.engine.dispose()
