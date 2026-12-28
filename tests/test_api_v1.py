"""FastAPI /v1/* HTTP tests covering JWT auth, demo tokens, RBAC, 413, 429, and SSE."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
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
