"""Async unit tests for atomic SHA-256 versioned document ingestion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import uuid4

import pytest

from scoperag.constants import EMBEDDING_DIM, AccessLevel
from scoperag.db.models import Chunk, Document
from scoperag.ingest.embedder import HashTestEmbedder
from scoperag.ingest.parsers import compute_content_sha256
from scoperag.ingest.service import ingest_document
from scoperag.schemas import DocumentIngestRequest, DocumentStatus, Principal


class _SpyEmbedder(HashTestEmbedder):
    def __init__(self, dimension: int = EMBEDDING_DIM) -> None:
        super().__init__(dimension=dimension)
        self.call_count = 0

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self.call_count += 1
        return super().embed_passages(texts)


class _ScalarResult:
    def __init__(self, value: Any) -> None:
        self._value = value

    def scalar_one_or_none(self) -> Any:
        return self._value


class _FakeAsyncSession:
    def __init__(self, execute_results: list[Any] | None = None) -> None:
        self._results = list(execute_results or [])
        self.events: list[str] = []
        self.added: list[Any] = []
        self.executed_sql: list[str] = []

    async def execute(self, stmt: Any, _params: Any = None) -> _ScalarResult:
        sql = str(stmt)
        self.executed_sql.append(sql)
        if sql.lstrip().upper().startswith("UPDATE"):
            self.events.append("update_chunks_inactive")
        value = self._results.pop(0) if self._results else None
        return _ScalarResult(value)

    def add(self, obj: Any) -> None:
        self.added.append(obj)
        if isinstance(obj, Document):
            self.events.append("add_document")
            if obj.id is None:
                obj.id = uuid4()
        elif isinstance(obj, Chunk):
            self.events.append("add_chunk")

    async def flush(self) -> None:
        self.events.append("flush")


async def test_ingest_document_v1_creates_doc_and_chunks() -> None:
    session = _FakeAsyncSession(execute_results=[None, None])
    embedder = _SpyEmbedder()
    principal = Principal(sub="eng-1", tenant_id="acme", role=AccessLevel.ENGINEERING)
    req = DocumentIngestRequest(
        logical_doc_key="runbook/payments",
        title="Payments Runbook",
        content="# Overview\nCheck service latency before restarting pods.",
        access_level=AccessLevel.ENGINEERING,
    )

    resp = await ingest_document(session, principal, req, embedder=embedder)  # type: ignore[arg-type]
    assert resp.version == 1
    assert resp.status is DocumentStatus.ACTIVE
    assert resp.no_op is False
    assert resp.superseded_document_id is None
    assert resp.chunks_created == 1
    assert embedder.call_count == 1
    assert sum(isinstance(x, Document) for x in session.added) == 1
    assert sum(isinstance(x, Chunk) for x in session.added) == 1


async def test_ingest_document_identical_is_noop_without_reembedding() -> None:
    content = "# Refund Policy\nRefunds take 14 days."
    existing = Document(
        id=uuid4(),
        tenant_id="acme",
        logical_doc_key="policy/refund",
        title="Refund Policy",
        version=2,
        status=DocumentStatus.ACTIVE.value,
        access_level=AccessLevel.PUBLIC.value,
        content_sha256=compute_content_sha256(content),
        source_format="markdown",
        metadata_json={"owner": "legal"},
    )
    session = _FakeAsyncSession(execute_results=[existing])
    embedder = _SpyEmbedder()
    principal = Principal(sub="adm-1", tenant_id="acme", role=AccessLevel.ADMIN)
    req = DocumentIngestRequest(
        logical_doc_key="policy/refund",
        title="Refund Policy",
        content=content,
        access_level=AccessLevel.PUBLIC,
        metadata_json={"owner": "legal"},
    )

    resp = await ingest_document(session, principal, req, embedder=embedder)  # type: ignore[arg-type]
    assert resp.no_op is True
    assert resp.document_id == existing.id
    assert resp.version == 2
    assert resp.chunks_created == 0
    assert embedder.call_count == 0


async def test_ingest_document_supersedes_and_flushes_before_new_active_insert() -> None:
    old_id = uuid4()
    existing = Document(
        id=old_id,
        tenant_id="acme",
        logical_doc_key="policy/refund",
        title="Refund Policy",
        version=1,
        status=DocumentStatus.ACTIVE.value,
        access_level=AccessLevel.PUBLIC.value,
        content_sha256=compute_content_sha256("# Refund Policy\n30 days."),
        source_format="markdown",
        metadata_json={},
    )
    session = _FakeAsyncSession(execute_results=[existing, None])
    embedder = _SpyEmbedder()
    principal = Principal(sub="adm-1", tenant_id="acme", role=AccessLevel.ADMIN)
    req = DocumentIngestRequest(
        logical_doc_key="policy/refund",
        title="Refund Policy",
        content="# Refund Policy\n14 days.",
        access_level=AccessLevel.PUBLIC,
    )

    resp = await ingest_document(session, principal, req, embedder=embedder)  # type: ignore[arg-type]
    assert resp.version == 2
    assert resp.no_op is False
    assert resp.superseded_document_id == old_id
    assert existing.status == DocumentStatus.SUPERSEDED.value
    assert embedder.call_count == 1

    # Ordering guarantee: mark old chunks inactive & flush MUST precede adding new active Document.
    assert "FOR UPDATE" in session.executed_sql[0].upper()
    update_idx = session.events.index("update_chunks_inactive")
    first_flush_idx = session.events.index("flush")
    add_doc_idx = session.events.index("add_document")
    assert update_idx < first_flush_idx < add_doc_idx


async def test_ingest_document_embed_failure_leaves_existing_doc_active() -> None:
    class _FailingEmbedder(HashTestEmbedder):
        def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
            raise RuntimeError("ONNX inference crashed")

    existing = Document(
        id=uuid4(),
        tenant_id="acme",
        logical_doc_key="policy/refund",
        title="Refund Policy",
        version=1,
        status=DocumentStatus.ACTIVE.value,
        access_level=AccessLevel.PUBLIC.value,
        content_sha256=compute_content_sha256("# Refund\n30 days."),
        source_format="markdown",
        metadata_json={},
    )
    session = _FakeAsyncSession(execute_results=[existing])
    principal = Principal(sub="adm-1", tenant_id="acme", role=AccessLevel.ADMIN)
    req = DocumentIngestRequest(
        logical_doc_key="policy/refund",
        title="Refund Policy",
        content="# Refund\n14 days.",
        access_level=AccessLevel.PUBLIC,
    )

    with pytest.raises(RuntimeError, match="ONNX inference crashed"):
        await ingest_document(
            session,  # type: ignore[arg-type]
            principal,
            req,
            embedder=_FailingEmbedder(),
        )

    assert existing.status == DocumentStatus.ACTIVE.value
    assert "update_chunks_inactive" not in session.events
    assert session.added == []


async def test_ingest_document_rejects_bad_embedder_dim_and_missing_pdf_bytes() -> None:
    session = _FakeAsyncSession()
    principal = Principal(sub="eng-1", tenant_id="acme", role=AccessLevel.ENGINEERING)
    req = DocumentIngestRequest(
        logical_doc_key="doc/a",
        title="Doc A",
        content="Body",
    )

    with pytest.raises(ValueError, match="dimension mismatch"):
        await ingest_document(
            session,  # type: ignore[arg-type]
            principal,
            req,
            embedder=_SpyEmbedder(dimension=128),
        )

    pdf_req = DocumentIngestRequest(
        logical_doc_key="doc/pdf",
        title="PDF Doc",
        content="placeholder",
        source_format="pdf",
    )
    with pytest.raises(ValueError, match="pdf_bytes must be provided"):
        await ingest_document(
            session,  # type: ignore[arg-type]
            principal,
            pdf_req,
            embedder=_SpyEmbedder(),
        )
