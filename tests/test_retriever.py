"""Unit tests for hybrid PostgreSQL retriever orchestration across all 4 modes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import uuid4

import pytest

from scoperag.constants import EMBEDDING_DIM, AccessLevel
from scoperag.db.models import Chunk, Document
from scoperag.ingest.embedder import HashTestEmbedder
from scoperag.retrieval import retriever as retriever_mod
from scoperag.retrieval.fusion import RankedHit
from scoperag.retrieval.reranker import LexicalTestReranker
from scoperag.retrieval.retriever import fts_search, retrieve, vector_search
from scoperag.schemas import ChunkRecord, RetrievalMode


def _hit(rank: int, score: float, content: str, key: str) -> RankedHit:
    return RankedHit(
        chunk=ChunkRecord(
            id=uuid4(),
            document_id=uuid4(),
            logical_doc_key=key,
            title=key,
            version=1,
            access_level=AccessLevel.PUBLIC,
            chunk_index=0,
            section_breadcrumb="Intro",
            page_num=1,
            content=content,
            token_count=10,
        ),
        rank=rank,
        score=score,
    )


async def test_retrieve_all_four_modes_and_trace_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h_err = _hit(1, 0.9, "ERR-4092 requires inspecting the dead letter queue.", "runbook/err")
    h_gen = _hit(2, 0.4, "General onboarding instructions for new hires.", "hr/onboard")
    h_vec_top = _hit(1, 0.92, "Retries exhausted in payment service worker.", "runbook/pay")

    async def _fake_vec(_session: object, _emb: Sequence[float], *, limit: int) -> list[RankedHit]:
        assert limit >= 50
        return [h_vec_top, h_err]

    async def _fake_fts(_session: object, _query: str, *, limit: int) -> list[RankedHit]:
        assert limit >= 50
        return [h_err, h_gen]

    monkeypatch.setattr(retriever_mod, "vector_search", _fake_vec)
    monkeypatch.setattr(retriever_mod, "fts_search", _fake_fts)

    embedder = HashTestEmbedder()
    reranker = LexicalTestReranker()
    dummy_session: object = object()

    # 1. FTS only
    r_fts = await retrieve(
        dummy_session,  # type: ignore[arg-type]
        "ERR-4092 dead letter queue",
        mode=RetrievalMode.FTS,
        top_k=2,
    )
    assert r_fts.fts_hits == 2
    assert r_fts.vector_hits == 0
    assert r_fts.candidates[0].chunk.logical_doc_key == "runbook/err"
    assert r_fts.candidates[0].fts_rank == 1
    assert r_fts.candidates[0].final_rank == 1
    assert r_fts.latencies_ms.embed_ms == 0.0

    # 2. Vector only
    r_vec = await retrieve(
        dummy_session,  # type: ignore[arg-type]
        "payment retries",
        mode=RetrievalMode.VECTOR,
        top_k=2,
        embedder=embedder,
    )
    assert r_vec.vector_hits == 2
    assert r_vec.fts_hits == 0
    assert r_vec.candidates[0].chunk.logical_doc_key == "runbook/pay"
    assert r_vec.candidates[0].vector_rank == 1

    # 3. Hybrid RRF (h_err appears in both lists, so it wins #1!)
    r_hyb = await retrieve(
        dummy_session,  # type: ignore[arg-type]
        "ERR-4092 payment retries",
        mode=RetrievalMode.HYBRID,
        top_k=3,
        embedder=embedder,
    )
    assert r_hyb.fused_candidates == 3
    assert r_hyb.reranked_candidates == 0
    assert r_hyb.candidates[0].chunk.logical_doc_key == "runbook/err"
    assert r_hyb.candidates[0].rrf_score is not None

    # 4. Hybrid + Rerank
    r_rr = await retrieve(
        dummy_session,  # type: ignore[arg-type]
        "ERR-4092 dead letter queue",
        mode=RetrievalMode.HYBRID_RERANK,
        top_k=2,
        embedder=embedder,
        reranker=reranker,
    )
    assert r_rr.reranked_candidates == 3
    assert len(r_rr.candidates) == 2
    assert r_rr.candidates[0].chunk.logical_doc_key == "runbook/err"
    assert r_rr.candidates[0].rerank_prob is not None
    assert 0.0 <= r_rr.candidates[0].rerank_prob <= 1.0
    assert r_rr.candidates[0].final_rank == 1
    assert r_rr.candidates[1].final_rank == 2


async def test_retrieve_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_session: object = object()

    with pytest.raises(ValueError, match="blank"):
        await retrieve(dummy_session, "   ")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="top_k"):
        await retrieve(dummy_session, "ok", top_k=0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="embedder is required"):
        await retrieve(dummy_session, "ok", mode=RetrievalMode.VECTOR)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="reranker is required"):
        await retrieve(
            dummy_session,  # type: ignore[arg-type]
            "ok",
            mode=RetrievalMode.HYBRID_RERANK,
            embedder=HashTestEmbedder(),
        )

    async def _one_vec(_s: object, _e: Sequence[float], *, limit: int) -> list[RankedHit]:
        return [_hit(1, 0.9, "content", "doc/1")]

    async def _empty_fts(_s: object, _q: str, *, limit: int) -> list[RankedHit]:
        return []

    class _BadReranker:
        def score_pairs(self, query: str, passages: Sequence[str]) -> list[tuple[float, float]]:
            return []

    monkeypatch.setattr(retriever_mod, "vector_search", _one_vec)
    monkeypatch.setattr(retriever_mod, "fts_search", _empty_fts)

    with pytest.raises(ValueError, match="scores for"):
        await retrieve(
            dummy_session,  # type: ignore[arg-type]
            "ok",
            mode=RetrievalMode.HYBRID_RERANK,
            embedder=HashTestEmbedder(),
            reranker=_BadReranker(),
        )

    with pytest.raises(ValueError, match="dimension mismatch"):
        await retrieve(
            dummy_session,  # type: ignore[arg-type]
            "ok",
            mode=RetrievalMode.VECTOR,
            embedder=HashTestEmbedder(dimension=128),
        )

    with pytest.raises(ValueError, match="candidate_k"):
        await retrieve(dummy_session, "ok", mode=RetrievalMode.FTS, candidate_k=0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="rerank_top_n"):
        await retrieve(dummy_session, "ok", mode=RetrievalMode.FTS, rerank_top_n=0)  # type: ignore[arg-type]


class _FakeAllResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[Any, ...]]:
        return self._rows


class _FakeDbSession:
    def __init__(self, responses: list[list[tuple[Any, ...]]]) -> None:
        self._responses = list(responses)
        self.executed_sql: list[str] = []

    async def execute(self, stmt: Any) -> _FakeAllResult:
        self.executed_sql.append(str(stmt))
        return _FakeAllResult(self._responses.pop(0))


def _orm_pair(key: str, content: str) -> tuple[Chunk, Document]:
    doc_id = uuid4()
    doc = Document(
        id=doc_id,
        tenant_id="acme",
        logical_doc_key=key,
        title=key,
        version=2,
        status="active",
        access_level=AccessLevel.PUBLIC.value,
        content_sha256="a" * 64,
        source_format="markdown",
    )
    chunk = Chunk(
        id=uuid4(),
        document_id=doc_id,
        tenant_id="acme",
        access_level=AccessLevel.PUBLIC.value,
        is_active=True,
        chunk_index=0,
        section_breadcrumb="Intro",
        page_num=1,
        content=content,
        token_count=8,
        embedding=[0.0] * EMBEDDING_DIM,
    )
    return (chunk, doc)


async def test_vector_search_sql_path_and_guards() -> None:
    c1, d1 = _orm_pair("doc/1", "Alpha")
    c2, d2 = _orm_pair("doc/2", "Beta")
    sess = _FakeDbSession([[(c1, d1, -0.2), (c2, d2, 2.5)]])

    hits = await vector_search(sess, [0.0] * EMBEDDING_DIM, limit=2)  # type: ignore[arg-type]
    assert len(hits) == 2
    assert hits[0].score == 1.0  # clamped from 1.2
    assert hits[1].score == -1.0  # clamped from -1.5
    assert hits[0].chunk.version == 2

    with pytest.raises(ValueError, match="limit"):
        await vector_search(sess, [0.0] * EMBEDDING_DIM, limit=0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="dimension mismatch"):
        await vector_search(sess, [0.0] * 16, limit=2)  # type: ignore[arg-type]


async def test_fts_search_strict_and_or_fallback_paths() -> None:
    c1, d1 = _orm_pair("doc/exact", "ERR-4092 retry step")
    c2, d2 = _orm_pair("doc/partial", "ERR-4092 dead letter queue")

    # Strict AND fills limit -> single DB call (no OR fallback).
    full_sess = _FakeDbSession([[(c1, d1, 0.9), (c2, d2, 0.5)]])
    full_hits = await fts_search(full_sess, "ERR-4092", limit=2)  # type: ignore[arg-type]
    assert len(full_sess.executed_sql) == 1
    assert [h.rank for h in full_hits] == [1, 2]
    assert "ts_rank_cd" in full_sess.executed_sql[0]

    # Strict AND returns 1 < limit=3 -> OR fallback fires and excludes Stage 1 IDs.
    fb_sess = _FakeDbSession([[(c1, d1, 0.8)], [(c2, d2, 0.4)]])
    fb_hits = await fts_search(fb_sess, "ERR-4092 crashes unexpectedly", limit=3)  # type: ignore[arg-type]
    assert len(fb_sess.executed_sql) == 2
    assert "plainto_tsquery" in fb_sess.executed_sql[1]
    assert [h.rank for h in fb_hits] == [1, 2]
    assert [h.chunk.logical_doc_key for h in fb_hits] == ["doc/exact", "doc/partial"]

    with pytest.raises(ValueError, match="limit"):
        await fts_search(fb_sess, "ERR-4092", limit=0)  # type: ignore[arg-type]
