"""Unit tests for hybrid PostgreSQL retriever orchestration across all 4 modes."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import uuid4

import pytest

from scoperag.constants import AccessLevel
from scoperag.ingest.embedder import HashTestEmbedder
from scoperag.retrieval import retriever as retriever_mod
from scoperag.retrieval.fusion import RankedHit
from scoperag.retrieval.reranker import LexicalTestReranker
from scoperag.retrieval.retriever import retrieve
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
