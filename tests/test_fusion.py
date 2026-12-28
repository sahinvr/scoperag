"""Unit tests for deterministic Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from scoperag.constants import AccessLevel
from scoperag.retrieval.fusion import RankedHit, reciprocal_rank_fusion
from scoperag.schemas import ChunkRecord


def _chunk(chunk_id: UUID | None = None, key: str = "doc/a") -> ChunkRecord:
    return ChunkRecord(
        id=chunk_id or uuid4(),
        document_id=uuid4(),
        logical_doc_key=key,
        title=key,
        version=1,
        access_level=AccessLevel.PUBLIC,
        chunk_index=0,
        section_breadcrumb="Sec",
        page_num=None,
        content="Sample text",
        token_count=4,
    )


def test_rrf_boosts_items_present_in_both_lists() -> None:
    c_both = _chunk(key="both")
    c_vec_only = _chunk(key="vec_only")
    c_fts_only = _chunk(key="fts_only")

    vec_hits = [
        RankedHit(chunk=c_vec_only, rank=1, score=0.95),
        RankedHit(chunk=c_both, rank=2, score=0.90),
    ]
    fts_hits = [
        RankedHit(chunk=c_fts_only, rank=1, score=0.80),
        RankedHit(chunk=c_both, rank=2, score=0.70),
    ]

    fused = reciprocal_rank_fusion(vec_hits, fts_hits, rrf_k=60)
    assert [item.chunk.id for item in fused] == [c_both.id, c_vec_only.id, c_fts_only.id]
    assert fused[0].rrf_score == pytest.approx(2.0 / 62.0)
    assert fused[0].vector_rank == 2
    assert fused[0].fts_rank == 2
    assert fused[1].fts_rank is None
    assert fused[2].vector_rank is None


def test_rrf_tie_breaking_and_validation() -> None:
    c_a = _chunk(UUID("00000000-0000-0000-0000-000000000001"))
    c_b = _chunk(UUID("00000000-0000-0000-0000-000000000002"))

    fused = reciprocal_rank_fusion(
        [RankedHit(chunk=c_b, rank=1, score=0.8)],
        [RankedHit(chunk=c_a, rank=1, score=0.8)],
        rrf_k=60,
    )
    assert fused[0].chunk.id == c_b.id  # higher vector score wins tie over fts-only

    assert reciprocal_rank_fusion([], []) == []

    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion([], [], rrf_k=0)

    with pytest.raises(ValueError, match="rank must be >= 1"):
        reciprocal_rank_fusion([RankedHit(chunk=c_a, rank=0, score=0.5)], [])

    # Duplicate chunk id retains the better (lower) rank.
    deduped = reciprocal_rank_fusion(
        [
            RankedHit(chunk=c_a, rank=5, score=0.4),
            RankedHit(chunk=c_a, rank=1, score=0.9),
        ],
        [],
        rrf_k=60,
    )
    assert len(deduped) == 1
    assert deduped[0].vector_rank == 1
    assert deduped[0].rrf_score == pytest.approx(1.0 / 61.0)
