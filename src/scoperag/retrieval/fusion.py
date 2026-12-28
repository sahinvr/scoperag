"""Deterministic Reciprocal Rank Fusion (RRF) for dense + sparse candidate lists."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from scoperag.constants import DEFAULT_RRF_K
from scoperag.schemas import ChunkRecord


@dataclass(frozen=True, slots=True)
class RankedHit:
    """Single ranked hit from either pgvector HNSW or PostgreSQL FTS (tsvector)."""

    chunk: ChunkRecord
    rank: int
    score: float


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    """Candidate merged across dense vector and sparse PG FTS ranked lists."""

    chunk: ChunkRecord
    fts_rank: int | None
    fts_score: float | None
    vector_rank: int | None
    vector_score: float | None
    rrf_score: float


def _dedupe_best_rank(hits: Sequence[RankedHit], *, source: str) -> dict[UUID, RankedHit]:
    by_id: dict[UUID, RankedHit] = {}
    for hit in hits:
        if hit.rank < 1:
            raise ValueError(f"{source} hit rank must be >= 1, got {hit.rank}.")
        existing = by_id.get(hit.chunk.id)
        if existing is None or hit.rank < existing.rank:
            by_id[hit.chunk.id] = hit
    return by_id


def reciprocal_rank_fusion(
    vector_hits: Sequence[RankedHit],
    fts_hits: Sequence[RankedHit],
    *,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[FusedCandidate]:
    """Merge dense and sparse ranked hits via Reciprocal Rank Fusion (RRF)."""
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k}.")

    vec_by_id = _dedupe_best_rank(vector_hits, source="vector")
    fts_by_id = _dedupe_best_rank(fts_hits, source="fts")

    all_ids = set(vec_by_id.keys()) | set(fts_by_id.keys())
    fused: list[FusedCandidate] = []

    for chunk_id in all_ids:
        vec_hit = vec_by_id.get(chunk_id)
        fts_hit = fts_by_id.get(chunk_id)
        chunk = vec_hit.chunk if vec_hit is not None else fts_hit.chunk  # type: ignore[union-attr]

        rrf_score = 0.0
        if vec_hit is not None:
            rrf_score += 1.0 / (rrf_k + vec_hit.rank)
        if fts_hit is not None:
            rrf_score += 1.0 / (rrf_k + fts_hit.rank)

        fused.append(
            FusedCandidate(
                chunk=chunk,
                fts_rank=fts_hit.rank if fts_hit is not None else None,
                fts_score=fts_hit.score if fts_hit is not None else None,
                vector_rank=vec_hit.rank if vec_hit is not None else None,
                vector_score=vec_hit.score if vec_hit is not None else None,
                rrf_score=rrf_score,
            )
        )

    fused.sort(
        key=lambda c: (
            -c.rrf_score,
            -(c.vector_score if c.vector_score is not None else -1.0),
            -(c.fts_score if c.fts_score is not None else -1.0),
            str(c.chunk.id),
        )
    )
    return fused
