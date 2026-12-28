"""Hybrid PostgreSQL retriever combining pgvector HNSW, PG FTS (tsvector), RRF, and reranking."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence

from sqlalchemy import Text, cast, func, select
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession

from scoperag.constants import (
    DEFAULT_CANDIDATE_MULTIPLIER,
    DEFAULT_MIN_CANDIDATES,
    DEFAULT_RERANK_TOP_N,
    DEFAULT_RRF_K,
    EMBEDDING_DIM,
    AccessLevel,
)
from scoperag.db.models import Chunk, Document
from scoperag.ingest.chunker import format_chunk_for_embedding
from scoperag.ingest.embedder import EmbeddingProvider
from scoperag.retrieval.fusion import FusedCandidate, RankedHit, reciprocal_rank_fusion
from scoperag.retrieval.reranker import RerankerProvider
from scoperag.schemas import (
    ChunkRecord,
    DocumentStatus,
    RetrievalCandidate,
    RetrievalMode,
    RetrievalResult,
    StageLatenciesMs,
)


def _row_to_chunk_record(chunk: Chunk, doc: Document) -> ChunkRecord:
    return ChunkRecord(
        id=chunk.id,
        document_id=chunk.document_id,
        logical_doc_key=doc.logical_doc_key,
        title=doc.title,
        version=doc.version,
        access_level=AccessLevel(chunk.access_level),
        chunk_index=chunk.chunk_index,
        section_breadcrumb=chunk.section_breadcrumb,
        page_num=chunk.page_num,
        content=chunk.content,
        token_count=chunk.token_count,
    )


async def vector_search(
    session: AsyncSession,
    query_embedding: Sequence[float],
    *,
    limit: int,
) -> list[RankedHit]:
    """Run active-only cosine similarity search on pgvector inside an ``rls_session``."""
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}.")
    if len(query_embedding) != EMBEDDING_DIM:
        raise ValueError(
            f"Query embedding dimension mismatch: expected {EMBEDDING_DIM}, "
            f"got {len(query_embedding)}."
        )

    distance_expr = Chunk.embedding.cosine_distance(list(query_embedding)).label("distance")
    stmt = (
        select(Chunk, Document, distance_expr)
        .join(Document, Chunk.document_id == Document.id)
        .where(
            Chunk.is_active.is_(True),
            Document.status == DocumentStatus.ACTIVE.value,
        )
        .order_by(distance_expr.asc(), Chunk.id.asc())
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()
    hits: list[RankedHit] = []
    for rank, (chunk, doc, distance) in enumerate(rows, start=1):
        cosine_sim = max(-1.0, min(1.0, 1.0 - float(distance)))
        hits.append(RankedHit(chunk=_row_to_chunk_record(chunk, doc), rank=rank, score=cosine_sim))
    return hits


async def fts_search(
    session: AsyncSession,
    query: str,
    *,
    limit: int,
) -> list[RankedHit]:
    """Run active-only two-stage PostgreSQL FTS search inside an ``rls_session``.

    Stage 1 runs precision-first ``websearch_to_tsquery`` (strict AND).
    If fewer than ``limit`` hits match, Stage 2 falls back to a safe stemmed OR
    tsquery derived from ``plainto_tsquery`` to avoid zero-hit failures on
    natural-language questions and long claims, using length normalization (32).

    Note: PostgreSQL ``ts_rank_cd`` is NOT Okapi BM25. All callers and reports
    should refer to this stage honestly as ``PG FTS (tsvector)``.
    """
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}.")

    strict_tsq = func.websearch_to_tsquery("english", query)
    strict_rank = func.ts_rank_cd(Chunk.tsv, strict_tsq, 32).label("fts_rank_score")
    strict_stmt = (
        select(Chunk, Document, strict_rank)
        .join(Document, Chunk.document_id == Document.id)
        .where(
            Chunk.is_active.is_(True),
            Document.status == DocumentStatus.ACTIVE.value,
            Chunk.tsv.op("@@")(strict_tsq),
        )
        .order_by(strict_rank.desc(), Chunk.id.asc())
        .limit(limit)
    )
    rows = (await session.execute(strict_stmt)).all()
    hits: list[RankedHit] = []
    seen_ids = []
    for rank, (chunk, doc, score) in enumerate(rows, start=1):
        hits.append(
            RankedHit(chunk=_row_to_chunk_record(chunk, doc), rank=rank, score=float(score))
        )
        seen_ids.append(chunk.id)

    remaining = limit - len(hits)
    if remaining <= 0:
        return hits

    or_tsq = cast(
        func.replace(cast(func.plainto_tsquery("english", query), Text), " & ", " | "),
        TSQUERY,
    )
    or_rank = func.ts_rank_cd(Chunk.tsv, or_tsq, 32).label("fts_or_rank_score")
    or_conditions = [
        Chunk.is_active.is_(True),
        Document.status == DocumentStatus.ACTIVE.value,
        Chunk.tsv.op("@@")(or_tsq),
    ]
    if seen_ids:
        or_conditions.append(Chunk.id.notin_(seen_ids))

    or_stmt = (
        select(Chunk, Document, or_rank)
        .join(Document, Chunk.document_id == Document.id)
        .where(*or_conditions)
        .order_by(or_rank.desc(), Chunk.id.asc())
        .limit(remaining)
    )
    or_rows = (await session.execute(or_stmt)).all()
    start_rank = len(hits) + 1
    for rank, (chunk, doc, score) in enumerate(or_rows, start=start_rank):
        hits.append(
            RankedHit(chunk=_row_to_chunk_record(chunk, doc), rank=rank, score=float(score))
        )
    return hits


async def retrieve(
    session: AsyncSession,
    query: str,
    *,
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
    top_k: int = 5,
    embedder: EmbeddingProvider | None = None,
    reranker: RerankerProvider | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    candidate_k: int | None = None,
    rerank_top_n: int | None = None,
) -> RetrievalResult:
    """Execute one of the 4 retrieval modes inside an active ``rls_session``.

    SQLAlchemy ``AsyncSession`` is not safe for concurrent operations on the same
    connection, so ``vector_search`` and ``fts_search`` execute sequentially inside
    the caller's transaction while CPU-bound ONNX calls run via ``asyncio.to_thread``.
    """
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Query text cannot be blank.")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")

    needs_vector = mode in {RetrievalMode.VECTOR, RetrievalMode.HYBRID, RetrievalMode.HYBRID_RERANK}
    needs_fts = mode in {RetrievalMode.FTS, RetrievalMode.HYBRID, RetrievalMode.HYBRID_RERANK}
    needs_rerank = mode is RetrievalMode.HYBRID_RERANK

    if needs_vector and embedder is None:
        raise ValueError(f"embedder is required for retrieval mode '{mode.value}'.")
    if needs_vector and embedder is not None and embedder.dimension != EMBEDDING_DIM:
        raise ValueError(
            f"Embedder dimension mismatch: expected {EMBEDDING_DIM}, got {embedder.dimension}."
        )
    if needs_rerank and reranker is None:
        raise ValueError(f"reranker is required for retrieval mode '{mode.value}'.")
    if candidate_k is not None and candidate_k < 1:
        raise ValueError(f"candidate_k must be >= 1, got {candidate_k}.")
    if rerank_top_n is not None and rerank_top_n < 1:
        raise ValueError(f"rerank_top_n must be >= 1, got {rerank_top_n}.")

    effective_candidate_k = (
        candidate_k
        if candidate_k is not None
        else max(top_k * DEFAULT_CANDIDATE_MULTIPLIER, DEFAULT_MIN_CANDIDATES)
    )
    effective_rerank_n = (
        rerank_top_n if rerank_top_n is not None else max(top_k * 4, DEFAULT_RERANK_TOP_N)
    )

    total_start = time.perf_counter()
    embed_ms = 0.0
    search_ms = 0.0
    rerank_ms = 0.0

    query_embedding: list[float] | None = None
    if needs_vector:
        assert embedder is not None
        embed_start = time.perf_counter()
        query_embedding = await asyncio.to_thread(embedder.embed_query, clean_query)
        embed_ms = (time.perf_counter() - embed_start) * 1000.0

    search_start = time.perf_counter()
    vector_hits: list[RankedHit] = []
    fts_hits: list[RankedHit] = []
    if needs_vector:
        assert query_embedding is not None
        vector_hits = await vector_search(session, query_embedding, limit=effective_candidate_k)
    if needs_fts:
        fts_hits = await fts_search(session, clean_query, limit=effective_candidate_k)
    search_ms = (time.perf_counter() - search_start) * 1000.0

    fused_list: list[FusedCandidate]
    if mode is RetrievalMode.FTS:
        candidates = [
            RetrievalCandidate(
                chunk=hit.chunk,
                fts_rank=hit.rank,
                fts_score=hit.score,
                final_rank=idx,
            )
            for idx, hit in enumerate(fts_hits[:top_k], start=1)
        ]
        total_ms = (time.perf_counter() - total_start) * 1000.0
        return RetrievalResult(
            query=clean_query,
            mode=mode,
            candidates=candidates,
            latencies_ms=StageLatenciesMs(
                embed_ms=round(embed_ms, 3),
                search_ms=round(search_ms, 3),
                rerank_ms=0.0,
                llm_ms=0.0,
                total_ms=round(total_ms, 3),
            ),
            fts_hits=len(fts_hits),
            vector_hits=0,
            fused_candidates=len(fts_hits),
            reranked_candidates=0,
        )

    if mode is RetrievalMode.VECTOR:
        candidates = [
            RetrievalCandidate(
                chunk=hit.chunk,
                vector_rank=hit.rank,
                vector_score=hit.score,
                final_rank=idx,
            )
            for idx, hit in enumerate(vector_hits[:top_k], start=1)
        ]
        total_ms = (time.perf_counter() - total_start) * 1000.0
        return RetrievalResult(
            query=clean_query,
            mode=mode,
            candidates=candidates,
            latencies_ms=StageLatenciesMs(
                embed_ms=round(embed_ms, 3),
                search_ms=round(search_ms, 3),
                rerank_ms=0.0,
                llm_ms=0.0,
                total_ms=round(total_ms, 3),
            ),
            fts_hits=0,
            vector_hits=len(vector_hits),
            fused_candidates=len(vector_hits),
            reranked_candidates=0,
        )

    fused_list = reciprocal_rank_fusion(vector_hits, fts_hits, rrf_k=rrf_k)

    if mode is RetrievalMode.HYBRID or not fused_list:
        candidates = [
            RetrievalCandidate(
                chunk=item.chunk,
                fts_rank=item.fts_rank,
                fts_score=item.fts_score,
                vector_rank=item.vector_rank,
                vector_score=item.vector_score,
                rrf_score=item.rrf_score,
                final_rank=idx,
            )
            for idx, item in enumerate(fused_list[:top_k], start=1)
        ]
        total_ms = (time.perf_counter() - total_start) * 1000.0
        return RetrievalResult(
            query=clean_query,
            mode=mode,
            candidates=candidates,
            latencies_ms=StageLatenciesMs(
                embed_ms=round(embed_ms, 3),
                search_ms=round(search_ms, 3),
                rerank_ms=0.0,
                llm_ms=0.0,
                total_ms=round(total_ms, 3),
            ),
            fts_hits=len(fts_hits),
            vector_hits=len(vector_hits),
            fused_candidates=len(fused_list),
            reranked_candidates=0,
        )

    assert reranker is not None
    to_rerank = fused_list[:effective_rerank_n]
    passage_texts = [
        format_chunk_for_embedding(item.chunk.section_breadcrumb, item.chunk.content)
        for item in to_rerank
    ]
    rerank_start = time.perf_counter()
    scored_pairs = await asyncio.to_thread(reranker.score_pairs, clean_query, passage_texts)
    rerank_ms = (time.perf_counter() - rerank_start) * 1000.0

    if len(scored_pairs) != len(to_rerank):
        raise ValueError(
            f"Reranker returned {len(scored_pairs)} scores for {len(to_rerank)} candidates."
        )

    paired = list(zip(to_rerank, scored_pairs, strict=True))
    paired.sort(
        key=lambda row: (
            -row[1][0],  # raw logit desc
            -row[0].rrf_score,
            str(row[0].chunk.id),
        )
    )

    candidates = [
        RetrievalCandidate(
            chunk=item.chunk,
            fts_rank=item.fts_rank,
            fts_score=item.fts_score,
            vector_rank=item.vector_rank,
            vector_score=item.vector_score,
            rrf_score=item.rrf_score,
            rerank_logit=logit,
            rerank_prob=prob,
            final_rank=idx,
        )
        for idx, (item, (logit, prob)) in enumerate(paired[:top_k], start=1)
    ]
    total_ms = (time.perf_counter() - total_start) * 1000.0
    return RetrievalResult(
        query=clean_query,
        mode=mode,
        candidates=candidates,
        latencies_ms=StageLatenciesMs(
            embed_ms=round(embed_ms, 3),
            search_ms=round(search_ms, 3),
            rerank_ms=round(rerank_ms, 3),
            llm_ms=0.0,
            total_ms=round(total_ms, 3),
        ),
        fts_hits=len(fts_hits),
        vector_hits=len(vector_hits),
        fused_candidates=len(fused_list),
        reranked_candidates=len(to_rerank),
    )
