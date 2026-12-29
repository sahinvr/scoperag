"""Grounded query orchestration with pool-safe RLS sessions and SSE streaming."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from scoperag.db.models import QueryLog

if TYPE_CHECKING:
    from scoperag.api.limits import DailyQuotaTracker
from scoperag.db.session import rls_session
from scoperag.generation.citations import (
    build_citations,
    build_grounded_prompts,
    validate_citations,
)
from scoperag.generation.providers import (
    STREAM_USAGE_SINK,
    ExtractiveGroundedProvider,
    LLMProvider,
    build_extractive_answer,
)
from scoperag.ingest.embedder import EmbeddingProvider
from scoperag.retrieval.reranker import RerankerProvider
from scoperag.retrieval.retriever import retrieve
from scoperag.schemas import (
    Principal,
    QueryRequest,
    QueryResponse,
    RetrievalMode,
    RetrievalResult,
    StageLatenciesMs,
)

logger = logging.getLogger(__name__)

ABSTAIN_MESSAGE = (
    "I cannot answer this question because the authorized documents do not contain "
    "sufficient evidence."
)


def _format_sse(event_name: str, payload: dict[str, object]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def evaluate_abstention(
    retrieval: RetrievalResult,
    threshold: float,
) -> tuple[bool, str | None]:
    """Decide whether retrieval confidence is too low to answer safely."""
    if not retrieval.candidates:
        return (True, "no_authorized_sources")
    if retrieval.mode is RetrievalMode.HYBRID_RERANK:
        top_prob = retrieval.candidates[0].rerank_prob
        if top_prob is None:
            return (True, "missing_rerank_score")
        if top_prob < threshold:
            return (True, f"low_rerank_confidence ({top_prob:.3f} < {threshold:.3f})")
    return (False, None)


async def _persist_query_log(
    session_factory: async_sessionmaker[AsyncSession],
    principal: Principal,
    *,
    trace_id: str,
    query_text: str,
    abstained: bool,
    top_rerank_prob: float | None,
    latencies_ms: StageLatenciesMs,
    token_usage: dict[str, int],
    iterative_scan: str,
) -> None:
    try:
        async with rls_session(
            session_factory,
            principal,
            iterative_scan=iterative_scan,
        ) as session:
            session.add(
                QueryLog(
                    trace_id=trace_id,
                    tenant_id=principal.tenant_id,
                    principal_sub=principal.sub,
                    role=principal.role.value,
                    access_level=principal.role.value,
                    query_text=query_text,
                    abstained=abstained,
                    top_rerank_prob=top_rerank_prob,
                    latencies_json=latencies_ms.model_dump(),
                    token_usage_json=dict(token_usage),
                )
            )
    except Exception as exc:
        # Never fail a completed user query solely because telemetry persistence failed.
        logger.warning("Failed to persist query log trace_id=%s: %s", trace_id, exc)


def _select_provider_and_prompts(
    query: str,
    retrieval: RetrievalResult,
    llm_provider: LLMProvider,
    quota_tracker: DailyQuotaTracker | None,
) -> tuple[bool, str, str, str, LLMProvider]:
    """Return ``(is_fallback, provider_label, system_prompt, user_prompt, active_provider)``."""
    citations = build_citations(retrieval.candidates)
    system_prompt, user_prompt = build_grounded_prompts(query, citations, retrieval.candidates)

    if isinstance(llm_provider, ExtractiveGroundedProvider):
        answer = build_extractive_answer(query, retrieval.candidates)
        return (False, "extractive", system_prompt, answer, ExtractiveGroundedProvider(answer))

    if quota_tracker is not None and not quota_tracker.try_consume():
        answer = build_extractive_answer(query, retrieval.candidates)
        return (
            True,
            "extractive_fallback",
            system_prompt,
            answer,
            ExtractiveGroundedProvider(answer),
        )

    return (False, llm_provider.name, system_prompt, user_prompt, llm_provider)


async def run_query(
    session_factory: async_sessionmaker[AsyncSession],
    principal: Principal,
    request: QueryRequest,
    *,
    embedder: EmbeddingProvider,
    reranker: RerankerProvider,
    llm_provider: LLMProvider,
    abstention_threshold: float = 0.25,
    iterative_scan: str = "relaxed_order",
    quota_tracker: DailyQuotaTracker | None = None,
    rerank_top_n: int | None = None,
) -> QueryResponse:
    """Execute a non-streaming grounded RAG query with pool-safe RLS transactions."""
    trace_id = f"tr_{uuid4().hex}"
    wall_start = time.perf_counter()

    # Transaction #1: retrieve authorized active chunks, then immediately release DB connection.
    async with rls_session(session_factory, principal, iterative_scan=iterative_scan) as session:
        retrieval = await retrieve(
            session,
            request.query,
            mode=request.mode,
            top_k=request.top_k,
            embedder=embedder,
            reranker=reranker,
            rerank_top_n=rerank_top_n,
        )

    abstained, abstain_reason = evaluate_abstention(retrieval, abstention_threshold)
    citations = build_citations(retrieval.candidates)
    top_prob = retrieval.candidates[0].rerank_prob if retrieval.candidates else None

    llm_ms = 0.0
    token_usage: dict[str, int] = {}
    invalid_citations: list[int] = []
    provider_used = "abstention_gate"

    if abstained:
        answer = ABSTAIN_MESSAGE
    else:
        _, provider_used, system_prompt, user_prompt, active = _select_provider_and_prompts(
            request.query,
            retrieval,
            llm_provider,
            quota_tracker,
        )
        gen_start = time.perf_counter()
        try:
            gen_result = await active.generate(system_prompt, user_prompt)
            answer = gen_result.text
            token_usage = gen_result.token_usage
        except Exception as exc:
            logger.warning("LLM generation failed; falling back to extractive: %s", exc)
            answer = build_extractive_answer(request.query, retrieval.candidates)
            provider_used = "extractive_fallback"
        llm_ms = (time.perf_counter() - gen_start) * 1000.0
        citations, invalid_citations = validate_citations(answer, citations)

    total_ms = (time.perf_counter() - wall_start) * 1000.0
    latencies = StageLatenciesMs(
        embed_ms=retrieval.latencies_ms.embed_ms,
        search_ms=retrieval.latencies_ms.search_ms,
        rerank_ms=retrieval.latencies_ms.rerank_ms,
        llm_ms=round(llm_ms, 3),
        total_ms=round(total_ms, 3),
    )

    # Transaction #2: write RLS-protected audit log in its own short transaction.
    await _persist_query_log(
        session_factory,
        principal,
        trace_id=trace_id,
        query_text=request.query,
        abstained=abstained,
        top_rerank_prob=top_prob,
        latencies_ms=latencies,
        token_usage=token_usage,
        iterative_scan=iterative_scan,
    )

    return QueryResponse(
        trace_id=trace_id,
        answer=answer,
        abstained=abstained,
        abstain_reason=abstain_reason,
        citations=citations if not abstained else [],
        invalid_citations=invalid_citations,
        candidates=retrieval.candidates,
        latencies_ms=latencies,
        provider_used=provider_used,
        token_usage=token_usage,
    )


async def stream_query(
    session_factory: async_sessionmaker[AsyncSession],
    principal: Principal,
    request: QueryRequest,
    *,
    embedder: EmbeddingProvider,
    reranker: RerankerProvider,
    llm_provider: LLMProvider,
    abstention_threshold: float = 0.25,
    iterative_scan: str = "relaxed_order",
    quota_tracker: DailyQuotaTracker | None = None,
    rerank_top_n: int | None = None,
) -> AsyncIterator[str]:
    """Stream grounded RAG results as SSE: ``sources -> token -> done``."""
    trace_id = f"tr_{uuid4().hex}"
    wall_start = time.perf_counter()

    # Transaction #1: retrieve and release DB connection before streaming begins.
    async with rls_session(session_factory, principal, iterative_scan=iterative_scan) as session:
        retrieval = await retrieve(
            session,
            request.query,
            mode=request.mode,
            top_k=request.top_k,
            embedder=embedder,
            reranker=reranker,
            rerank_top_n=rerank_top_n,
        )

    abstained, abstain_reason = evaluate_abstention(retrieval, abstention_threshold)
    citations = build_citations(retrieval.candidates)
    top_prob = retrieval.candidates[0].rerank_prob if retrieval.candidates else None

    yield _format_sse(
        "sources",
        {
            "trace_id": trace_id,
            "abstained": abstained,
            "abstain_reason": abstain_reason,
            "citations": [c.model_dump(mode="json") for c in (citations if not abstained else [])],
            "candidates": [c.model_dump(mode="json") for c in retrieval.candidates],
        },
    )

    llm_ms = 0.0
    parts: list[str] = []
    token_usage: dict[str, int] = {}
    invalid_citations: list[int] = []
    provider_used = "abstention_gate"

    if abstained:
        parts.append(ABSTAIN_MESSAGE)
        yield _format_sse("token", {"delta": ABSTAIN_MESSAGE})
    else:
        _, provider_used, system_prompt, user_prompt, active = _select_provider_and_prompts(
            request.query,
            retrieval,
            llm_provider,
            quota_tracker,
        )
        gen_start = time.perf_counter()
        usage_token = STREAM_USAGE_SINK.set(token_usage)
        try:
            async for delta in active.stream(system_prompt, user_prompt):
                if delta:
                    parts.append(delta)
                    yield _format_sse("token", {"delta": delta})
        except Exception as exc:
            logger.warning("LLM stream failed; degrading to extractive fallback: %s", exc)
            if not parts:
                provider_used = "extractive_fallback"
                fallback_text = build_extractive_answer(request.query, retrieval.candidates)
                parts.append(fallback_text)
                yield _format_sse("token", {"delta": fallback_text})
            else:
                provider_used = f"{provider_used}:partial_error"
        finally:
            STREAM_USAGE_SINK.reset(usage_token)
        llm_ms = (time.perf_counter() - gen_start) * 1000.0
        full_answer = "".join(parts)
        citations, invalid_citations = validate_citations(full_answer, citations)

    full_answer = "".join(parts)
    total_ms = (time.perf_counter() - wall_start) * 1000.0
    latencies = StageLatenciesMs(
        embed_ms=retrieval.latencies_ms.embed_ms,
        search_ms=retrieval.latencies_ms.search_ms,
        rerank_ms=retrieval.latencies_ms.rerank_ms,
        llm_ms=round(llm_ms, 3),
        total_ms=round(total_ms, 3),
    )

    # Transaction #2: persist audit log after streaming completes.
    await _persist_query_log(
        session_factory,
        principal,
        trace_id=trace_id,
        query_text=request.query,
        abstained=abstained,
        top_rerank_prob=top_prob,
        latencies_ms=latencies,
        token_usage=token_usage,
        iterative_scan=iterative_scan,
    )

    yield _format_sse(
        "done",
        {
            "trace_id": trace_id,
            "answer": full_answer,
            "abstained": abstained,
            "abstain_reason": abstain_reason,
            "invalid_citations": invalid_citations,
            "provider_used": provider_used,
            "token_usage": token_usage,
            "latencies_ms": latencies.model_dump(mode="json"),
        },
    )
