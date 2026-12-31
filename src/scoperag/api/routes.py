"""Versioned ``/v1/*`` FastAPI routes with HS256 JWT auth, RLS, and SSE streaming."""

from __future__ import annotations

import difflib
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import DBAPIError

from scoperag.api.auth import (
    AuthContext,
    create_access_token,
    extract_client_ip,
    get_auth_context,
    require_write_access,
)
from scoperag.api.limits import DailyQuotaTracker, SlidingWindowRateLimiter
from scoperag.config import Settings
from scoperag.constants import AccessLevel
from scoperag.db.models import Chunk, Document, QueryLog
from scoperag.db.session import rls_session
from scoperag.generation.providers import LLMProvider, create_llm_provider
from scoperag.generation.service import run_query, stream_query
from scoperag.ingest.chunker import HfTokenCounter, TokenCounter
from scoperag.ingest.embedder import EmbeddingProvider, OnnxBgeEmbedder
from scoperag.ingest.service import ingest_document
from scoperag.retrieval.reranker import OnnxCrossEncoderReranker, RerankerProvider
from scoperag.schemas import (
    AuditLogItem,
    AuditLogResponse,
    DemoTokenItem,
    DemoTokensResponse,
    DiffLine,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentListItem,
    DocumentListResponse,
    DocumentStatus,
    DocumentVersionDiffResponse,
    Principal,
    QueryRequest,
    QueryResponse,
    StageLatenciesMs,
)

router = APIRouter(prefix="/v1", tags=["v1"])


def _is_rls_violation(exc: DBAPIError) -> bool:
    orig = exc.orig
    sqlstate = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)
    return sqlstate == "42501"


def _enforce_rate_limit(request: Request) -> None:
    settings: Settings = request.app.state.settings
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    client_ip = extract_client_ip(request, trust_proxy_headers=settings.trust_proxy_headers)
    allowed, retry_after = limiter.check(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )


_STATE_INIT_LOCK = threading.Lock()


def _get_embedder(request: Request) -> EmbeddingProvider:
    embedder: EmbeddingProvider | None = request.app.state.embedder
    if embedder is None:
        with _STATE_INIT_LOCK:
            embedder = request.app.state.embedder
            if embedder is None:
                embedder = OnnxBgeEmbedder()
                request.app.state.embedder = embedder
    return embedder


def _get_token_counter(embedder: EmbeddingProvider) -> TokenCounter | None:
    counting_tok = getattr(embedder, "counting_tokenizer", None)
    if counting_tok is not None:
        return HfTokenCounter(counting_tok)
    return None


def _get_reranker(request: Request) -> RerankerProvider:
    reranker: RerankerProvider | None = request.app.state.reranker
    if reranker is None:
        with _STATE_INIT_LOCK:
            reranker = request.app.state.reranker
            if reranker is None:
                reranker = OnnxCrossEncoderReranker()
                request.app.state.reranker = reranker
    return reranker


def _get_llm_provider(request: Request) -> LLMProvider:
    provider: LLMProvider | None = request.app.state.llm_provider
    if provider is None:
        with _STATE_INIT_LOCK:
            provider = request.app.state.llm_provider
            if provider is None:
                provider = create_llm_provider(request.app.state.settings)
                request.app.state.llm_provider = provider
    return provider


def _infer_format(filename: str | None) -> Literal["markdown", "text", "pdf"]:
    suffix = Path(filename or "").suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in {".md", ".markdown"}:
        return "markdown"
    return "text"


def _coerce_token_usage(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    result: dict[str, int] = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, (int, float)) and not isinstance(value, bool):
            result[key] = int(value)
    return result


def _reconstruct_document_lines(chunks: Sequence[Chunk]) -> list[str]:
    lines: list[str] = []
    last_breadcrumb: str | None = None
    for chunk in chunks:
        crumb = (chunk.section_breadcrumb or "").strip()
        if crumb and crumb != last_breadcrumb:
            lines.append(f"## {crumb}")
            last_breadcrumb = crumb
        for line in chunk.content.splitlines():
            lines.append(line)
    return lines


def _compute_line_diff(
    old_lines: Sequence[str],
    new_lines: Sequence[str],
) -> tuple[list[DiffLine], int, int]:
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines)
    diff_lines: list[DiffLine] = []
    added_count = 0
    removed_count = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                diff_lines.append(
                    DiffLine(
                        kind="context",
                        text=old_lines[i1 + offset],
                        from_line=i1 + offset + 1,
                        to_line=j1 + offset + 1,
                    )
                )
        elif tag == "delete":
            for offset in range(i2 - i1):
                diff_lines.append(
                    DiffLine(
                        kind="removed",
                        text=old_lines[i1 + offset],
                        from_line=i1 + offset + 1,
                    )
                )
                removed_count += 1
        elif tag == "insert":
            for offset in range(j2 - j1):
                diff_lines.append(
                    DiffLine(
                        kind="added",
                        text=new_lines[j1 + offset],
                        to_line=j1 + offset + 1,
                    )
                )
                added_count += 1
        elif tag == "replace":
            for offset in range(i2 - i1):
                diff_lines.append(
                    DiffLine(
                        kind="removed",
                        text=old_lines[i1 + offset],
                        from_line=i1 + offset + 1,
                    )
                )
                removed_count += 1
            for offset in range(j2 - j1):
                diff_lines.append(
                    DiffLine(
                        kind="added",
                        text=new_lines[j1 + offset],
                        to_line=j1 + offset + 1,
                    )
                )
                added_count += 1
    return (diff_lines, added_count, removed_count)


@router.post("/demo/tokens", response_model=DemoTokensResponse)
async def issue_demo_tokens(request: Request) -> DemoTokensResponse:
    """Issue short-lived signed JWTs for the 3 demo roles when ``demo_mode=true``."""
    settings: Settings = request.app.state.settings
    if not settings.demo_mode:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Demo token endpoint is disabled.",
        )

    _enforce_rate_limit(request)
    items: list[DemoTokenItem] = []
    for sub, role in (
        ("demo-public", AccessLevel.PUBLIC),
        ("demo-engineer", AccessLevel.ENGINEERING),
        ("demo-admin", AccessLevel.ADMIN),
    ):
        principal = Principal(sub=sub, tenant_id=settings.demo_tenant_id, role=role)
        token = create_access_token(
            principal,
            secret=settings.jwt_secret,
            algorithm=settings.jwt_algorithm,
            ttl_seconds=settings.demo_token_ttl_seconds,
            read_only=settings.demo_read_only,
        )
        items.append(
            DemoTokenItem(
                role=role,
                sub=sub,
                tenant_id=settings.demo_tenant_id,
                token=token,
                expires_in_seconds=settings.demo_token_ttl_seconds,
                read_only=settings.demo_read_only,
            )
        )

    return DemoTokensResponse(
        tenant_id=settings.demo_tenant_id,
        read_only=settings.demo_read_only,
        tokens=items,
    )


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    request: Request,
    include_superseded: bool = Query(default=False),
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
) -> DocumentListResponse:
    """List documents visible to the caller's principal under PostgreSQL RLS."""
    settings: Settings = request.app.state.settings
    _enforce_rate_limit(request)

    stmt = (
        select(Document, func.count(Chunk.id))
        .outerjoin(Chunk, Chunk.document_id == Document.id)
        .group_by(Document.id)
        .order_by(Document.logical_doc_key.asc(), Document.version.desc())
    )
    if not include_superseded:
        stmt = stmt.where(Document.status == DocumentStatus.ACTIVE.value)

    async with rls_session(
        request.app.state.session_factory,
        auth.principal,
        iterative_scan=settings.hnsw_iterative_scan,
    ) as session:
        rows = (await session.execute(stmt)).all()

    items: list[DocumentListItem] = []
    active_count = 0
    for doc, chunk_count in rows:
        doc_status = DocumentStatus(doc.status)
        if doc_status is DocumentStatus.ACTIVE:
            active_count += 1
        items.append(
            DocumentListItem(
                document_id=doc.id,
                logical_doc_key=doc.logical_doc_key,
                title=doc.title,
                version=doc.version,
                status=doc_status,
                access_level=AccessLevel(doc.access_level),
                source_format=doc.source_format,
                chunk_count=int(chunk_count),
            )
        )

    return DocumentListResponse(
        tenant_id=auth.principal.tenant_id,
        role=auth.principal.role,
        allowed_access_levels=list(auth.principal.allowed_access_levels),
        active_count=active_count,
        total_count=len(items),
        documents=items,
    )


@router.get("/audit", response_model=AuditLogResponse)
async def list_audit_logs(
    request: Request,
    limit: int = Query(default=25, ge=1, le=100),
    abstained_only: bool = Query(default=False),
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
) -> AuditLogResponse:
    """List recent RLS-filtered query telemetry entries from ``query_logs``."""
    settings: Settings = request.app.state.settings
    _enforce_rate_limit(request)

    stmt = select(QueryLog).order_by(QueryLog.created_at.desc()).limit(limit)
    if abstained_only:
        stmt = stmt.where(QueryLog.abstained.is_(True))

    async with rls_session(
        request.app.state.session_factory,
        auth.principal,
        iterative_scan=settings.hnsw_iterative_scan,
    ) as session:
        rows = (await session.execute(stmt)).scalars().all()

    items: list[AuditLogItem] = []
    for row in rows:
        try:
            latencies = StageLatenciesMs.model_validate(row.latencies_json or {})
        except ValidationError:
            latencies = StageLatenciesMs()
        items.append(
            AuditLogItem(
                trace_id=row.trace_id,
                principal_sub=row.principal_sub,
                role=AccessLevel(row.role),
                access_level=AccessLevel(row.access_level),
                query_text=row.query_text,
                abstained=bool(row.abstained),
                top_rerank_prob=row.top_rerank_prob,
                latencies_ms=latencies,
                token_usage=_coerce_token_usage(row.token_usage_json),
                created_at=row.created_at,
            )
        )

    abstained_count = sum(1 for item in items if item.abstained)
    return AuditLogResponse(
        tenant_id=auth.principal.tenant_id,
        role=auth.principal.role,
        allowed_access_levels=list(auth.principal.allowed_access_levels),
        total_returned=len(items),
        abstained_count=abstained_count,
        logs=items,
    )


@router.get("/documents/diff", response_model=DocumentVersionDiffResponse)
async def diff_document_versions(
    request: Request,
    logical_doc_key: str = Query(..., min_length=1, max_length=200),
    from_version: int | None = Query(default=None, ge=1),
    to_version: int | None = Query(default=None, ge=1),
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
) -> DocumentVersionDiffResponse:
    """Compute a line-level diff between two authorized versions of a document."""
    settings: Settings = request.app.state.settings
    _enforce_rate_limit(request)

    async with rls_session(
        request.app.state.session_factory,
        auth.principal,
        iterative_scan=settings.hnsw_iterative_scan,
    ) as session:
        docs_stmt = (
            select(Document)
            .where(Document.logical_doc_key == logical_doc_key)
            .order_by(Document.version.asc())
        )
        docs = list((await session.execute(docs_stmt)).scalars().all())
        if len(docs) < 2:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="At least two authorized versions are required to compare a document.",
            )

        by_version = {doc.version: doc for doc in docs}
        if from_version is None and to_version is None:
            from_doc, to_doc = docs[-2], docs[-1]
        elif from_version is not None and to_version is not None:
            if from_version not in by_version or to_version not in by_version:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Requested document version was not found for this role.",
                )
            from_doc, to_doc = by_version[from_version], by_version[to_version]
        elif from_version is not None:
            if from_version not in by_version:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Requested document version was not found for this role.",
                )
            from_doc = by_version[from_version]
            to_doc = docs[-1] if docs[-1].version != from_doc.version else docs[-2]
        else:
            assert to_version is not None
            if to_version not in by_version:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Requested document version was not found for this role.",
                )
            to_doc = by_version[to_version]
            from_doc = docs[-2] if docs[-2].version != to_doc.version else docs[-1]

        if from_doc.version == to_doc.version:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="from_version and to_version must refer to different document versions.",
            )

        chunks_stmt = (
            select(Chunk)
            .where(Chunk.document_id.in_([from_doc.id, to_doc.id]))
            .order_by(Chunk.chunk_index.asc())
        )
        chunks = list((await session.execute(chunks_stmt)).scalars().all())

    old_chunks = [c for c in chunks if c.document_id == from_doc.id]
    new_chunks = [c for c in chunks if c.document_id == to_doc.id]
    diff_lines, added_count, removed_count = _compute_line_diff(
        _reconstruct_document_lines(old_chunks),
        _reconstruct_document_lines(new_chunks),
    )

    return DocumentVersionDiffResponse(
        tenant_id=auth.principal.tenant_id,
        logical_doc_key=to_doc.logical_doc_key,
        title=to_doc.title,
        access_level=AccessLevel(to_doc.access_level),
        from_version=from_doc.version,
        to_version=to_doc.version,
        from_status=DocumentStatus(from_doc.status),
        to_status=DocumentStatus(to_doc.status),
        added_lines=added_count,
        removed_lines=removed_count,
        lines=diff_lines,
    )


@router.post("/documents", response_model=DocumentIngestResponse)
async def ingest_document_json(
    payload: DocumentIngestRequest,
    request: Request,
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
) -> DocumentIngestResponse:
    """Ingest or atomically supersede a Markdown/text document inside RLS."""
    settings: Settings = request.app.state.settings
    _enforce_rate_limit(request)
    require_write_access(request, auth)

    if len(payload.content.encode("utf-8")) > settings.max_ingest_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Document exceeds max_ingest_bytes ({settings.max_ingest_bytes}).",
        )

    embedder = _get_embedder(request)
    token_counter = _get_token_counter(embedder)

    try:
        async with rls_session(
            request.app.state.session_factory,
            auth.principal,
            iterative_scan=settings.hnsw_iterative_scan,
        ) as session:
            return await ingest_document(
                session,
                auth.principal,
                payload,
                embedder=embedder,
                token_counter=token_counter,
            )
    except DBAPIError as exc:
        if _is_rls_violation(exc):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Row-Level Security denied writing a document at this access level.",
            ) from exc
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.post("/documents/upload", response_model=DocumentIngestResponse)
async def upload_document_file(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    logical_doc_key: str = Form(..., min_length=1, max_length=200),
    title: str = Form(..., min_length=1, max_length=300),
    access_level: AccessLevel = Form(AccessLevel.PUBLIC),  # noqa: B008
    source_format: Literal["markdown", "text", "pdf"] | None = Form(None),
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
) -> DocumentIngestResponse:
    """Stream-read an uploaded `.md`, `.txt`, or `.pdf` file and ingest it inside RLS."""
    settings: Settings = request.app.state.settings
    _enforce_rate_limit(request)
    require_write_access(request, auth)

    buf = bytearray()
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > settings.max_ingest_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded file exceeds max_ingest_bytes ({settings.max_ingest_bytes}).",
            )

    raw_bytes = bytes(buf)
    resolved_format = source_format or _infer_format(file.filename)
    pdf_bytes: bytes | None = None
    content_text: str

    if resolved_format == "pdf":
        pdf_bytes = raw_bytes
        content_text = f"[pdf:{file.filename or 'upload.pdf'}]"
    else:
        try:
            content_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Text and Markdown uploads must be valid UTF-8.",
            ) from exc

    payload = DocumentIngestRequest(
        logical_doc_key=logical_doc_key,
        title=title,
        content=content_text,
        source_format=resolved_format,
        access_level=access_level,
    )
    embedder = _get_embedder(request)
    token_counter = _get_token_counter(embedder)

    try:
        async with rls_session(
            request.app.state.session_factory,
            auth.principal,
            iterative_scan=settings.hnsw_iterative_scan,
        ) as session:
            return await ingest_document(
                session,
                auth.principal,
                payload,
                embedder=embedder,
                token_counter=token_counter,
                pdf_bytes=pdf_bytes,
            )
    except DBAPIError as exc:
        if _is_rls_violation(exc):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Row-Level Security denied writing a document at this access level.",
            ) from exc
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.post("/query", response_model=None)
async def query_documents(
    payload: QueryRequest,
    request: Request,
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
) -> QueryResponse | StreamingResponse:
    """Query authorized active documents (JSON or SSE streaming)."""
    settings: Settings = request.app.state.settings
    _enforce_rate_limit(request)

    embedder = _get_embedder(request)
    reranker = _get_reranker(request)
    llm_provider = _get_llm_provider(request)
    quota_tracker: DailyQuotaTracker = request.app.state.quota_tracker

    if payload.stream:
        sse_gen = stream_query(
            request.app.state.session_factory,
            auth.principal,
            payload,
            embedder=embedder,
            reranker=reranker,
            llm_provider=llm_provider,
            abstention_threshold=settings.abstention_threshold,
            iterative_scan=settings.hnsw_iterative_scan,
            quota_tracker=quota_tracker,
            rerank_top_n=settings.rerank_top_n,
        )
        return StreamingResponse(
            sse_gen,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return await run_query(
        request.app.state.session_factory,
        auth.principal,
        payload,
        embedder=embedder,
        reranker=reranker,
        llm_provider=llm_provider,
        abstention_threshold=settings.abstention_threshold,
        iterative_scan=settings.hnsw_iterative_scan,
        quota_tracker=quota_tracker,
        rerank_top_n=settings.rerank_top_n,
    )
