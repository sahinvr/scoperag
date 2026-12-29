"""Versioned ``/v1/*`` FastAPI routes with HS256 JWT auth, RLS, and SSE streaming."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Literal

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
from scoperag.db.models import Chunk, Document
from scoperag.db.session import rls_session
from scoperag.generation.providers import LLMProvider, create_llm_provider
from scoperag.generation.service import run_query, stream_query
from scoperag.ingest.chunker import HfTokenCounter, TokenCounter
from scoperag.ingest.embedder import EmbeddingProvider, OnnxBgeEmbedder
from scoperag.ingest.service import ingest_document
from scoperag.retrieval.reranker import OnnxCrossEncoderReranker, RerankerProvider
from scoperag.schemas import (
    DemoTokenItem,
    DemoTokensResponse,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentListItem,
    DocumentListResponse,
    DocumentStatus,
    Principal,
    QueryRequest,
    QueryResponse,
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
