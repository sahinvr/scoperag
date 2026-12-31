"""Strict, immutable Pydantic v2 domain and API contracts for ScopeRAG."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from scoperag.constants import TENANT_ID_PATTERN, AccessLevel, expand_roles


class StrictModel(BaseModel):
    """Base contract with extra fields forbidden and immutability enforced."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class DocumentStatus(StrEnum):
    """Lifecycle status for versioned documents."""

    ACTIVE = "active"
    SUPERSEDED = "superseded"


class RetrievalMode(StrEnum):
    """Retrieval pipeline ablation modes."""

    FTS = "fts"
    VECTOR = "vector"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class Principal(StrictModel):
    """Authenticated caller identity mapped directly to PostgreSQL RLS settings."""

    sub: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=2, max_length=63)
    role: AccessLevel

    @field_validator("tenant_id")
    @classmethod
    def validate_tenant_id(cls, value: str) -> str:
        if not TENANT_ID_PATTERN.match(value):
            raise ValueError(
                "tenant_id must be 2-63 lowercase alphanumeric chars, hyphens, or underscores, "
                "starting with an alphanumeric char."
            )
        return value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def allowed_access_levels(self) -> tuple[str, ...]:
        """Server-expanded access levels derived from the caller's role."""
        return expand_roles(self.role)


class DocumentIngestRequest(StrictModel):
    """Request contract for ingesting or updating a logical document."""

    logical_doc_key: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1)
    source_format: Literal["markdown", "text", "pdf"] = "markdown"
    access_level: AccessLevel = AccessLevel.PUBLIC
    metadata_json: dict[str, Any] = Field(default_factory=dict)


class DocumentIngestResponse(StrictModel):
    """Result of an idempotent/versioned document ingestion transaction."""

    document_id: UUID
    logical_doc_key: str
    version: int = Field(ge=1)
    status: DocumentStatus
    access_level: AccessLevel
    content_sha256: str = Field(min_length=64, max_length=64)
    chunks_created: int = Field(ge=0)
    superseded_document_id: UUID | None = None
    no_op: bool = False


class ChunkRecord(StrictModel):
    """Serialized chunk metadata returned by storage or inspection endpoints."""

    id: UUID
    document_id: UUID
    logical_doc_key: str
    title: str
    version: int = Field(ge=1)
    access_level: AccessLevel
    chunk_index: int = Field(ge=0)
    section_breadcrumb: str = ""
    page_num: int | None = None
    content: str
    token_count: int = Field(ge=0)


class RetrievalCandidate(StrictModel):
    """Single candidate chunk with per-stage retrieval and rerank scores."""

    chunk: ChunkRecord
    fts_rank: int | None = Field(default=None, ge=1)
    fts_score: float | None = None
    vector_rank: int | None = Field(default=None, ge=1)
    vector_score: float | None = None
    rrf_score: float | None = None
    rerank_logit: float | None = None
    rerank_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    final_rank: int = Field(ge=1)


class RetrievalResult(StrictModel):
    """Full retrieval trace returned by the hybrid PostgreSQL retriever."""

    query: str
    mode: RetrievalMode
    candidates: list[RetrievalCandidate] = Field(default_factory=list)
    latencies_ms: StageLatenciesMs
    fts_hits: int = Field(ge=0)
    vector_hits: int = Field(ge=0)
    fused_candidates: int = Field(ge=0)
    reranked_candidates: int = Field(ge=0)


class StageLatenciesMs(StrictModel):
    """Per-stage latency breakdown recorded on every query."""

    embed_ms: float = Field(default=0.0, ge=0.0)
    search_ms: float = Field(default=0.0, ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)
    llm_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(default=0.0, ge=0.0)


class CitationRef(StrictModel):
    """Inline citation reference linking generated text back to a retrieved chunk."""

    citation_index: int = Field(ge=1)
    chunk_id: UUID
    document_id: UUID
    logical_doc_key: str
    title: str
    version: int = Field(ge=1)
    section_breadcrumb: str = ""
    page_num: int | None = None
    excerpt: str


class QueryRequest(StrictModel):
    """Query payload for hybrid retrieval and grounded answer generation."""

    query: str = Field(min_length=1, max_length=2000)
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    top_k: int = Field(default=5, ge=1, le=20)
    stream: bool = False


class QueryResponse(StrictModel):
    """Non-streaming grounded query response with full retrieval trace."""

    trace_id: str = Field(min_length=1)
    answer: str
    abstained: bool = False
    abstain_reason: str | None = None
    citations: list[CitationRef] = Field(default_factory=list)
    invalid_citations: list[int] = Field(default_factory=list)
    candidates: list[RetrievalCandidate] = Field(default_factory=list)
    latencies_ms: StageLatenciesMs
    provider_used: str = "extractive"
    token_usage: dict[str, int] = Field(default_factory=dict)


class HealthResponse(StrictModel):
    """Service readiness and live PostgreSQL RLS verification payload."""

    status: Literal["ok", "degraded"]
    version: str
    db_connected: bool
    pgvector_version: str | None = None
    rls_enforced: bool = False
    app_role_bypassrls: bool | None = None
    protected_tables_verified: list[str] = Field(default_factory=list)
    detail: str | None = None


class DemoTokenItem(StrictModel):
    """Single signed demo token issued when SCOPERAG_DEMO_MODE=true."""

    role: AccessLevel
    sub: str
    tenant_id: str
    token: str
    expires_in_seconds: int = Field(ge=1)
    read_only: bool = True


class DemoTokensResponse(StrictModel):
    """Collection of role-scoped JWTs for read-only interactive demos."""

    tenant_id: str
    read_only: bool
    tokens: list[DemoTokenItem]


class DocumentListItem(StrictModel):
    """Summary metadata for a single RLS-visible document version."""

    document_id: UUID
    logical_doc_key: str
    title: str
    version: int = Field(ge=1)
    status: DocumentStatus
    access_level: AccessLevel
    source_format: str
    chunk_count: int = Field(ge=0)


class DocumentListResponse(StrictModel):
    """RLS-filtered catalog of documents visible to the caller's principal."""

    tenant_id: str
    role: AccessLevel
    allowed_access_levels: list[str]
    active_count: int = Field(ge=0)
    total_count: int = Field(ge=0)
    documents: list[DocumentListItem] = Field(default_factory=list)


class AuditLogItem(StrictModel):
    """Single RLS-visible query execution entry from ``query_logs``."""

    trace_id: str
    principal_sub: str
    role: AccessLevel
    access_level: AccessLevel
    query_text: str
    abstained: bool
    top_rerank_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    latencies_ms: StageLatenciesMs
    token_usage: dict[str, int] = Field(default_factory=dict)
    created_at: datetime


class AuditLogResponse(StrictModel):
    """RLS-filtered query audit telemetry returned to the caller's principal."""

    tenant_id: str
    role: AccessLevel
    allowed_access_levels: list[str]
    total_returned: int = Field(ge=0)
    abstained_count: int = Field(ge=0)
    logs: list[AuditLogItem] = Field(default_factory=list)


class DiffLine(StrictModel):
    """Single line inside a version-to-version document diff."""

    kind: Literal["context", "added", "removed"]
    text: str
    from_line: int | None = Field(default=None, ge=1)
    to_line: int | None = Field(default=None, ge=1)


class DocumentVersionDiffResponse(StrictModel):
    """Line-level diff between two authorized versions of a logical document."""

    tenant_id: str
    logical_doc_key: str
    title: str
    access_level: AccessLevel
    from_version: int = Field(ge=1)
    to_version: int = Field(ge=1)
    from_status: DocumentStatus
    to_status: DocumentStatus
    added_lines: int = Field(ge=0)
    removed_lines: int = Field(ge=0)
    lines: list[DiffLine] = Field(default_factory=list)
