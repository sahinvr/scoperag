"""SQLAlchemy 2.0 ORM models for ScopeRAG on PostgreSQL 16 + pgvector."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from scoperag.constants import EMBEDDING_DIM

_ACCESS_LEVEL_CHECK = "access_level IN ('public', 'engineering', 'admin')"
_DOC_STATUS_CHECK = "status IN ('active', 'superseded')"


class Base(DeclarativeBase):
    """Declarative base for all ScopeRAG ORM models."""


class Document(Base):
    """Versioned logical document with tenant and hierarchical access metadata."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(_DOC_STATUS_CHECK, name="ck_documents_status"),
        CheckConstraint(_ACCESS_LEVEL_CHECK, name="ck_documents_access_level"),
        UniqueConstraint(
            "tenant_id",
            "logical_doc_key",
            "version",
            name="uq_documents_tenant_key_version",
        ),
        Index(
            "uq_documents_one_active_version",
            "tenant_id",
            "logical_doc_key",
            unique=True,
            postgresql_where=text("status = 'active'"),
        ),
        Index(
            "ix_documents_tenant_access_status",
            "tenant_id",
            "access_level",
            "status",
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[str] = mapped_column(Text, nullable=False)
    logical_doc_key: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="active")
    access_level: Mapped[str] = mapped_column(Text, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    source_format: Mapped[str] = mapped_column(Text, nullable=False, server_default="markdown")
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )


class Chunk(Base):
    """Searchable document chunk holding pgvector embedding and generated tsvector."""

    __tablename__ = "chunks"
    __table_args__ = (
        CheckConstraint(_ACCESS_LEVEL_CHECK, name="ck_chunks_access_level"),
        UniqueConstraint("document_id", "chunk_index", name="uq_chunks_document_index"),
        Index(
            "ix_chunks_tenant_access_active",
            "tenant_id",
            "access_level",
            "is_active",
        ),
        Index(
            "ix_chunks_tsv_gin",
            "tsv",
            postgresql_using="gin",
        ),
        Index(
            "ix_chunks_embedding_hnsw_active",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_where=text("is_active = true"),
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    tenant_id: Mapped[str] = mapped_column(Text, nullable=False)
    access_level: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    section_breadcrumb: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )
    page_num: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', coalesce(section_breadcrumb, '') || ' ' || content)",
            persisted=True,
        ),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    document: Mapped[Document] = relationship(back_populates="chunks")


class QueryLog(Base):
    """Per-query audit and telemetry log protected by the same RLS contract."""

    __tablename__ = "query_logs"
    __table_args__ = (
        CheckConstraint(_ACCESS_LEVEL_CHECK, name="ck_query_logs_access_level"),
        Index("ix_query_logs_tenant_created", "tenant_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    trace_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    tenant_id: Mapped[str] = mapped_column(Text, nullable=False)
    principal_sub: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False)
    access_level: Mapped[str] = mapped_column(Text, nullable=False)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    abstained: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    top_rerank_prob: Mapped[float | None] = mapped_column(Float, nullable=True)
    latencies_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    token_usage_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
