"""Initial ScopeRAG schema with pgvector HNSW, generated tsvector, and fail-closed RLS.

Revision ID: 0001_initial_schema_and_rls
Revises:
Create Date: 2026-12-28 11:20:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema_and_rls"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_EMBEDDING_DIM = 384
_RLS_TABLES = ("documents", "chunks", "query_logs")
_RLS_EXPR = (
    "tenant_id = NULLIF(current_setting('app.current_tenant', true), '') "
    "AND access_level = ANY("
    "string_to_array(COALESCE(current_setting('app.current_roles', true), ''), ',')"
    ")"
)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("logical_doc_key", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("version", sa.Integer(), server_default="1", nullable=False),
        sa.Column("status", sa.Text(), server_default="active", nullable=False),
        sa.Column("access_level", sa.Text(), nullable=False),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("source_format", sa.Text(), server_default="markdown", nullable=False),
        sa.Column(
            "metadata_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("status IN ('active', 'superseded')", name="ck_documents_status"),
        sa.CheckConstraint(
            "access_level IN ('public', 'engineering', 'admin')",
            name="ck_documents_access_level",
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "logical_doc_key",
            "version",
            name="uq_documents_tenant_key_version",
        ),
    )
    op.create_index(
        "uq_documents_one_active_version",
        "documents",
        ["tenant_id", "logical_doc_key"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )
    op.create_index(
        "ix_documents_tenant_access_status",
        "documents",
        ["tenant_id", "access_level", "status"],
    )

    op.create_table(
        "chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("access_level", sa.Text(), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("section_breadcrumb", sa.Text(), server_default="", nullable=False),
        sa.Column("page_num", sa.Integer(), nullable=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("embedding", Vector(_EMBEDDING_DIM), nullable=False),
        sa.Column(
            "tsv",
            postgresql.TSVECTOR(),
            sa.Computed(
                "to_tsvector('english', coalesce(section_breadcrumb, '') || ' ' || content)",
                persisted=True,
            ),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "access_level IN ('public', 'engineering', 'admin')",
            name="ck_chunks_access_level",
        ),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_chunks_document_index"),
    )
    op.create_index(
        "ix_chunks_tenant_access_active",
        "chunks",
        ["tenant_id", "access_level", "is_active"],
    )
    op.create_index(
        "ix_chunks_tsv_gin",
        "chunks",
        ["tsv"],
        postgresql_using="gin",
    )
    op.create_index(
        "ix_chunks_embedding_hnsw_active",
        "chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_where=sa.text("is_active = true"),
    )

    op.create_table(
        "query_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("trace_id", sa.Text(), nullable=False, unique=True),
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("principal_sub", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("access_level", sa.Text(), nullable=False),
        sa.Column("query_text", sa.Text(), nullable=False),
        sa.Column("abstained", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("top_rerank_prob", sa.Float(), nullable=True),
        sa.Column(
            "latencies_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "token_usage_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "access_level IN ('public', 'engineering', 'admin')",
            name="ck_query_logs_access_level",
        ),
    )
    op.create_index(
        "ix_query_logs_tenant_created",
        "query_logs",
        ["tenant_id", "created_at"],
    )

    # Enforce fail-closed Row-Level Security (both USING and WITH CHECK) on ALL tables.
    for table in _RLS_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY {table}_tenant_role_isolation ON {table} "
            f"FOR ALL USING ({_RLS_EXPR}) WITH CHECK ({_RLS_EXPR})"
        )


def downgrade() -> None:
    for table in reversed(_RLS_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {table}_tenant_role_isolation ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")

    op.drop_index("ix_query_logs_tenant_created", table_name="query_logs")
    op.drop_table("query_logs")

    op.drop_index("ix_chunks_embedding_hnsw_active", table_name="chunks")
    op.drop_index("ix_chunks_tsv_gin", table_name="chunks")
    op.drop_index("ix_chunks_tenant_access_active", table_name="chunks")
    op.drop_table("chunks")

    op.drop_index("ix_documents_tenant_access_status", table_name="documents")
    op.drop_index("uq_documents_one_active_version", table_name="documents")
    op.drop_table("documents")
