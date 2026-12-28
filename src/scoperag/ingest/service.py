"""Atomic, idempotent SHA-256 versioned document ingestion service."""

from __future__ import annotations

import asyncio

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from scoperag.constants import EMBEDDING_DIM
from scoperag.db.models import Chunk, Document
from scoperag.ingest.chunker import TokenCounter, chunk_document, format_chunk_for_embedding
from scoperag.ingest.embedder import EmbeddingProvider
from scoperag.ingest.parsers import parse_document
from scoperag.schemas import (
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentStatus,
    Principal,
)


async def ingest_document(
    session: AsyncSession,
    principal: Principal,
    request: DocumentIngestRequest,
    *,
    embedder: EmbeddingProvider,
    token_counter: TokenCounter | None = None,
    pdf_bytes: bytes | None = None,
) -> DocumentIngestResponse:
    """Ingest or atomically supersede a document inside an active ``rls_session``.

    Guarantees:
    - Exact duplicate active documents (matching content SHA-256, title, access level,
      and metadata) return ``no_op=True`` without invoking the embedding model.
    - Updated documents mark the previous active row ``superseded`` and its chunks
      ``is_active=False``, flushing BEFORE inserting the new active row so the
      partial unique index ``uq_documents_one_active_version`` is never violated.
    """
    if embedder.dimension != EMBEDDING_DIM:
        raise ValueError(
            f"Embedder dimension mismatch: expected {EMBEDDING_DIM}, got {embedder.dimension}."
        )

    raw_payload: str | bytes
    if request.source_format == "pdf":
        if pdf_bytes is None:
            raise ValueError("pdf_bytes must be provided when source_format='pdf'.")
        raw_payload = pdf_bytes
    else:
        raw_payload = request.content

    parsed = parse_document(
        raw_payload,
        title=request.title,
        source_format=request.source_format,
    )

    existing_stmt = (
        select(Document)
        .where(
            Document.tenant_id == principal.tenant_id,
            Document.logical_doc_key == request.logical_doc_key,
            Document.status == DocumentStatus.ACTIVE.value,
        )
        .with_for_update()
    )
    existing = (await session.execute(existing_stmt)).scalar_one_or_none()

    if (
        existing is not None
        and existing.content_sha256 == parsed.content_sha256
        and existing.access_level == request.access_level.value
        and existing.title == parsed.title
        and existing.metadata_json == request.metadata_json
    ):
        return DocumentIngestResponse(
            document_id=existing.id,
            logical_doc_key=existing.logical_doc_key,
            version=existing.version,
            status=DocumentStatus.ACTIVE,
            access_level=request.access_level,
            content_sha256=existing.content_sha256,
            chunks_created=0,
            superseded_document_id=None,
            no_op=True,
        )

    # Chunk and embed BEFORE mutating existing rows so embedding failures never
    # leave partial state updates and CPU work does not block the async event loop.
    drafts = chunk_document(parsed, token_counter=token_counter)
    if not drafts:
        raise ValueError("Document produced zero searchable chunks after parsing.")

    texts_to_embed = [
        format_chunk_for_embedding(draft.section_breadcrumb, draft.content) for draft in drafts
    ]
    embeddings = await asyncio.to_thread(embedder.embed_passages, texts_to_embed)
    if len(embeddings) != len(drafts):
        raise ValueError(f"Embedder returned {len(embeddings)} vectors for {len(drafts)} chunks.")
    for vec in embeddings:
        if len(vec) != EMBEDDING_DIM:
            raise ValueError(
                f"Expected embedding vector of length {EMBEDDING_DIM}, got {len(vec)}."
            )

    superseded_id = None
    if existing is not None:
        superseded_id = existing.id
        next_version = existing.version + 1
        existing.status = DocumentStatus.SUPERSEDED.value
        await session.execute(
            update(Chunk)
            .where(Chunk.document_id == existing.id, Chunk.is_active.is_(True))
            .values(is_active=False)
        )
        # Flush BEFORE inserting the replacement active row to satisfy
        # the partial unique index uq_documents_one_active_version.
        await session.flush()
    else:
        max_ver_stmt = select(func.max(Document.version)).where(
            Document.tenant_id == principal.tenant_id,
            Document.logical_doc_key == request.logical_doc_key,
        )
        max_version = (await session.execute(max_ver_stmt)).scalar_one_or_none()
        next_version = int(max_version or 0) + 1

    new_doc = Document(
        tenant_id=principal.tenant_id,
        logical_doc_key=request.logical_doc_key,
        title=parsed.title,
        version=next_version,
        status=DocumentStatus.ACTIVE.value,
        access_level=request.access_level.value,
        content_sha256=parsed.content_sha256,
        source_format=parsed.source_format,
        metadata_json=dict(request.metadata_json),
    )
    session.add(new_doc)
    await session.flush()

    for draft, vec in zip(drafts, embeddings, strict=True):
        session.add(
            Chunk(
                document_id=new_doc.id,
                tenant_id=principal.tenant_id,
                access_level=request.access_level.value,
                is_active=True,
                chunk_index=draft.chunk_index,
                section_breadcrumb=draft.section_breadcrumb,
                page_num=draft.page_num,
                content=draft.content,
                token_count=draft.token_count,
                embedding=vec,
            )
        )
    await session.flush()

    return DocumentIngestResponse(
        document_id=new_doc.id,
        logical_doc_key=new_doc.logical_doc_key,
        version=new_doc.version,
        status=DocumentStatus.ACTIVE,
        access_level=request.access_level,
        content_sha256=new_doc.content_sha256,
        chunks_created=len(drafts),
        superseded_document_id=superseded_id,
        no_op=False,
    )
