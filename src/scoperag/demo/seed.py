"""Idempotent CLI and library seeder for the 18-doc (21-version) NovaCloud demo corpus."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections import defaultdict
from importlib import resources
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from scoperag.config import Settings
from scoperag.constants import AccessLevel
from scoperag.db.models import Document
from scoperag.db.session import (
    create_async_engine_from_settings,
    create_session_factory,
    rls_session,
)
from scoperag.ingest.chunker import HfTokenCounter, TokenCounter
from scoperag.ingest.embedder import EmbeddingProvider, OnnxBgeEmbedder
from scoperag.ingest.service import ingest_document
from scoperag.schemas import DocumentIngestRequest, DocumentStatus, Principal, StrictModel


class DemoSeedSummary(StrictModel):
    """Summary returned after seeding the packaged NovaCloud demo corpus."""

    tenant_id: str
    logical_docs_total: int
    versions_ingested: int
    logical_docs_skipped: int
    chunks_created: int


def load_demo_corpus() -> list[dict[str, Any]]:
    """Load the packaged 18-doc (21-version) NovaCloud corpus JSON."""
    raw = (
        resources.files("scoperag.demo")
        .joinpath("novacloud_corpus.json")
        .read_text(encoding="utf-8")
    )
    data: Any = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("Packaged novacloud_corpus.json must be a JSON array.")
    return [dict(item) for item in data]


def _get_token_counter(embedder: EmbeddingProvider) -> TokenCounter | None:
    counting_tok = getattr(embedder, "counting_tokenizer", None)
    if counting_tok is not None:
        return HfTokenCounter(counting_tok)
    return None


async def seed_demo_corpus(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    tenant_id: str = "demo",
    embedder: EmbeddingProvider | None = None,
    iterative_scan: str = "relaxed_order",
) -> DemoSeedSummary:
    """Seed the packaged NovaCloud corpus idempotently through real RLS ingestion.

    Re-running the seeder never creates duplicate ``v3``/``v4`` versions: if the
    currently active row for a ``logical_doc_key`` already matches the SHA-256 of
    that key's latest packaged version, all versions for that key are skipped.
    """
    admin = Principal(sub="demo-seeder", tenant_id=tenant_id, role=AccessLevel.ADMIN)
    rows = load_demo_corpus()

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["logical_doc_key"])].append(row)

    resolved_embedder: EmbeddingProvider | None = embedder
    token_counter: TokenCounter | None = (
        _get_token_counter(resolved_embedder) if resolved_embedder is not None else None
    )

    versions_ingested = 0
    logical_docs_skipped = 0
    chunks_created = 0

    for doc_key, versions in grouped.items():
        latest_content = str(versions[-1]["content"])
        expected_latest_sha = hashlib.sha256(latest_content.encode("utf-8")).hexdigest()

        async with rls_session(
            session_factory,
            admin,
            iterative_scan=iterative_scan,
        ) as session:
            active_sha = (
                await session.execute(
                    select(Document.content_sha256).where(
                        Document.logical_doc_key == doc_key,
                        Document.status == DocumentStatus.ACTIVE.value,
                    )
                )
            ).scalar_one_or_none()

        if active_sha == expected_latest_sha:
            logical_docs_skipped += 1
            continue

        if resolved_embedder is None:
            resolved_embedder = OnnxBgeEmbedder()
            token_counter = _get_token_counter(resolved_embedder)

        for version_row in versions:
            payload = DocumentIngestRequest(
                logical_doc_key=doc_key,
                title=str(version_row["title"]),
                content=str(version_row["content"]),
                source_format="markdown",
                access_level=AccessLevel(str(version_row["access_level"])),
            )
            async with rls_session(
                session_factory,
                admin,
                iterative_scan=iterative_scan,
            ) as session:
                res = await ingest_document(
                    session,
                    admin,
                    payload,
                    embedder=resolved_embedder,
                    token_counter=token_counter,
                )
            if not res.no_op:
                versions_ingested += 1
                chunks_created += res.chunks_created

    return DemoSeedSummary(
        tenant_id=tenant_id,
        logical_docs_total=len(grouped),
        versions_ingested=versions_ingested,
        logical_docs_skipped=logical_docs_skipped,
        chunks_created=chunks_created,
    )


async def _run_cli(tenant_id: str) -> DemoSeedSummary:
    settings = Settings()
    engine = create_async_engine_from_settings(settings)
    factory = create_session_factory(engine)
    try:
        return await seed_demo_corpus(
            factory,
            tenant_id=tenant_id,
            iterative_scan=settings.hnsw_iterative_scan,
        )
    finally:
        await engine.dispose()


def main() -> None:
    """CLI entry point for ``scoperag-seed``."""
    settings = Settings()
    parser = argparse.ArgumentParser(
        description="Idempotently seed the 18-doc (21-version) NovaCloud demo corpus."
    )
    parser.add_argument(
        "--tenant-id",
        default=settings.demo_tenant_id,
        help="Target tenant_id to seed (defaults to SCOPERAG_DEMO_TENANT_ID).",
    )
    args = parser.parse_args()
    summary = asyncio.run(_run_cli(str(args.tenant_id)))
    print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
