"""Unit tests for strict Pydantic v2 contracts, constants, and version sync."""

from __future__ import annotations

import tomllib
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from scoperag import __version__
from scoperag.config import Settings
from scoperag.constants import (
    RESERVED_TEST_SEEDS,
    AccessLevel,
    assert_not_reserved_seed,
    expand_roles,
)
from scoperag.schemas import (
    CitationRef,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentStatus,
    Principal,
    QueryRequest,
    QueryResponse,
    RetrievalMode,
    StageLatenciesMs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_version_sync() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project_version = pyproject["project"]["version"]
    assert __version__ == project_version
    assert Settings().app_version == project_version


def test_role_hierarchy_expansion() -> None:
    assert expand_roles(AccessLevel.PUBLIC) == ("public",)
    assert expand_roles(AccessLevel.ENGINEERING) == ("public", "engineering")
    assert expand_roles(AccessLevel.ADMIN) == ("public", "engineering", "admin")


def test_principal_valid_and_computed_roles() -> None:
    principal = Principal(sub="alice", tenant_id="acme_corp-1", role=AccessLevel.ENGINEERING)
    assert principal.allowed_access_levels == ("public", "engineering")


@pytest.mark.parametrize("bad_tenant", ["", "a", "ACME", "-acme", "acme corp", "a" * 64])
def test_principal_rejects_invalid_tenant_id(bad_tenant: str) -> None:
    with pytest.raises(ValidationError):
        Principal(sub="alice", tenant_id=bad_tenant, role=AccessLevel.PUBLIC)


def test_strict_models_forbid_extra_and_are_frozen() -> None:
    principal = Principal(sub="alice", tenant_id="acme", role=AccessLevel.PUBLIC)
    with pytest.raises(ValidationError):
        principal.sub = "bob"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        Principal(sub="alice", tenant_id="acme", role=AccessLevel.PUBLIC, extra_field=1)  # type: ignore[call-arg]


def test_reserved_seed_guard() -> None:
    for seed in RESERVED_TEST_SEEDS:
        with pytest.raises(ValueError, match="reserved"):
            assert_not_reserved_seed(seed)

    assert_not_reserved_seed(101)


def test_domain_schemas_roundtrip() -> None:
    req = DocumentIngestRequest(
        logical_doc_key="policy/refund",
        title="Refund Policy",
        content="# Refunds\n14 days.",
        access_level=AccessLevel.PUBLIC,
    )
    assert req.source_format == "markdown"

    doc_id = uuid4()
    resp = DocumentIngestResponse(
        document_id=doc_id,
        logical_doc_key=req.logical_doc_key,
        version=2,
        status=DocumentStatus.ACTIVE,
        access_level=AccessLevel.PUBLIC,
        content_sha256="a" * 64,
        chunks_created=3,
    )
    assert resp.version == 2
    assert resp.no_op is False

    query = QueryRequest(query="What is the refund window?", mode=RetrievalMode.HYBRID_RERANK)
    assert query.top_k == 5
    assert query.stream is False

    citation = CitationRef(
        citation_index=1,
        chunk_id=uuid4(),
        document_id=doc_id,
        logical_doc_key="policy/refund",
        title="Refund Policy",
        version=2,
        section_breadcrumb="Refunds",
        page_num=1,
        excerpt="14 days.",
    )
    qresp = QueryResponse(
        trace_id="trace-1",
        answer="14 days [1].",
        citations=[citation],
        latencies_ms=StageLatenciesMs(embed_ms=10.0, search_ms=5.0, rerank_ms=12.0, total_ms=27.0),
    )
    assert qresp.citations[0].citation_index == 1
    assert qresp.abstained is False
