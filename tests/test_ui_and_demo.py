"""Unit tests for the zero-Node Web UI, strict CSP, GET /v1/documents, and demo seeder."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from scoperag.api.app import create_app
from scoperag.api.auth import create_access_token
from scoperag.config import Settings
from scoperag.constants import AccessLevel
from scoperag.demo import load_demo_corpus, seed_demo_corpus
from scoperag.schemas import DocumentIngestResponse, DocumentStatus, Principal

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeResult:
    def __init__(self, rows: list[Any] | None = None, scalar: Any = None) -> None:
        self._rows = rows or []
        self._scalar = scalar

    def all(self) -> list[Any]:
        return self._rows

    def scalar_one_or_none(self) -> Any:
        return self._scalar


class _FakeSession:
    def __init__(self, execute_handler: Any) -> None:
        self._execute_handler = execute_handler

    async def execute(self, stmt: Any, params: Any = None) -> Any:
        return self._execute_handler(stmt, params)


def _make_fake_factory(execute_handler: Any) -> Any:
    def _factory() -> Any:
        @asynccontextmanager
        async def _ctx() -> Any:
            yield _FakeSession(execute_handler)

        return _ctx()

    return _factory


def _build_test_settings() -> Settings:
    return Settings(
        jwt_secret="unit-test-secret-key-at-least-32-bytes",
        demo_mode=True,
        demo_tenant_id="demo",
    )


async def test_ui_index_csp_nonce_and_static_assets() -> None:
    app = create_app(settings=_build_test_settings(), engine=SimpleNamespace(dispose=lambda: None))  # type: ignore[arg-type]
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.get("/")
        r2 = await client.get("/")
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert "text/html" in r1.headers["content-type"]
        assert "__CSP_NONCE__" not in r1.text
        assert "__CSS_VER__" not in r1.text
        assert "__JS_VER__" not in r1.text
        assert "__ICON_VER__" not in r1.text
        assert re.search(r"/static/styles\.css\?v=[0-9a-f]{8}", r1.text) is not None
        assert re.search(r"/static/app\.js\?v=[0-9a-f]{8}", r1.text) is not None
        assert re.search(r"/static/favicon\.svg\?v=[0-9a-f]{8}", r1.text) is not None
        assert r1.headers["x-frame-options"] == "DENY"
        assert r1.headers["x-content-type-options"] == "nosniff"
        assert r1.headers["referrer-policy"] == "no-referrer"
        assert r1.headers["cross-origin-opener-policy"] == "same-origin-allow-popups"
        assert r1.headers["cross-origin-resource-policy"] == "same-origin"

        csp1 = r1.headers["content-security-policy"]
        csp2 = r2.headers["content-security-policy"]
        assert "require-trusted-types-for 'script'" in csp1
        assert "object-src 'none'" in csp1
        assert "base-uri 'none'" in csp1
        assert "frame-ancestors 'none'" in csp1

        m1 = re.search(r"'nonce-([^']+)'", csp1)
        m2 = re.search(r"'nonce-([^']+)'", csp2)
        assert m1 is not None and m2 is not None
        assert m1.group(1) != m2.group(1)
        assert f'nonce="{m1.group(1)}"' in r1.text

        css = await client.get("/static/styles.css")
        assert css.status_code == 200
        assert "text/css" in css.headers["content-type"]
        assert css.headers["x-content-type-options"] == "nosniff"

        js = await client.get("/static/app.js")
        assert js.status_code == 200
        assert "javascript" in js.headers["content-type"]

        svg = await client.get("/static/favicon.svg")
        assert svg.status_code == 200
        assert "image/svg+xml" in svg.headers["content-type"]

        assert (await client.get("/static/unknown.js")).status_code == 404
        assert (await client.get("/static/..%2F..%2Fetc%2Fpasswd")).status_code == 404


def test_ui_app_js_has_no_dangerous_dom_sinks() -> None:
    app_js = (REPO_ROOT / "src" / "scoperag" / "ui" / "static" / "app.js").read_text(
        encoding="utf-8"
    )
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in app_js, f"Dangerous DOM sink found in app.js: {sink}"


def test_ui_access_gate_markup_csp_hygiene_and_css_guards() -> None:
    index_html = (REPO_ROOT / "src" / "scoperag" / "ui" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    styles_css = (REPO_ROOT / "src" / "scoperag" / "ui" / "static" / "styles.css").read_text(
        encoding="utf-8"
    )

    for marker in (
        'id="access-gate"',
        'id="iso-stage"',
        'data-layer="public"',
        'data-layer="engineering"',
        'data-layer="admin"',
        'id="gate-jwt-form"',
        'id="gate-return-btn"',
        'id="audit-btn"',
        'id="audit-dialog"',
        'id="diff-panel"',
    ):
        assert marker in index_html, f"Missing expected access-gate marker: {marker}"

    assert re.search(r"\bstyle\s*=", index_html, flags=re.IGNORECASE) is None

    for selector in (".iso-stack", ".iso-layer", "is-tilting", "@media (prefers-reduced-motion:"):
        assert selector in styles_css, f"Missing expected CSS rule: {selector}"

    app_js = (REPO_ROOT / "src" / "scoperag" / "ui" / "static" / "app.js").read_text(
        encoding="utf-8"
    )
    assert "syncRoleSwitcherAvailability" in app_js


def test_packaged_demo_corpus_matches_benchmark_corpus() -> None:
    bench_corpus = json.loads(
        (REPO_ROOT / "benchmarks" / "data" / "enterprise_corpus" / "corpus.json").read_text(
            encoding="utf-8"
        )
    )
    packaged = load_demo_corpus()
    assert packaged == bench_corpus
    assert len(packaged) == 21
    assert len({row["logical_doc_key"] for row in packaged}) == 18


async def test_list_documents_auth_and_serialization(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _build_test_settings()
    doc_active = SimpleNamespace(
        id=uuid4(),
        logical_doc_key="policy/refund",
        title="Refund Policy",
        version=2,
        status=DocumentStatus.ACTIVE.value,
        access_level=AccessLevel.PUBLIC.value,
        source_format="markdown",
    )
    doc_old = SimpleNamespace(
        id=uuid4(),
        logical_doc_key="policy/refund",
        title="Refund Policy",
        version=1,
        status=DocumentStatus.SUPERSEDED.value,
        access_level=AccessLevel.PUBLIC.value,
        source_format="markdown",
    )

    @asynccontextmanager
    async def _fake_rls_session(_factory: Any, _principal: Principal, **_kw: Any) -> Any:
        yield _FakeSession(lambda _stmt, _params: _FakeResult(rows=[(doc_active, 3), (doc_old, 2)]))

    monkeypatch.setattr("scoperag.api.routes.rls_session", _fake_rls_session)

    app = create_app(settings=settings, engine=SimpleNamespace(dispose=lambda: None))  # type: ignore[arg-type]
    token = create_access_token(
        Principal(sub="u1", tenant_id="demo", role=AccessLevel.PUBLIC),
        secret=settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        unauth = await client.get("/v1/documents")
        assert unauth.status_code == 401

        resp = await client.get(
            "/v1/documents?include_superseded=true",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["tenant_id"] == "demo"
        assert data["role"] == "public"
        assert data["allowed_access_levels"] == ["public"]
        assert data["active_count"] == 1
        assert data["total_count"] == 2
        assert [d["version"] for d in data["documents"]] == [2, 1]


async def test_seed_demo_corpus_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    active_shas: dict[str, str] = {}
    ingested_calls: list[tuple[str, str]] = []

    @asynccontextmanager
    async def _fake_rls_session(_factory: Any, _principal: Principal, **_kw: Any) -> Any:
        def _exec(stmt: Any, _params: Any) -> _FakeResult:
            compiled = stmt.compile()
            doc_key = next(
                (v for k, v in compiled.params.items() if "logical_doc_key" in k),
                "",
            )
            return _FakeResult(scalar=active_shas.get(str(doc_key)))

        yield _FakeSession(_exec)

    async def _fake_ingest(
        _session: Any,
        _principal: Principal,
        payload: Any,
        **_kw: Any,
    ) -> DocumentIngestResponse:
        sha = hashlib.sha256(payload.content.encode("utf-8")).hexdigest()
        active_shas[payload.logical_doc_key] = sha
        ingested_calls.append((payload.logical_doc_key, sha))
        return DocumentIngestResponse(
            document_id=uuid4(),
            logical_doc_key=payload.logical_doc_key,
            version=1,
            status=DocumentStatus.ACTIVE,
            access_level=payload.access_level,
            content_sha256=sha,
            chunks_created=2,
            no_op=False,
        )

    monkeypatch.setattr("scoperag.demo.seed.rls_session", _fake_rls_session)
    monkeypatch.setattr("scoperag.demo.seed.ingest_document", _fake_ingest)

    fake_embedder = SimpleNamespace(embed_passages=lambda texts: [[0.0] * 384 for _ in texts])

    first = await seed_demo_corpus(
        _make_fake_factory(lambda _s, _p: _FakeResult()),
        tenant_id="demo",
        embedder=fake_embedder,
    )
    assert first.logical_docs_total == 18
    assert first.versions_ingested == 21
    assert first.logical_docs_skipped == 0
    assert first.chunks_created == 42

    # Second run sees matching active SHA-256 for every logical doc key and skips all 18.
    second = await seed_demo_corpus(
        _make_fake_factory(lambda _s, _p: _FakeResult()),
        tenant_id="demo",
        embedder=fake_embedder,
    )
    assert second.logical_docs_total == 18
    assert second.versions_ingested == 0
    assert second.logical_docs_skipped == 18
    assert second.chunks_created == 0
    assert len(ingested_calls) == 21
