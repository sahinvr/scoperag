"""Unit tests for v0.1.6 production hardening, Neon asyncpg URL handling, and deploy artifacts."""

from __future__ import annotations

import ssl
from pathlib import Path
from types import SimpleNamespace

import pytest

from scoperag import __version__
from scoperag.api.app import create_app, validate_runtime_security
from scoperag.config import DEFAULT_DEV_JWT_SECRET, Settings
from scoperag.db.session import prepare_asyncpg_url

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_prepare_asyncpg_url_variants() -> None:
    # Standard Neon direct URL with sslmode + channel_binding
    url, kwargs = prepare_asyncpg_url(
        "postgres://scoperag_app:pw@ep-cool-123.eu-central-1.aws.neon.tech/neondb"
        "?sslmode=require&channel_binding=require&application_name=scoperag"
    )
    assert url.startswith("postgresql+asyncpg://scoperag_app:pw@")
    assert "sslmode" not in url
    assert "channel_binding" not in url
    assert "application_name=scoperag" in url
    assert kwargs == {"ssl": "require"}

    # Neon pooler URL disables asyncpg prepared statement cache
    pool_url, pool_kwargs = prepare_asyncpg_url(
        "postgresql://scoperag_app:pw@ep-cool-123-pooler.eu-central-1.aws.neon.tech/neondb"
        "?sslmode=verify-full"
    )
    assert pool_url.startswith("postgresql+asyncpg://")
    assert isinstance(pool_kwargs["ssl"], ssl.SSLContext)
    assert pool_kwargs["statement_cache_size"] == 0

    # Local plain URL leaves connect_args empty; disable sets ssl=False
    local_url, local_kwargs = prepare_asyncpg_url(
        "postgresql+asyncpg://scoperag_app:pw@localhost:5432/scoperag"
    )
    assert local_url == "postgresql+asyncpg://scoperag_app:pw@localhost:5432/scoperag"
    assert local_kwargs == {}

    _, dis_kwargs = prepare_asyncpg_url(
        "postgresql+asyncpg://scoperag_app:pw@localhost:5432/scoperag?sslmode=disable"
    )
    assert dis_kwargs == {"ssl": False}


def test_validate_runtime_security() -> None:
    # Default dev mode allows default secret without crashing
    validate_runtime_security(
        Settings(jwt_secret=DEFAULT_DEV_JWT_SECRET, require_production_secret=False)
    )

    # Production flag rejects default dev secret
    with pytest.raises(RuntimeError, match="non-default secret"):
        validate_runtime_security(
            Settings(jwt_secret=DEFAULT_DEV_JWT_SECRET, require_production_secret=True)
        )

    # Production flag rejects short secret
    with pytest.raises(RuntimeError, match="at least 32 bytes"):
        validate_runtime_security(Settings(jwt_secret="too-short", require_production_secret=True))

    # Production flag accepts strong 32+ byte secret
    strong = Settings(
        jwt_secret="a-strong-unique-production-secret-at-least-32-bytes",
        require_production_secret=True,
    )
    validate_runtime_security(strong)
    app = create_app(settings=strong, engine=SimpleNamespace(dispose=lambda: None))  # type: ignore[arg-type]
    assert app.version == __version__


def test_deploy_blueprints_and_neon_sql_safety() -> None:
    render_yaml = (REPO_ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "plan: free" in render_yaml
    assert "healthCheckPath: /health" in render_yaml
    assert "SCOPERAG_REQUIRE_PRODUCTION_SECRET" in render_yaml
    assert "SCOPERAG_TRUST_PROXY_HEADERS" in render_yaml
    assert "SCOPERAG_RERANK_TOP_N" in render_yaml
    assert "sync: false" in render_yaml
    assert "AIza" not in render_yaml

    neon_sql = (REPO_ROOT / "docker" / "neon-setup.sql").read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in neon_sql
    assert "CREATE ROLE scoperag_app LOGIN PASSWORD 'CHANGE_ME_STRONG_PASSWORD';" in neon_sql
    assert "rolbypassrls" in neon_sql
    assert "CHANGE_ME_STRONG_PASSWORD" in neon_sql


def test_settings_rerank_top_n_bounds() -> None:
    assert Settings().rerank_top_n is None
    assert Settings(rerank_top_n=8).rerank_top_n == 8
    with pytest.raises(ValueError):
        Settings(rerank_top_n=0)
    with pytest.raises(ValueError):
        Settings(rerank_top_n=101)
