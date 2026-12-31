"""FastAPI application factory and live PostgreSQL RLS health probe."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from scoperag.api.limits import DailyQuotaTracker, SlidingWindowRateLimiter
from scoperag.api.routes import router as v1_router
from scoperag.config import DEFAULT_DEV_JWT_SECRET, Settings
from scoperag.constants import RLS_PROTECTED_TABLES
from scoperag.db.session import create_async_engine_from_settings, create_session_factory
from scoperag.generation.providers import LLMProvider
from scoperag.ingest.embedder import EmbeddingProvider
from scoperag.retrieval.reranker import RerankerProvider
from scoperag.schemas import HealthResponse
from scoperag.ui.routes import router as ui_router

logger = logging.getLogger(__name__)

_PGVECTOR_VERSION_SQL = text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
_ROLE_BYPASSRLS_SQL = text("SELECT rolbypassrls FROM pg_roles WHERE rolname = current_user")
_TABLE_RLS_SQL = text(
    """
    SELECT c.relname
    FROM pg_class AS c
    JOIN pg_namespace AS n ON n.oid = c.relnamespace
    WHERE n.nspname = 'public'
      AND c.relname = ANY(:tables)
      AND c.relrowsecurity IS TRUE
      AND c.relforcerowsecurity IS TRUE
    ORDER BY c.relname
    """
)


async def probe_database_health(
    session_factory: async_sessionmaker[AsyncSession],
    app_version: str,
) -> HealthResponse:
    """Probe database connectivity, pgvector version, and fail-closed RLS status."""
    try:
        async with session_factory() as session:
            await session.execute(text("SELECT 1"))

            pgvector_version = (await session.execute(_PGVECTOR_VERSION_SQL)).scalar_one_or_none()
            bypass_rls = (await session.execute(_ROLE_BYPASSRLS_SQL)).scalar_one_or_none()
            rows = (
                (await session.execute(_TABLE_RLS_SQL, {"tables": list(RLS_PROTECTED_TABLES)}))
                .scalars()
                .all()
            )
    except Exception as exc:
        logger.warning("Database health probe failed: %s", exc)
        return HealthResponse(
            status="degraded",
            version=app_version,
            db_connected=False,
            detail="Database unreachable",
        )

    verified = list(rows)
    all_tables_forced = set(verified) == set(RLS_PROTECTED_TABLES)
    role_is_restricted = bypass_rls is False
    rls_enforced = all_tables_forced and role_is_restricted

    detail: str | None = None
    if pgvector_version is None:
        detail = "pgvector extension not installed"
    elif not role_is_restricted:
        detail = "Current database role has BYPASSRLS enabled"
    elif not all_tables_forced:
        missing = sorted(set(RLS_PROTECTED_TABLES) - set(verified))
        detail = f"Missing FORCE RLS on tables: {', '.join(missing)}"

    healthy = pgvector_version is not None and rls_enforced
    return HealthResponse(
        status="ok" if healthy else "degraded",
        version=app_version,
        db_connected=True,
        pgvector_version=str(pgvector_version) if pgvector_version is not None else None,
        rls_enforced=rls_enforced,
        app_role_bypassrls=bool(bypass_rls) if bypass_rls is not None else None,
        protected_tables_verified=verified,
        detail=detail,
    )


def validate_runtime_security(settings: Settings) -> None:
    """Enforce strong non-default JWT secrets in production deployments."""
    is_default = settings.jwt_secret == DEFAULT_DEV_JWT_SECRET
    is_too_short = len(settings.jwt_secret.encode("utf-8")) < 32
    if is_default or is_too_short:
        msg = (
            "SCOPERAG_JWT_SECRET must be a non-default secret of at least 32 bytes "
            "when SCOPERAG_REQUIRE_PRODUCTION_SECRET=true."
        )
        if settings.require_production_secret:
            raise RuntimeError(msg)
        logger.warning(
            "Using a weak or default SCOPERAG_JWT_SECRET; set a strong 32+ byte secret "
            "and SCOPERAG_REQUIRE_PRODUCTION_SECRET=true in production."
        )


def create_app(
    settings: Settings | None = None,
    *,
    engine: AsyncEngine | None = None,
    embedder: EmbeddingProvider | None = None,
    reranker: RerankerProvider | None = None,
    llm_provider: LLMProvider | None = None,
) -> FastAPI:
    """Create the ScopeRAG FastAPI app instance with managed async engine lifecycle."""
    resolved_settings = settings or Settings()
    validate_runtime_security(resolved_settings)
    owns_engine = engine is None
    db_engine = engine or create_async_engine_from_settings(resolved_settings)
    session_factory = create_session_factory(db_engine)
    rate_limiter = SlidingWindowRateLimiter(resolved_settings.rate_limit_per_minute)
    quota_tracker = DailyQuotaTracker(resolved_settings.daily_llm_quota)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = resolved_settings
        app.state.engine = db_engine
        app.state.session_factory = session_factory
        try:
            yield
        finally:
            try:
                provider = getattr(app.state, "llm_provider", None)
                close_fn = getattr(provider, "aclose", None)
                if callable(close_fn):
                    await close_fn()
            finally:
                if owns_engine:
                    await db_engine.dispose()

    app = FastAPI(
        title="ScopeRAG",
        version=resolved_settings.app_version,
        description=(
            "Production-grade RBAC- and version-aware hybrid RAG engine powered by "
            "PostgreSQL Row-Level Security, pgvector, FTS, and ONNX Runtime."
        ),
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.engine = db_engine
    app.state.session_factory = session_factory
    app.state.embedder = embedder
    app.state.reranker = reranker
    app.state.llm_provider = llm_provider
    app.state.rate_limiter = rate_limiter
    app.state.quota_tracker = quota_tracker

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return await probe_database_health(
            app.state.session_factory,
            resolved_settings.app_version,
        )

    app.include_router(ui_router)
    app.include_router(v1_router)

    return app
