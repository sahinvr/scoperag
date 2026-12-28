"""Async SQLAlchemy engine setup and connection-pool-safe PostgreSQL RLS sessions."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from scoperag.config import Settings
from scoperag.constants import ALLOWED_ITERATIVE_SCAN_MODES
from scoperag.schemas import Principal

logger = logging.getLogger(__name__)

_SET_TENANT_SQL = text("SELECT set_config('app.current_tenant', :tenant, true)")
_SET_ROLES_SQL = text("SELECT set_config('app.current_roles', :roles, true)")


def create_async_engine_from_settings(settings: Settings) -> AsyncEngine:
    """Create the asyncpg-backed SQLAlchemy engine with conservative pool sizing."""
    return create_async_engine(
        settings.database_url,
        pool_size=settings.pool_size,
        max_overflow=settings.max_overflow,
        pool_pre_ping=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create a typed async session factory."""
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


@asynccontextmanager
async def rls_session(
    session_factory: async_sessionmaker[AsyncSession],
    principal: Principal,
    *,
    iterative_scan: str = "relaxed_order",
) -> AsyncIterator[AsyncSession]:
    """Yield a transaction-scoped session bound to the caller's tenant and roles.

    Security contract:
    - Uses parameterized ``set_config(..., is_local=true)`` inside an explicit
      transaction so context resets automatically on commit/rollback and never
      leaks across pooled asyncpg connections.
    - Applies ``SET LOCAL hnsw.iterative_scan`` strictly from an allowlist inside
      a savepoint so pgvector <0.8 degrades gracefully without aborting the tx.
    """
    if iterative_scan not in ALLOWED_ITERATIVE_SCAN_MODES:
        raise ValueError(
            f"Invalid iterative_scan mode {iterative_scan!r}; "
            f"expected one of {sorted(ALLOWED_ITERATIVE_SCAN_MODES)}."
        )

    roles_csv = ",".join(principal.allowed_access_levels)

    async with session_factory() as session, session.begin():
        await session.execute(_SET_TENANT_SQL, {"tenant": principal.tenant_id})
        await session.execute(_SET_ROLES_SQL, {"roles": roles_csv})

        if iterative_scan != "off":
            try:
                async with session.begin_nested():
                    # PostgreSQL SET LOCAL does not accept bound parameters;
                    # iterative_scan is strictly validated against ALLOWED_ITERATIVE_SCAN_MODES.
                    await session.execute(
                        text(f"SET LOCAL hnsw.iterative_scan = '{iterative_scan}'")
                    )
            except DBAPIError as exc:
                logger.debug(
                    "pgvector hnsw.iterative_scan unsupported in this DB instance: %s",
                    exc,
                )

        yield session
