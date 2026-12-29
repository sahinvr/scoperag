"""Async SQLAlchemy engine setup and connection-pool-safe PostgreSQL RLS sessions."""

from __future__ import annotations

import logging
import ssl
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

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


def prepare_asyncpg_url(raw_url: str) -> tuple[str, dict[str, Any]]:
    """Normalize PostgreSQL URLs (including Neon TLS/pooler URLs) for asyncpg.

    - Converts ``postgres://`` and ``postgresql://`` schemes to ``postgresql+asyncpg://``.
    - Strips ``sslmode`` and ``channel_binding`` query params (rejected by asyncpg kwargs)
      and maps ``sslmode`` to ``connect_args['ssl']``.
    - Disables asyncpg prepared-statement caching when connecting via Neon ``-pooler.`` hosts.
    """
    parts = urlsplit(raw_url)
    scheme = parts.scheme
    if scheme in {"postgres", "postgresql"}:
        scheme = "postgresql+asyncpg"

    sslmode: str | None = None
    kept_params: list[tuple[str, str]] = []
    for key, val in parse_qsl(parts.query, keep_blank_values=True):
        lower_key = key.lower()
        if lower_key == "sslmode":
            sslmode = val.lower()
        elif lower_key == "channel_binding":
            continue
        else:
            kept_params.append((key, val))

    connect_args: dict[str, Any] = {}
    if sslmode in {"verify-full", "verify-ca"}:
        connect_args["ssl"] = ssl.create_default_context()
    elif sslmode in {"require", "prefer"}:
        connect_args["ssl"] = "require"
    elif sslmode == "disable":
        connect_args["ssl"] = False

    hostname = (parts.hostname or "").lower()
    if "-pooler." in hostname:
        connect_args["statement_cache_size"] = 0

    normalized = urlunsplit(
        (scheme, parts.netloc, parts.path, urlencode(kept_params), parts.fragment)
    )
    return (normalized, connect_args)


def create_async_engine_from_settings(settings: Settings) -> AsyncEngine:
    """Create the asyncpg-backed SQLAlchemy engine with conservative pool sizing."""
    url, connect_args = prepare_asyncpg_url(settings.database_url)
    return create_async_engine(
        url,
        pool_size=settings.pool_size,
        max_overflow=settings.max_overflow,
        pool_pre_ping=True,
        connect_args=connect_args,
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
