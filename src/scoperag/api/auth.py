"""Signed HS256 JWT authentication and read-only demo guardrails."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from fastapi import HTTPException, Request, status
from pydantic import ValidationError

from scoperag.config import Settings
from scoperag.constants import AccessLevel
from scoperag.schemas import Principal, StrictModel

_MIN_SECRET_LENGTH = 16


class AuthError(ValueError):
    """Raised when a bearer token is missing, invalid, expired, or malformed."""


class AuthContext(StrictModel):
    """Verified caller principal and token-level mutation permission."""

    principal: Principal
    read_only: bool = False


def _validate_secret(secret: str) -> None:
    if len(secret) < _MIN_SECRET_LENGTH:
        raise ValueError(f"JWT secret must be at least {_MIN_SECRET_LENGTH} characters.")


def create_access_token(
    principal: Principal,
    *,
    secret: str,
    algorithm: str = "HS256",
    ttl_seconds: int = 3600,
    read_only: bool = False,
) -> str:
    """Issue a signed JWT embedding caller subject, tenant, role, and read-only flag."""
    _validate_secret(secret)
    if algorithm != "HS256":
        raise ValueError(f"Only HS256 is supported, got {algorithm!r}.")
    if ttl_seconds < 1:
        raise ValueError(f"ttl_seconds must be >= 1, got {ttl_seconds}.")

    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": principal.sub,
        "tenant_id": principal.tenant_id,
        "role": principal.role.value,
        "read_only": read_only,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=ttl_seconds)).timestamp()),
    }
    return jwt.encode(payload, secret, algorithm=algorithm)


def decode_access_token(
    token: str,
    *,
    secret: str,
    algorithm: str = "HS256",
) -> AuthContext:
    """Verify and decode a signed JWT into an immutable ``AuthContext``."""
    _validate_secret(secret)
    if algorithm != "HS256":
        raise AuthError(f"Unsupported JWT algorithm configuration: {algorithm!r}.")
    if not token or not token.strip():
        raise AuthError("Bearer token is empty.")

    try:
        payload = jwt.decode(
            token.strip(),
            secret,
            algorithms=[algorithm],
            options={"require": ["exp", "sub", "tenant_id", "role"]},
        )
    except jwt.PyJWTError as exc:
        raise AuthError(f"Invalid or expired token: {exc}") from exc

    raw_read_only = payload.get("read_only", False)
    if not isinstance(raw_read_only, bool):
        raise AuthError("Token claim 'read_only' must be a boolean.")

    try:
        role = AccessLevel(str(payload["role"]))
        principal = Principal(
            sub=str(payload["sub"]),
            tenant_id=str(payload["tenant_id"]),
            role=role,
        )
    except (ValueError, ValidationError) as exc:
        raise AuthError(f"Invalid principal claims: {exc}") from exc

    return AuthContext(principal=principal, read_only=raw_read_only)


def extract_client_ip(request: Request, *, trust_proxy_headers: bool = False) -> str:
    """Extract client IP, honoring ``X-Forwarded-For`` only when explicitly trusted.

    Uses the rightmost entry appended by the trusted edge proxy so callers cannot
    spoof the leftmost value to bypass per-IP rate limiting.
    """
    if trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "").strip()
        if forwarded:
            parts = [part.strip() for part in forwarded.split(",") if part.strip()]
            if parts:
                return parts[-1]
    if request.client is not None and request.client.host:
        return request.client.host
    return "unknown"


def get_auth_context(request: Request) -> AuthContext:
    """FastAPI dependency validating ``Authorization: Bearer <jwt>``."""
    settings: Settings = request.app.state.settings
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Bearer authorization header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return decode_access_token(
            token,
            secret=settings.jwt_secret,
            algorithm=settings.jwt_algorithm,
        )
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def require_write_access(request: Request, auth: AuthContext) -> None:
    """Reject mutations from read-only tokens or read-only demo deployments."""
    settings: Settings = request.app.state.settings
    if auth.read_only:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Token is read-only and cannot modify documents.",
        )
    if (
        settings.demo_mode
        and settings.demo_read_only
        and auth.principal.tenant_id == settings.demo_tenant_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Demo tenant is configured read-only.",
        )
