"""Unit tests for HS256 JWT auth, proxy IP extraction, rate limiter, and UTC daily quota."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import jwt
import pytest
from starlette.requests import Request

from scoperag.api.auth import (
    AuthError,
    create_access_token,
    decode_access_token,
    extract_client_ip,
)
from scoperag.api.limits import DailyQuotaTracker, SlidingWindowRateLimiter
from scoperag.constants import AccessLevel
from scoperag.schemas import Principal

_SECRET = "test-secret-with-at-least-32-characters!"


def test_jwt_roundtrip_and_tamper_guards() -> None:
    principal = Principal(sub="eng-1", tenant_id="acme", role=AccessLevel.ENGINEERING)
    token = create_access_token(principal, secret=_SECRET, ttl_seconds=300, read_only=True)
    ctx = decode_access_token(token, secret=_SECRET)
    assert ctx.principal == principal
    assert ctx.read_only is True

    with pytest.raises(AuthError, match="Invalid or expired"):
        decode_access_token(token, secret="wrong-secret-with-at-least-32-chars!!")

    expired = jwt.encode(
        {
            "sub": "eng-1",
            "tenant_id": "acme",
            "role": "engineering",
            "exp": int((datetime.now(UTC) - timedelta(seconds=10)).timestamp()),
        },
        _SECRET,
        algorithm="HS256",
    )
    with pytest.raises(AuthError, match="Invalid or expired"):
        decode_access_token(expired, secret=_SECRET)

    unsigned = jwt.encode(
        {
            "sub": "eng-1",
            "tenant_id": "acme",
            "role": "admin",
            "exp": int((datetime.now(UTC) + timedelta(minutes=5)).timestamp()),
        },
        "",
        algorithm="none",
    )
    with pytest.raises(AuthError, match="Invalid or expired"):
        decode_access_token(unsigned, secret=_SECRET)

    bad_ro = jwt.encode(
        {
            "sub": "eng-1",
            "tenant_id": "acme",
            "role": "public",
            "read_only": "yes",
            "exp": int((datetime.now(UTC) + timedelta(minutes=5)).timestamp()),
        },
        _SECRET,
        algorithm="HS256",
    )
    with pytest.raises(AuthError, match="boolean"):
        decode_access_token(bad_ro, secret=_SECRET)

    bad_tenant = jwt.encode(
        {
            "sub": "eng-1",
            "tenant_id": "INVALID TENANT",
            "role": "public",
            "exp": int((datetime.now(UTC) + timedelta(minutes=5)).timestamp()),
        },
        _SECRET,
        algorithm="HS256",
    )
    with pytest.raises(AuthError, match="Invalid principal claims"):
        decode_access_token(bad_tenant, secret=_SECRET)

    with pytest.raises(ValueError, match="at least 16"):
        create_access_token(principal, secret="short")


def test_extract_client_ip_proxy_header_opt_in() -> None:
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [(b"x-forwarded-for", b"1.2.3.4, 203.0.113.10")],
        "client": ("127.0.0.1", 55555),
    }
    req = Request(scope)
    assert extract_client_ip(req, trust_proxy_headers=False) == "127.0.0.1"
    # Rightmost entry appended by the trusted edge proxy prevents spoofing the leftmost value.
    assert extract_client_ip(req, trust_proxy_headers=True) == "203.0.113.10"

    blank_scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [(b"x-forwarded-for", b" ,  , ")],
        "client": ("127.0.0.1", 55555),
    }
    assert extract_client_ip(Request(blank_scope), trust_proxy_headers=True) == "127.0.0.1"


def test_sliding_window_rate_limiter_and_daily_quota() -> None:
    now = 100.0
    limiter = SlidingWindowRateLimiter(2, window_seconds=60.0, clock=lambda: now)
    assert limiter.check("ip1") == (True, 0)
    now = 110.0
    assert limiter.check("ip1") == (True, 0)
    allowed, retry = limiter.check("ip1")
    assert allowed is False
    assert retry == 50

    now = 161.0  # first hit expired
    assert limiter.check("ip1") == (True, 0)

    with pytest.raises(ValueError, match="limit_per_window"):
        SlidingWindowRateLimiter(0)
    with pytest.raises(ValueError, match="max_buckets"):
        SlidingWindowRateLimiter(2, max_buckets=0)

    # Hard cap protects memory under unique-IP floods inside a single window.
    bounded = SlidingWindowRateLimiter(2, window_seconds=60.0, max_buckets=5, clock=lambda: now)
    for i in range(50):
        assert bounded.check(f"198.51.100.{i}") == (True, 0)
    assert len(bounded._buckets) <= 5

    day = date(2026, 12, 28)
    quota = DailyQuotaTracker(2, date_provider=lambda: day)
    assert quota.remaining() == 2
    assert quota.try_consume() is True
    assert quota.try_consume() is True
    assert quota.try_consume() is False
    assert quota.remaining() == 0

    day = date(2026, 12, 29)
    assert quota.remaining() == 2
    assert quota.try_consume() is True
