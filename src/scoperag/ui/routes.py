"""FastAPI routes serving the zero-Node split-pane Web UI with strict CSP headers."""

from __future__ import annotations

import hashlib
import secrets
from importlib import resources

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import HTMLResponse, Response

router = APIRouter(include_in_schema=False)

_NONCE_PLACEHOLDER = "__CSP_NONCE__"
_STATIC_ASSETS: dict[str, str] = {
    "styles.css": "text/css; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "favicon.svg": "image/svg+xml",
}


def _read_static_bytes(asset_name: str) -> bytes:
    return resources.files("scoperag.ui.static").joinpath(asset_name).read_bytes()


def _asset_version(asset_name: str) -> str:
    return hashlib.sha256(_read_static_bytes(asset_name)).hexdigest()[:8]


def _build_csp(nonce: str) -> str:
    return "; ".join(
        [
            "default-src 'self'",
            f"script-src 'nonce-{nonce}' 'strict-dynamic'",
            "style-src 'self' https://fonts.googleapis.com",
            "font-src 'self' https://fonts.gstatic.com",
            "img-src 'self' data:",
            "connect-src 'self'",
            "object-src 'none'",
            "base-uri 'none'",
            "frame-ancestors 'none'",
            "form-action 'self'",
            "require-trusted-types-for 'script'",
        ]
    )


@router.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    """Serve the single-page split-pane UI with a fresh per-request CSP nonce."""
    nonce = secrets.token_urlsafe(16)
    template = _read_static_bytes("index.html").decode("utf-8")
    rendered = (
        template.replace(_NONCE_PLACEHOLDER, nonce)
        .replace("__CSS_VER__", _asset_version("styles.css"))
        .replace("__JS_VER__", _asset_version("app.js"))
        .replace("__ICON_VER__", _asset_version("favicon.svg"))
    )
    headers = {
        "Content-Security-Policy": _build_csp(nonce),
        "X-Frame-Options": "DENY",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Cross-Origin-Opener-Policy": "same-origin-allow-popups",
        "Cross-Origin-Resource-Policy": "same-origin",
        "Cache-Control": "no-store",
    }
    return HTMLResponse(content=rendered, headers=headers)


@router.get("/static/{asset_name}")
async def serve_static_asset(asset_name: str) -> Response:
    """Serve allowlisted static assets without directory traversal risk."""
    media_type = _STATIC_ASSETS.get(asset_name)
    if media_type is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Static asset not found.",
        )
    content = _read_static_bytes(asset_name)
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cross-Origin-Resource-Policy": "same-origin",
            "Cache-Control": "public, max-age=300",
        },
    )
