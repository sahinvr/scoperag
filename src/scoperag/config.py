"""Environment-backed configuration settings for ScopeRAG."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_DEV_JWT_SECRET = "dev-only-change-me-in-production-min-32-bytes"


class Settings(BaseSettings):
    """Application settings loaded from environment variables (SCOPERAG_*)."""

    model_config = SettingsConfigDict(
        env_prefix="SCOPERAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_version: str = "0.1.6"
    database_url: str = "postgresql+asyncpg://scoperag_app:scoperag_app_dev@localhost:5432/scoperag"
    admin_database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/scoperag"

    jwt_secret: str = DEFAULT_DEV_JWT_SECRET
    jwt_algorithm: str = "HS256"
    require_production_secret: bool = False

    demo_mode: bool = False
    demo_read_only: bool = True
    demo_tenant_id: str = "demo"
    demo_token_ttl_seconds: int = Field(default=3600, ge=60, le=86400)

    llm_provider: Literal["extractive", "gemini", "openai_compat"] = "extractive"
    llm_api_key: str | None = None
    llm_model: str = "gemini-2.5-flash"
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)

    abstention_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    rerank_top_n: int | None = Field(default=None, ge=1, le=100)
    hnsw_iterative_scan: Literal["off", "relaxed_order", "strict_order"] = "relaxed_order"

    rate_limit_per_minute: int = Field(default=15, ge=1)
    daily_llm_quota: int = Field(default=200, ge=0)
    max_ingest_bytes: int = Field(default=5 * 1024 * 1024, ge=1024)
    trust_proxy_headers: bool = False

    pool_size: int = Field(default=5, ge=1)
    max_overflow: int = Field(default=10, ge=0)
