"""Environment-backed configuration settings for ScopeRAG."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables (SCOPERAG_*)."""

    model_config = SettingsConfigDict(
        env_prefix="SCOPERAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_version: str = "0.1.0"
    database_url: str = "postgresql+asyncpg://scoperag_app:scoperag_app_dev@localhost:5432/scoperag"
    admin_database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/scoperag"

    jwt_secret: str = "dev-only-change-me-in-production-min-32-bytes"
    jwt_algorithm: str = "HS256"

    demo_mode: bool = False
    demo_read_only: bool = True

    llm_provider: Literal["extractive", "gemini", "openai_compat"] = "extractive"
    hnsw_iterative_scan: Literal["off", "relaxed_order", "strict_order"] = "relaxed_order"

    rate_limit_per_minute: int = Field(default=15, ge=1)
    daily_llm_quota: int = Field(default=200, ge=0)

    pool_size: int = Field(default=5, ge=1)
    max_overflow: int = Field(default=10, ge=0)
