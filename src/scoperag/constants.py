"""Shared constants, RBAC role hierarchy, and zero-leakage test seed guards."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Final

EMBEDDING_DIM: Final[int] = 384
EMBEDDING_MAX_LENGTH: Final[int] = 512
DEFAULT_EMBEDDING_REPO_ID: Final[str] = "Xenova/bge-small-en-v1.5"
DEFAULT_EMBEDDING_ONNX_FILE: Final[str] = "onnx/model_quantized.onnx"
BGE_QUERY_PREFIX: Final[str] = "Represent this sentence for searching relevant passages: "
DEFAULT_RERANKER_REPO_ID: Final[str] = "Xenova/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_ONNX_FILE: Final[str] = "onnx/model_quantized.onnx"
RERANKER_MAX_LENGTH: Final[int] = 512
DEFAULT_CANDIDATE_MULTIPLIER: Final[int] = 5
DEFAULT_MIN_CANDIDATES: Final[int] = 50
DEFAULT_RERANK_TOP_N: Final[int] = 20
MAX_CHUNK_TOKENS: Final[int] = 384
CHUNK_OVERLAP_TOKENS: Final[int] = 48
DEFAULT_RRF_K: Final[int] = 60

ALLOWED_ITERATIVE_SCAN_MODES: Final[frozenset[str]] = frozenset(
    {"off", "relaxed_order", "strict_order"}
)

RESERVED_TEST_SEEDS: Final[frozenset[int]] = frozenset({42, 43, 44, 45})

TENANT_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}$")

RLS_PROTECTED_TABLES: Final[tuple[str, ...]] = ("documents", "chunks", "query_logs")


class AccessLevel(StrEnum):
    """Hierarchical document/query access levels enforced by PostgreSQL RLS."""

    PUBLIC = "public"
    ENGINEERING = "engineering"
    ADMIN = "admin"


ROLE_HIERARCHY: Final[dict[AccessLevel, tuple[AccessLevel, ...]]] = {
    AccessLevel.PUBLIC: (AccessLevel.PUBLIC,),
    AccessLevel.ENGINEERING: (AccessLevel.PUBLIC, AccessLevel.ENGINEERING),
    AccessLevel.ADMIN: (AccessLevel.PUBLIC, AccessLevel.ENGINEERING, AccessLevel.ADMIN),
}


def expand_roles(role: AccessLevel) -> tuple[str, ...]:
    """Expand a principal role to all allowed access levels (server-side only)."""
    return tuple(level.value for level in ROLE_HIERARCHY[role])


def assert_not_reserved_seed(seed: int) -> None:
    """Prevent accidental calibration or tuning on held-out evaluation seeds."""
    if seed in RESERVED_TEST_SEEDS:
        raise ValueError(
            f"Seed {seed} is reserved for held-out evaluation ({sorted(RESERVED_TEST_SEEDS)}). "
            "Use a dev seed for calibration or parameter tuning."
        )
