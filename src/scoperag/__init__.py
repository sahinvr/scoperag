"""ScopeRAG — RBAC- and version-aware hybrid RAG engine."""

from scoperag.constants import AccessLevel
from scoperag.schemas import Principal

__version__ = "0.2.1"

__all__ = ["AccessLevel", "Principal", "__version__"]
