"""ScopeRAG — RBAC- and version-aware hybrid RAG engine."""

from scoperag.constants import AccessLevel
from scoperag.schemas import Principal

__version__ = "0.1.2"

__all__ = ["AccessLevel", "Principal", "__version__"]
