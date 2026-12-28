"""Hybrid PostgreSQL retrieval (pgvector HNSW + PG FTS tsvector), RRF, and ONNX reranking."""

from scoperag.retrieval.fusion import FusedCandidate, RankedHit, reciprocal_rank_fusion
from scoperag.retrieval.reranker import (
    LexicalTestReranker,
    OnnxCrossEncoderReranker,
    RerankerProvider,
    resolve_reranker_model_files,
    stable_sigmoid,
)
from scoperag.retrieval.retriever import fts_search, retrieve, vector_search

__all__ = [
    "FusedCandidate",
    "LexicalTestReranker",
    "OnnxCrossEncoderReranker",
    "RankedHit",
    "RerankerProvider",
    "fts_search",
    "reciprocal_rank_fusion",
    "resolve_reranker_model_files",
    "retrieve",
    "stable_sigmoid",
    "vector_search",
]
