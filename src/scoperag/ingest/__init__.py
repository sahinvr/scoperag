"""Structure-aware ingestion, token-bounded chunking, ONNX embedding, and versioning."""

from scoperag.ingest.chunker import (
    ChunkDraft,
    HfTokenCounter,
    TokenCounter,
    WhitespaceTokenCounter,
    chunk_document,
    format_chunk_for_embedding,
)
from scoperag.ingest.embedder import (
    EmbeddingProvider,
    HashTestEmbedder,
    OnnxBgeEmbedder,
    default_model_cache_dir,
    peak_rss_mb,
    resolve_embedding_model_files,
)
from scoperag.ingest.parsers import (
    ParsedDocument,
    ParsedSection,
    compute_content_sha256,
    parse_document,
    parse_markdown,
    parse_pdf_bytes,
    parse_text,
)
from scoperag.ingest.service import ingest_document

__all__ = [
    "ChunkDraft",
    "EmbeddingProvider",
    "HashTestEmbedder",
    "HfTokenCounter",
    "OnnxBgeEmbedder",
    "ParsedDocument",
    "ParsedSection",
    "TokenCounter",
    "WhitespaceTokenCounter",
    "chunk_document",
    "compute_content_sha256",
    "default_model_cache_dir",
    "format_chunk_for_embedding",
    "ingest_document",
    "parse_document",
    "parse_markdown",
    "parse_pdf_bytes",
    "parse_text",
    "peak_rss_mb",
    "resolve_embedding_model_files",
]
