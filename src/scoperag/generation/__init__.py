"""Grounded answer generation, citations, abstention gate, and SSE streaming."""

from scoperag.generation.citations import (
    build_citations,
    build_grounded_prompts,
    escape_source_text,
    extract_citation_indices,
    validate_citations,
)
from scoperag.generation.providers import (
    ExtractiveGroundedProvider,
    GeminiRestProvider,
    GenerationResult,
    LLMProvider,
    OpenAICompatProvider,
    build_extractive_answer,
    create_llm_provider,
)
from scoperag.generation.service import (
    ABSTAIN_MESSAGE,
    evaluate_abstention,
    run_query,
    stream_query,
)

__all__ = [
    "ABSTAIN_MESSAGE",
    "ExtractiveGroundedProvider",
    "GeminiRestProvider",
    "GenerationResult",
    "LLMProvider",
    "OpenAICompatProvider",
    "build_citations",
    "build_extractive_answer",
    "build_grounded_prompts",
    "create_llm_provider",
    "escape_source_text",
    "evaluate_abstention",
    "extract_citation_indices",
    "run_query",
    "stream_query",
    "validate_citations",
]
