"""Pluggable async httpx LLM providers (Gemini REST, OpenAI-compat, Extractive fallback)."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from scoperag.config import Settings
from scoperag.schemas import RetrievalCandidate

STREAM_USAGE_SINK: ContextVar[dict[str, int] | None] = ContextVar(
    "scoperag_stream_usage", default=None
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\b\d)(?<!\b\d\d)(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Completed text generation payload with normalized token usage."""

    text: str
    provider_name: str
    token_usage: dict[str, int]


class LLMProvider(Protocol):
    """Async generation/streaming provider interface with zero heavy vendor SDKs."""

    @property
    def name(self) -> str: ...

    async def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult: ...

    def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]: ...


def build_extractive_answer(
    query: str,
    candidates: Sequence[RetrievalCandidate],
    *,
    max_sentences: int = 3,
) -> str:
    """Build a deterministic grounded extractive answer citing top retrieved chunks."""
    if not candidates:
        return (
            "I cannot answer this question because the authorized documents do not contain "
            "sufficient evidence."
        )

    query_terms = set(_WORD_RE.findall(query.lower()))
    scored: list[tuple[float, int, str]] = []

    for cit_idx, candidate in enumerate(candidates[:3], start=1):
        sentences = [
            " ".join(s.split())
            for s in _SENTENCE_SPLIT_RE.split(candidate.chunk.content)
            if s.strip()
        ]
        if not sentences:
            continue
        best_sentence = sentences[0]
        best_score = -1.0
        for sentence in sentences:
            terms = set(_WORD_RE.findall(sentence.lower()))
            overlap = len(query_terms & terms) / len(query_terms) if query_terms else 0.0
            if overlap > best_score:
                best_score = overlap
                best_sentence = sentence
        rank_bonus = 0.05 * (3 - cit_idx)
        scored.append((best_score + rank_bonus, cit_idx, best_sentence))

    if not scored:
        top = candidates[0].chunk.content.strip()
        return f"{top[:240]} [1]"

    scored.sort(key=lambda item: (-item[0], item[1]))
    lines = [f"{sentence} [{cit_idx}]" for _, cit_idx, sentence in scored[:max_sentences]]
    return " ".join(lines)


class ExtractiveGroundedProvider:
    """Zero-cost offline extractive synthesizer requiring no API key."""

    def __init__(self, text_override: str | None = None) -> None:
        self._text_override = text_override

    @property
    def name(self) -> str:
        return "extractive"

    async def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        _ = system_prompt
        text = self._text_override if self._text_override is not None else user_prompt
        return GenerationResult(text=text, provider_name=self.name, token_usage={})

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        result = await self.generate(system_prompt, user_prompt)
        words = result.text.split(" ")
        for idx in range(0, len(words), 6):
            chunk = " ".join(words[idx : idx + 6])
            suffix = " " if idx + 6 < len(words) else ""
            yield f"{chunk}{suffix}"


class GeminiRestProvider:
    """Lightweight async httpx client for Gemini REST API (key sent via header)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Gemini API key cannot be blank.")
        self._api_key = api_key.strip()
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                transport=self._transport,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    @property
    def name(self) -> str:
        return f"gemini:{self._model}"

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

    def _payload(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        return "".join(str(part.get("text", "")) for part in parts if "text" in part)

    @staticmethod
    def _extract_usage(data: dict[str, Any]) -> dict[str, int]:
        meta = data.get("usageMetadata") or {}
        usage: dict[str, int] = {}
        if "promptTokenCount" in meta:
            usage["input_tokens"] = int(meta["promptTokenCount"])
        if "candidatesTokenCount" in meta:
            usage["output_tokens"] = int(meta["candidatesTokenCount"])
        return usage

    async def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        url = f"{self._base_url}/models/{self._model}:generateContent"
        client = self._get_client()
        response = await client.post(
            url,
            headers=self._headers(),
            json=self._payload(system_prompt, user_prompt),
        )
        response.raise_for_status()
        data: dict[str, Any] = response.json()

        return GenerationResult(
            text=self._extract_text(data).strip(),
            provider_name=self.name,
            token_usage=self._extract_usage(data),
        )

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        url = f"{self._base_url}/models/{self._model}:streamGenerateContent?alt=sse"
        client = self._get_client()
        async with client.stream(
            "POST",
            url,
            headers=self._headers(),
            json=self._payload(system_prompt, user_prompt),
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                chunk = json.loads(raw)
                usage = self._extract_usage(chunk)
                if usage:
                    sink = STREAM_USAGE_SINK.get()
                    if sink is not None:
                        sink.update(usage)
                text = self._extract_text(chunk)
                if text:
                    yield text


class OpenAICompatProvider:
    """Lightweight async httpx client for OpenAI-compatible chat/completions APIs."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("API key cannot be blank.")
        self._api_key = api_key.strip()
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                transport=self._transport,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    @property
    def name(self) -> str:
        return f"openai_compat:{self._model}"

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

    def _payload(self, system_prompt: str, user_prompt: str, *, stream: bool) -> dict[str, Any]:
        return {
            "model": self._model,
            "temperature": 0.1,
            "stream": stream,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

    async def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        url = f"{self._base_url}/chat/completions"
        client = self._get_client()
        response = await client.post(
            url,
            headers=self._headers(),
            json=self._payload(system_prompt, user_prompt, stream=False),
        )
        response.raise_for_status()
        data: dict[str, Any] = response.json()

        choices = data.get("choices") or []
        text = str((choices[0].get("message") or {}).get("content", "")).strip() if choices else ""
        usage_raw = data.get("usage") or {}
        usage: dict[str, int] = {}
        if "prompt_tokens" in usage_raw:
            usage["input_tokens"] = int(usage_raw["prompt_tokens"])
        if "completion_tokens" in usage_raw:
            usage["output_tokens"] = int(usage_raw["completion_tokens"])
        return GenerationResult(text=text, provider_name=self.name, token_usage=usage)

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        url = f"{self._base_url}/chat/completions"
        client = self._get_client()
        async with client.stream(
            "POST",
            url,
            headers=self._headers(),
            json=self._payload(system_prompt, user_prompt, stream=True),
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                chunk = json.loads(raw)
                usage_raw = chunk.get("usage")
                if isinstance(usage_raw, dict):
                    sink = STREAM_USAGE_SINK.get()
                    if sink is not None:
                        if "prompt_tokens" in usage_raw:
                            sink["input_tokens"] = int(usage_raw["prompt_tokens"])
                        if "completion_tokens" in usage_raw:
                            sink["output_tokens"] = int(usage_raw["completion_tokens"])
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = str((choices[0].get("delta") or {}).get("content", ""))
                if delta:
                    yield delta


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM provider, degrading safely if key is missing."""
    if settings.llm_provider == "gemini" and settings.llm_api_key:
        return GeminiRestProvider(
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "openai_compat" and settings.llm_api_key:
        return OpenAICompatProvider(
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return ExtractiveGroundedProvider()
