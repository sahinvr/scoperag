"""Parsers for Markdown, plain text, and text-based PDF documents."""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from pypdf import PdfReader

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True, slots=True)
class ParsedSection:
    """Single structural section preserving heading breadcrumb and optional PDF page."""

    section_breadcrumb: str
    text: str
    page_num: int | None = None


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Parsed document ready for token-bounded chunking and idempotent SHA-256 hashing."""

    title: str
    source_format: Literal["markdown", "text", "pdf"]
    sections: tuple[ParsedSection, ...]
    canonical_text: str
    content_sha256: str


def _normalize_text(text: str) -> str:
    """Normalize Unicode to NFC and unify line endings to LF."""
    normalized = unicodedata.normalize("NFC", text)
    return normalized.replace("\r\n", "\n").replace("\r", "\n")


def compute_content_sha256(text: str) -> str:
    """Return a deterministic lowercase SHA-256 hex digest for normalized document text."""
    canonical = _normalize_text(text).rstrip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _format_breadcrumb(title: str, headings: list[tuple[int, str]]) -> str:
    clean_title = title.strip()
    parts = [heading for _, heading in headings if heading.strip()]
    if not parts:
        return clean_title
    if clean_title and parts[0].casefold() == clean_title.casefold():
        return " > ".join(parts)
    return " > ".join([clean_title, *parts]) if clean_title else " > ".join(parts)


def _fence_closes(line: str, marker: str) -> bool:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return False
    char = marker[0]
    return len(stripped.rstrip()) >= len(marker) and set(stripped.rstrip()) == {char}


def parse_markdown(content: str, *, title: str) -> ParsedDocument:
    """Parse Markdown into heading-scoped sections while respecting fenced code blocks."""
    normalized = _normalize_text(content)
    if not normalized.strip():
        raise ValueError("Markdown content cannot be blank.")

    lines = normalized.split("\n")
    headings: list[tuple[int, str]] = []
    current_lines: list[str] = []
    sections: list[ParsedSection] = []
    fence_marker: str | None = None

    def _flush() -> None:
        body = "\n".join(current_lines).strip()
        current_lines.clear()
        if not body:
            # Skip empty heading-only wrapper stubs when child sections follow.
            return
        sections.append(
            ParsedSection(
                section_breadcrumb=_format_breadcrumb(title, headings),
                text=body,
                page_num=None,
            )
        )

    for line in lines:
        if fence_marker is not None:
            current_lines.append(line)
            if _fence_closes(line, fence_marker):
                fence_marker = None
            continue

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match is not None:
            fence_marker = fence_match.group(1)
            current_lines.append(line)
            continue

        heading_match = _ATX_HEADING_RE.match(line)
        if heading_match is not None:
            _flush()
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, heading_text))
            continue

        current_lines.append(line)

    _flush()

    if not sections:
        raise ValueError("Markdown content contains no body text.")

    canonical = normalized.rstrip()
    return ParsedDocument(
        title=title.strip(),
        source_format="markdown",
        sections=tuple(sections),
        canonical_text=canonical,
        content_sha256=compute_content_sha256(canonical),
    )


def parse_text(content: str, *, title: str) -> ParsedDocument:
    """Parse plain text into a single document section."""
    normalized = _normalize_text(content).strip()
    if not normalized:
        raise ValueError("Text content cannot be blank.")

    clean_title = title.strip()
    return ParsedDocument(
        title=clean_title,
        source_format="text",
        sections=(ParsedSection(section_breadcrumb=clean_title, text=normalized, page_num=None),),
        canonical_text=normalized,
        content_sha256=compute_content_sha256(normalized),
    )


def parse_pdf_bytes(data: bytes, *, title: str) -> ParsedDocument:
    """Extract text page-by-page from a text-based PDF (1-based page numbers)."""
    if not data:
        raise ValueError("PDF payload cannot be empty.")

    reader = PdfReader(io.BytesIO(data))
    clean_title = title.strip()
    sections: list[ParsedSection] = []
    page_texts: list[str] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        normalized_page = _normalize_text(raw_text).strip()
        if not normalized_page:
            continue
        breadcrumb = f"{clean_title} > Page {page_num}" if clean_title else f"Page {page_num}"
        sections.append(
            ParsedSection(
                section_breadcrumb=breadcrumb,
                text=normalized_page,
                page_num=page_num,
            )
        )
        page_texts.append(normalized_page)

    if not sections:
        raise ValueError("PDF contains no extractable text layer.")

    canonical = "\n\n".join(page_texts)
    return ParsedDocument(
        title=clean_title,
        source_format="pdf",
        sections=tuple(sections),
        canonical_text=canonical,
        content_sha256=compute_content_sha256(canonical),
    )


def parse_document(
    content: str | bytes,
    *,
    title: str,
    source_format: Literal["markdown", "text", "pdf"],
) -> ParsedDocument:
    """Dispatch document parsing by declared source format."""
    if source_format == "pdf":
        if not isinstance(content, bytes):
            raise TypeError("PDF source_format requires bytes content.")
        return parse_pdf_bytes(content, title=title)

    if not isinstance(content, str):
        raise TypeError(f"{source_format} source_format requires str content.")

    if source_format == "markdown":
        return parse_markdown(content, title=title)
    return parse_text(content, title=title)
