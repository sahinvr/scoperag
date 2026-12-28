"""Structure-aware, token-bounded chunker respecting headings, code fences, and tables."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from scoperag.constants import CHUNK_OVERLAP_TOKENS, MAX_CHUNK_TOKENS
from scoperag.ingest.parsers import ParsedDocument, ParsedSection

_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"\S+")


class TokenCounter(Protocol):
    """Protocol for counting tokens in text before embedding/reranking."""

    def count_tokens(self, text: str) -> int: ...


class WhitespaceTokenCounter:
    """Conservative offline token estimator (1.3x whitespace tokens)."""

    def count_tokens(self, text: str) -> int:
        if not text or not text.strip():
            return 0
        words = len(_WORD_RE.findall(text))
        return max(1, math.ceil(words * 1.3))


class HfTokenCounter:
    """Exact token counter backed by a Hugging Face ``tokenizers.Tokenizer``."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        return len(encoding.ids)


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    """Pre-embedding chunk payload produced by the structure-aware chunker."""

    chunk_index: int
    section_breadcrumb: str
    page_num: int | None
    content: str
    token_count: int


@dataclass(frozen=True, slots=True)
class _Block:
    kind: Literal["prose", "code", "table"]
    text: str


def format_chunk_for_embedding(section_breadcrumb: str, content: str) -> str:
    """Format chunk text with its breadcrumb prefix for embedding and token accounting."""
    crumb = section_breadcrumb.strip()
    if not crumb:
        return content
    return f"{crumb}\n\n{content}"


def _fence_closes(line: str, marker: str) -> bool:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return False
    char = marker[0]
    tail = stripped.rstrip()
    return len(tail) >= len(marker) and set(tail) == {char}


def _is_table_start(lines: list[str], idx: int) -> bool:
    if idx + 1 >= len(lines):
        return False
    header = lines[idx]
    sep = lines[idx + 1]
    return "|" in header and _TABLE_SEP_RE.match(sep) is not None


def _split_into_blocks(section_text: str) -> list[_Block]:
    lines = section_text.split("\n")
    blocks: list[_Block] = []
    prose_buf: list[str] = []
    idx = 0

    def _flush_prose() -> None:
        paragraph = "\n".join(prose_buf).strip()
        prose_buf.clear()
        if paragraph:
            blocks.append(_Block(kind="prose", text=paragraph))

    while idx < len(lines):
        line = lines[idx]

        # 1. Fenced code block
        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match is not None:
            _flush_prose()
            marker = fence_match.group(1)
            code_lines = [line]
            idx += 1
            while idx < len(lines):
                code_lines.append(lines[idx])
                if _fence_closes(lines[idx], marker):
                    idx += 1
                    break
                idx += 1
            blocks.append(_Block(kind="code", text="\n".join(code_lines)))
            continue

        # 2. Markdown table
        if _is_table_start(lines, idx):
            _flush_prose()
            table_lines = [lines[idx], lines[idx + 1]]
            idx += 2
            while idx < len(lines) and "|" in lines[idx] and lines[idx].strip():
                table_lines.append(lines[idx])
                idx += 1
            blocks.append(_Block(kind="table", text="\n".join(table_lines)))
            continue

        # 3. Blank line splits prose paragraphs
        if not line.strip():
            _flush_prose()
            idx += 1
            continue

        prose_buf.append(line)
        idx += 1

    _flush_prose()
    return blocks


def _truncate_breadcrumb(
    breadcrumb: str,
    counter: TokenCounter,
    max_tokens: int,
) -> tuple[str, int]:
    """Ensure breadcrumb leaves at least half of ``max_tokens`` (min 64) for body content."""
    clean = breadcrumb.strip()
    if not clean:
        return ("", max_tokens)

    min_body = min(max_tokens, max(64, max_tokens // 2))
    max_crumb_budget = max_tokens - min_body
    overhead = counter.count_tokens(format_chunk_for_embedding(clean, ""))
    if overhead <= max_crumb_budget:
        return (clean, max_tokens - overhead)

    # Progressively drop leading ancestor segments, then trim words if still oversized.
    parts = [p.strip() for p in clean.split(">") if p.strip()]
    while len(parts) > 1:
        parts.pop(0)
        candidate = " > ".join(parts)
        overhead = counter.count_tokens(format_chunk_for_embedding(candidate, ""))
        if overhead <= max_crumb_budget:
            return (candidate, max_tokens - overhead)

    words = parts[0].split() if parts else clean.split()
    kept: list[str] = []
    for word in words:
        trial = " ".join([*kept, word])
        if counter.count_tokens(format_chunk_for_embedding(trial, "")) > max_crumb_budget:
            break
        kept.append(word)

    truncated = " ".join(kept)
    if not truncated:
        return ("", max_tokens)
    overhead = counter.count_tokens(format_chunk_for_embedding(truncated, ""))
    return (truncated, max(1, max_tokens - overhead))


def _split_oversized_code(
    block_text: str,
    counter: TokenCounter,
    body_budget: int,
) -> list[str]:
    lines = block_text.split("\n")
    first_match = _FENCE_OPEN_RE.match(lines[0])
    if first_match is None or len(lines) < 2:
        return _split_by_words(block_text, counter, body_budget)

    marker = first_match.group(1)
    header = lines[0]
    footer = marker
    has_closing = _fence_closes(lines[-1], marker)
    inner_lines = lines[1:-1] if has_closing else lines[1:]

    chunks: list[str] = []
    current: list[str] = []
    wrapper_tokens = counter.count_tokens(f"{header}\n{footer}")
    usable_budget = max(1, body_budget - wrapper_tokens)

    for line in inner_lines:
        candidate = "\n".join([*current, line])
        if current and counter.count_tokens(f"{header}\n{candidate}\n{footer}") > body_budget:
            chunks.append(f"{header}\n" + "\n".join(current) + f"\n{footer}")
            current = []

        if counter.count_tokens(f"{header}\n{line}\n{footer}") > body_budget:
            # Single extremely long code line: fall back to word splitting inside fences.
            for piece in _split_by_words(line, counter, usable_budget):
                chunks.append(f"{header}\n{piece}\n{footer}")
        else:
            current.append(line)

    if current:
        chunks.append(f"{header}\n" + "\n".join(current) + f"\n{footer}")
    return chunks


def _split_oversized_table(
    block_text: str,
    counter: TokenCounter,
    body_budget: int,
) -> list[str]:
    lines = block_text.split("\n")
    if len(lines) <= 2:
        return _split_by_words(block_text, counter, body_budget)

    header_block = f"{lines[0]}\n{lines[1]}"
    data_rows = lines[2:]
    header_tokens = counter.count_tokens(header_block)
    if header_tokens >= body_budget:
        return _split_by_words(block_text, counter, body_budget)

    chunks: list[str] = []
    current_rows: list[str] = []

    for row in data_rows:
        candidate = "\n".join([header_block, *current_rows, row])
        if current_rows and counter.count_tokens(candidate) > body_budget:
            chunks.append("\n".join([header_block, *current_rows]))
            current_rows = []

        single = f"{header_block}\n{row}"
        if counter.count_tokens(single) > body_budget:
            usable = max(1, body_budget - header_tokens)
            for piece in _split_by_words(row, counter, usable):
                chunks.append(f"{header_block}\n{piece}")
        else:
            current_rows.append(row)

    if current_rows:
        chunks.append("\n".join([header_block, *current_rows]))
    return chunks


def _slice_oversized_token(word: str, counter: TokenCounter, body_budget: int) -> list[str]:
    """Deterministically slice an unbreakable token so every piece fits ``<= body_budget``."""
    pieces: list[str] = []
    pos = 0
    length = len(word)
    while pos < length:
        remaining = word[pos:]
        if counter.count_tokens(remaining) <= body_budget:
            pieces.append(remaining)
            break

        # Binary search for the longest prefix within body_budget (at least 1 char).
        low = 1
        high = len(remaining) - 1
        best = 1
        while low <= high:
            mid = (low + high) // 2
            if counter.count_tokens(remaining[:mid]) <= body_budget:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        pieces.append(remaining[:best])
        pos += best
    return pieces


def _split_by_words(text: str, counter: TokenCounter, body_budget: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        if counter.count_tokens(word) > body_budget:
            if current:
                chunks.append(" ".join(current))
                current = []
            chunks.extend(_slice_oversized_token(word, counter, body_budget))
            continue

        trial = " ".join([*current, word])
        if current and counter.count_tokens(trial) > body_budget:
            chunks.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _tail_overlap_units(text: str, counter: TokenCounter, overlap_tokens: int) -> str:
    if overlap_tokens <= 0:
        return ""
    words = text.split()
    kept: list[str] = []
    for word in reversed(words):
        trial = " ".join([word, *kept])
        if kept and counter.count_tokens(trial) > overlap_tokens:
            break
        if not kept and counter.count_tokens(word) > overlap_tokens:
            break
        kept.insert(0, word)
    return " ".join(kept)


def _split_oversized_prose(
    text: str,
    counter: TokenCounter,
    body_budget: int,
    overlap_tokens: int,
) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    units: list[str] = []
    for sentence in sentences:
        if counter.count_tokens(sentence) <= body_budget:
            units.append(sentence)
        else:
            units.extend(_split_by_words(sentence, counter, body_budget))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
            continue
        candidate = f"{current} {unit}"
        if counter.count_tokens(candidate) <= body_budget:
            current = candidate
            continue

        chunks.append(current)
        overlap = _tail_overlap_units(current, counter, min(overlap_tokens, body_budget // 3))
        if overlap and counter.count_tokens(f"{overlap} {unit}") <= body_budget:
            current = f"{overlap} {unit}"
        else:
            current = unit

    if current:
        chunks.append(current)
    return chunks


def _enforce_hard_cap(
    breadcrumb: str,
    content: str,
    counter: TokenCounter,
    max_tokens: int,
) -> list[str]:
    """Final safety pass guaranteeing every emitted chunk satisfies ``<= max_tokens``."""
    formatted = format_chunk_for_embedding(breadcrumb, content)
    if counter.count_tokens(formatted) <= max_tokens:
        return [content]

    overhead = counter.count_tokens(format_chunk_for_embedding(breadcrumb, ""))
    safe_budget = max(1, max_tokens - overhead)
    return _split_by_words(content, counter, safe_budget)


def _chunk_section(
    section: ParsedSection,
    counter: TokenCounter,
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, int | None, str]]:
    breadcrumb, body_budget = _truncate_breadcrumb(section.section_breadcrumb, counter, max_tokens)
    blocks = _split_into_blocks(section.text)
    if not blocks:
        return []

    emitted: list[str] = []
    prose_acc = ""

    def _flush_prose_acc() -> None:
        nonlocal prose_acc
        if prose_acc.strip():
            emitted.append(prose_acc.strip())
        prose_acc = ""

    for block in blocks:
        if block.kind == "prose":
            if counter.count_tokens(block.text) <= body_budget:
                candidate = f"{prose_acc}\n\n{block.text}" if prose_acc else block.text
                if counter.count_tokens(candidate) <= body_budget:
                    prose_acc = candidate
                else:
                    _flush_prose_acc()
                    prose_acc = block.text
            else:
                _flush_prose_acc()
                emitted.extend(
                    _split_oversized_prose(block.text, counter, body_budget, overlap_tokens)
                )
        elif block.kind == "code":
            _flush_prose_acc()
            if counter.count_tokens(block.text) <= body_budget:
                emitted.append(block.text)
            else:
                emitted.extend(_split_oversized_code(block.text, counter, body_budget))
        else:  # table
            _flush_prose_acc()
            if counter.count_tokens(block.text) <= body_budget:
                emitted.append(block.text)
            else:
                emitted.extend(_split_oversized_table(block.text, counter, body_budget))

    _flush_prose_acc()

    final_items: list[tuple[str, int | None, str]] = []
    for text in emitted:
        for safe_text in _enforce_hard_cap(breadcrumb, text, counter, max_tokens):
            if safe_text.strip():
                final_items.append((breadcrumb, section.page_num, safe_text))
    return final_items


def chunk_document(
    parsed: ParsedDocument,
    *,
    token_counter: TokenCounter | None = None,
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> list[ChunkDraft]:
    """Chunk a parsed document with strict breadcrumb-inclusive token bounds."""
    if max_tokens < 32:
        raise ValueError("max_tokens must be at least 32.")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be >= 0 and < max_tokens.")

    counter: TokenCounter = token_counter or WhitespaceTokenCounter()
    drafts: list[ChunkDraft] = []
    chunk_index = 0

    for section in parsed.sections:
        for breadcrumb, page_num, content in _chunk_section(
            section, counter, max_tokens, overlap_tokens
        ):
            token_count = counter.count_tokens(format_chunk_for_embedding(breadcrumb, content))
            drafts.append(
                ChunkDraft(
                    chunk_index=chunk_index,
                    section_breadcrumb=breadcrumb,
                    page_num=page_num,
                    content=content,
                    token_count=token_count,
                )
            )
            chunk_index += 1

    return drafts
