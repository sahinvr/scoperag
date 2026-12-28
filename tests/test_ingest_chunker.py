"""Unit tests for Markdown/text/PDF parsers and structure-aware token-bounded chunker."""

from __future__ import annotations

import pytest

from scoperag.constants import MAX_CHUNK_TOKENS
from scoperag.ingest.chunker import (
    HfTokenCounter,
    WhitespaceTokenCounter,
    chunk_document,
    format_chunk_for_embedding,
)
from scoperag.ingest.parsers import (
    compute_content_sha256,
    parse_document,
    parse_markdown,
    parse_pdf_bytes,
    parse_text,
)


def _build_minimal_pdf(pages: list[str]) -> bytes:
    """Build a valid multi-page text PDF in memory without external PDF generators."""
    objects: list[bytes] = []
    # Object 1: Catalog, Object 2: Pages (placeholder), Object 3: Font
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    page_obj_ids: list[int] = []
    objects.append(b"")  # placeholder for obj 2
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    next_id = 4
    for text in pages:
        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream\nendobj\n"
        )
        page_def = (
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n"
        )
        objects.append(page_def.encode("ascii"))
        page_obj_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects[1] = (
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_ids)} >>\nendobj\n".encode(
            "ascii"
        )
    )

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    trailer = f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    buf.extend(trailer.encode("ascii"))
    return bytes(buf)


def test_compute_content_sha256_normalizes_crlf_and_trailing_whitespace() -> None:
    lf = "# Title\nHello world\n"
    crlf = "# Title\r\nHello world\r\n   \r\n"
    assert compute_content_sha256(lf) == compute_content_sha256(crlf)
    assert len(compute_content_sha256(lf)) == 64


def test_parse_markdown_breadcrumbs_skip_empty_wrappers_and_ignore_code_hashes() -> None:
    md = """# Service Runbook

## Recovery Steps

### ERR-4092 Retry Loop
When ERR-4092 occurs, inspect the dead-letter queue first.

```bash
# This comment must NOT become a heading!
kubectl rollout restart deploy/payments
```
"""
    parsed = parse_markdown(md, title="Service Runbook")
    assert parsed.source_format == "markdown"
    assert len(parsed.sections) == 1
    sec = parsed.sections[0]
    assert sec.section_breadcrumb == "Service Runbook > Recovery Steps > ERR-4092 Retry Loop"
    assert "# This comment must NOT become a heading!" in sec.text
    assert sec.page_num is None


def test_parse_markdown_without_headings_and_errors() -> None:
    parsed = parse_markdown("Plain body without any heading.", title="Quick Note")
    assert len(parsed.sections) == 1
    assert parsed.sections[0].section_breadcrumb == "Quick Note"

    with pytest.raises(ValueError, match="blank"):
        parse_markdown("   \n  ", title="Empty")

    with pytest.raises(ValueError, match="no body text"):
        parse_markdown("# Heading Only\n## Subheading Only\n", title="Empty")


def test_parse_text_and_pdf_multipage() -> None:
    txt = parse_text("Line one.\r\nLine two.\r\n", title="Notes")
    assert txt.source_format == "text"
    assert txt.sections[0].section_breadcrumb == "Notes"

    with pytest.raises(ValueError, match="blank"):
        parse_text("   ", title="Notes")

    pdf_bytes = _build_minimal_pdf(["Hello ScopeRAG page one.", "Second page content here."])
    parsed_pdf = parse_document(pdf_bytes, title="Policy PDF", source_format="pdf")
    assert parsed_pdf.source_format == "pdf"
    assert len(parsed_pdf.sections) == 2
    assert parsed_pdf.sections[0].page_num == 1
    assert parsed_pdf.sections[1].page_num == 2
    assert parsed_pdf.sections[0].section_breadcrumb == "Policy PDF > Page 1"
    assert "page one" in parsed_pdf.sections[0].text

    blank_pdf = _build_minimal_pdf(["   "])
    with pytest.raises(ValueError, match="no extractable text layer"):
        parse_pdf_bytes(blank_pdf, title="Blank")

    with pytest.raises(TypeError, match="requires bytes"):
        parse_document("not bytes", title="Bad", source_format="pdf")

    with pytest.raises(TypeError, match="requires str"):
        parse_document(b"bytes", title="Bad", source_format="markdown")


def test_chunk_document_respects_heading_boundaries_and_max_tokens() -> None:
    long_sec_a = " ".join(f"Alpha sentence number {i} documents retry policies." for i in range(60))
    long_sec_b = " ".join(f"Beta sentence number {i} covers audit retention." for i in range(40))
    md = f"# Alpha\n{long_sec_a}\n\n# Beta\n{long_sec_b}\n"
    parsed = parse_markdown(md, title="Handbook")
    counter = WhitespaceTokenCounter()

    drafts = chunk_document(parsed, token_counter=counter, max_tokens=160, overlap_tokens=24)
    assert len(drafts) >= 4

    for idx, draft in enumerate(drafts):
        assert draft.chunk_index == idx
        formatted = format_chunk_for_embedding(draft.section_breadcrumb, draft.content)
        assert counter.count_tokens(formatted) <= 160
        assert draft.token_count == counter.count_tokens(formatted)

    alpha_chunks = [c for c in drafts if "Alpha" in c.section_breadcrumb]
    beta_chunks = [c for c in drafts if "Beta" in c.section_breadcrumb]
    assert alpha_chunks and beta_chunks
    assert all("Beta" not in c.content for c in alpha_chunks)
    assert all("Alpha" not in c.content for c in beta_chunks)


def test_chunk_document_splits_oversized_code_with_balanced_fences() -> None:
    code_lines = [f"value_{i} = process_item(item_id={i}, retry=True)" for i in range(45)]
    md = "# Code Example\n```python\n" + "\n".join(code_lines) + "\n```\n"
    parsed = parse_markdown(md, title="SDK")
    counter = WhitespaceTokenCounter()

    drafts = chunk_document(parsed, token_counter=counter, max_tokens=120, overlap_tokens=16)
    assert len(drafts) >= 2
    for draft in drafts:
        assert draft.content.startswith("```python\n")
        assert draft.content.endswith("\n```")
        assert draft.token_count <= 120


def test_chunk_document_splits_oversized_table_and_repeats_header() -> None:
    header = "| Code | Description | Action |"
    sep = "| --- | --- | --- |"
    rows = [
        f"| ERR-{4000 + i} | Timeout waiting for upstream node {i} | Retry with backoff |"
        for i in range(25)
    ]
    md = "# Error Table\n" + "\n".join([header, sep, *rows]) + "\n"
    parsed = parse_markdown(md, title="Errors")
    counter = WhitespaceTokenCounter()

    drafts = chunk_document(parsed, token_counter=counter, max_tokens=120, overlap_tokens=16)
    assert len(drafts) >= 2
    for draft in drafts:
        lines = draft.content.split("\n")
        assert lines[0] == header
        assert lines[1] == sep
        assert draft.token_count <= 120


def test_chunk_document_truncates_huge_breadcrumb_and_validates_args() -> None:
    huge_heading = " ".join(f"Segment{i}" for i in range(80))
    parsed = parse_markdown(f"# {huge_heading}\nShort body content.", title="Doc")
    counter = WhitespaceTokenCounter()

    drafts = chunk_document(parsed, token_counter=counter, max_tokens=128, overlap_tokens=16)
    assert len(drafts) == 1
    assert drafts[0].token_count <= 128

    with pytest.raises(ValueError, match="max_tokens"):
        chunk_document(parsed, max_tokens=16)
    with pytest.raises(ValueError, match="overlap_tokens"):
        chunk_document(parsed, max_tokens=MAX_CHUNK_TOKENS, overlap_tokens=MAX_CHUNK_TOKENS)


def test_hf_token_counter_adapter() -> None:
    class _FakeEncoding:
        ids = [101, 2001, 2002, 102]

    class _FakeTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool) -> _FakeEncoding:
            assert add_special_tokens is False
            assert text == "hello"
            return _FakeEncoding()

    counter = HfTokenCounter(_FakeTokenizer())
    assert counter.count_tokens("") == 0
    assert counter.count_tokens("hello") == 4


def test_chunk_document_slices_unbreakable_token_after_normal_words_within_cap() -> None:
    class _StrictCharCounter:
        # Simulates a worst-case subword tokenizer where every 2 chars ≈ 1 token.
        def count_tokens(self, text: str) -> int:
            return (len(text) + 1) // 2 if text else 0

    huge_blob = "a/b" * 180  # 540 chars -> 270 tokens
    parsed = parse_markdown(f"# Sec\nshort prefix {huge_blob} tail", title="Doc")
    counter = _StrictCharCounter()

    drafts = chunk_document(parsed, token_counter=counter, max_tokens=64, overlap_tokens=8)
    assert len(drafts) >= 5
    for draft in drafts:
        formatted = format_chunk_for_embedding(draft.section_breadcrumb, draft.content)
        assert counter.count_tokens(formatted) <= 64
        assert draft.token_count <= 64
