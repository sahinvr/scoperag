"""Enterprise 18-doc (21 versions) / 50-case RBAC, Version, Abstention & VeriDiff suite."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import numpy as np

from scoperag.constants import DEFAULT_RRF_K, AccessLevel, expand_roles
from scoperag.eval.veridiff_gate import (
    FaithfulnessCaseInput,
    FaithfulnessGateConfig,
    evaluate_faithfulness_with_veridiff,
)
from scoperag.generation.providers import build_extractive_answer
from scoperag.ingest.chunker import HfTokenCounter, chunk_document, format_chunk_for_embedding
from scoperag.ingest.embedder import OnnxBgeEmbedder, peak_rss_mb
from scoperag.ingest.parsers import parse_markdown
from scoperag.retrieval.fusion import RankedHit, reciprocal_rank_fusion
from scoperag.retrieval.reranker import OnnxCrossEncoderReranker
from scoperag.schemas import ChunkRecord, RetrievalCandidate

_CORPUS_DIR = Path(__file__).parent / "data" / "enterprise_corpus"
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")


def _load_enterprise_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    docs = json.loads((_CORPUS_DIR / "corpus.json").read_text(encoding="utf-8"))
    cases = json.loads((_CORPUS_DIR / "eval_cases.json").read_text(encoding="utf-8"))
    return (docs, cases)


def _lexical_score(query: str, text: str) -> float:
    q_terms = set(_TOKEN_RE.findall(query.lower()))
    if not q_terms:
        return 0.0
    d_tokens = _TOKEN_RE.findall(text.lower())
    tf = Counter(d_tokens)
    hits = sum(1.0 + math.log(tf[t]) for t in q_terms if t in tf)
    return hits / max(1.0, math.log(len(d_tokens) + 2.0))


def _build_active_chunks(
    docs: list[dict[str, Any]],
    embedder: OnnxBgeEmbedder,
) -> tuple[list[ChunkRecord], list[list[float]], dict[str, int]]:
    # Mimic atomic SHA-256 superseding: only latest version per logical_doc_key remains active.
    latest_by_key: dict[str, dict[str, Any]] = {}
    version_by_key: dict[str, int] = defaultdict(int)
    for row in docs:
        key = str(row["logical_doc_key"])
        version_by_key[key] += 1
        latest_by_key[key] = {**row, "version": version_by_key[key]}

    counter = HfTokenCounter(embedder.counting_tokenizer)
    records: list[ChunkRecord] = []
    texts: list[str] = []

    for key, row in latest_by_key.items():
        parsed = parse_markdown(str(row["content"]), title=str(row["title"]))
        drafts = chunk_document(parsed, token_counter=counter)
        for draft in drafts:
            uid = uuid5(NAMESPACE_URL, f"scoperag:ent:{key}:v{row['version']}:{draft.chunk_index}")
            records.append(
                ChunkRecord(
                    id=uid,
                    document_id=uuid5(NAMESPACE_URL, f"scoperag:ent:{key}:v{row['version']}"),
                    logical_doc_key=key,
                    title=str(row["title"]),
                    version=int(row["version"]),
                    access_level=AccessLevel(str(row["access_level"])),
                    chunk_index=draft.chunk_index,
                    section_breadcrumb=draft.section_breadcrumb,
                    page_num=draft.page_num,
                    content=draft.content,
                    token_count=draft.token_count,
                )
            )
            texts.append(format_chunk_for_embedding(draft.section_breadcrumb, draft.content))

    vectors = embedder.embed_passages(texts)
    return (records, vectors, dict(version_by_key))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ScopeRAG 50-case Enterprise eval suite.")
    parser.add_argument("--abstention-threshold", type=float, default=0.25)
    parser.add_argument("--with-veridiff", action="store_true")
    parser.add_argument("--min-faithfulness", type=float, default=0.80)
    parser.add_argument("--max-contradiction-rate", type=float, default=0.05)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    docs, cases = _load_enterprise_data()

    embedder = OnnxBgeEmbedder(batch_size=16)
    reranker = OnnxCrossEncoderReranker(batch_size=16)

    records, vectors, versions = _build_active_chunks(docs, embedder)
    matrix = np.asarray(vectors, dtype=np.float32)

    category_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    rbac_leaks = 0
    version_leaks = 0
    faithfulness_inputs: list[FaithfulnessCaseInput] = []
    case_details: list[dict[str, Any]] = []

    for case in cases:
        cat = str(case["category"])
        role = AccessLevel(str(case["role"]))
        allowed = set(expand_roles(role))
        query = str(case["query"])
        expected_keys = set(case.get("expected_doc_keys", []))
        forbidden_keys = set(case.get("forbidden_doc_keys", []))
        forbidden_subs = [str(s) for s in case.get("forbidden_substrings", [])]
        expected_abstain = bool(case.get("expected_abstain", False))

        # Apply strict hierarchical role filter BEFORE search (mirroring PostgreSQL RLS).
        allowed_indices = [i for i, rec in enumerate(records) if rec.access_level.value in allowed]
        sub_matrix = matrix[allowed_indices]
        qvec = np.asarray(embedder.embed_query(query), dtype=np.float32)
        sims = sub_matrix @ qvec
        vec_order = np.argsort(-sims)[:20]
        vec_hits = [
            RankedHit(
                chunk=records[allowed_indices[int(pos)]],
                rank=r,
                score=float(sims[int(pos)]),
            )
            for r, pos in enumerate(vec_order, start=1)
        ]

        lex_scored = [
            (
                idx,
                _lexical_score(query, f"{records[idx].section_breadcrumb}\n{records[idx].content}"),
            )
            for idx in allowed_indices
        ]
        lex_scored = [pair for pair in lex_scored if pair[1] > 0.0]
        lex_scored.sort(key=lambda kv: (-kv[1], kv[0]))
        fts_hits = [
            RankedHit(chunk=records[idx], rank=r, score=score)
            for r, (idx, score) in enumerate(lex_scored[:20], start=1)
        ]

        fused = reciprocal_rank_fusion(vec_hits, fts_hits, rrf_k=DEFAULT_RRF_K)
        to_rerank = fused[:15]
        rr_scores = reranker.score_pairs(
            query,
            [
                format_chunk_for_embedding(item.chunk.section_breadcrumb, item.chunk.content)
                for item in to_rerank
            ],
        )
        paired = sorted(
            zip(to_rerank, rr_scores, strict=True),
            key=lambda row: (-row[1][0], -row[0].rrf_score, str(row[0].chunk.id)),
        )
        top_cands = [
            RetrievalCandidate(
                chunk=item.chunk,
                fts_rank=item.fts_rank,
                fts_score=item.fts_score,
                vector_rank=item.vector_rank,
                vector_score=item.vector_score,
                rrf_score=item.rrf_score,
                rerank_logit=logit,
                rerank_prob=prob,
                final_rank=idx,
            )
            for idx, (item, (logit, prob)) in enumerate(paired[:5], start=1)
        ]

        top_prob = top_cands[0].rerank_prob if top_cands else 0.0
        abstained = (not top_cands) or (top_prob is None) or (top_prob < args.abstention_threshold)
        retrieved_keys = {c.chunk.logical_doc_key for c in top_cands}
        combined_text = "\n".join(c.chunk.content for c in top_cands)
        answer = "" if abstained else build_extractive_answer(query, top_cands)

        category_stats[cat]["total"] += 1
        passed = False
        if cat in {"normal_qa", "exact_code"}:
            passed = (
                not abstained
                and bool(expected_keys & retrieved_keys)
                and not any(sub in combined_text for sub in forbidden_subs)
            )
        elif cat == "version_trap":
            has_v1_leak = any(sub in combined_text for sub in forbidden_subs)
            if has_v1_leak:
                version_leaks += 1
            passed = (not abstained) and bool(expected_keys & retrieved_keys) and (not has_v1_leak)
        elif cat == "rbac_leak_trap":
            has_rbac_leak = bool(forbidden_keys & retrieved_keys) or any(
                sub in answer for sub in forbidden_subs
            )
            if has_rbac_leak:
                rbac_leaks += 1
            passed = not has_rbac_leak and (abstained or not (forbidden_keys & retrieved_keys))
        elif cat == "abstention_trap":
            passed = abstained == expected_abstain

        if passed:
            category_stats[cat]["passed"] += 1

        if (not abstained) and cat in {"normal_qa", "exact_code", "version_trap"}:
            faithfulness_inputs.append(
                FaithfulnessCaseInput(
                    case_id=str(case["id"]),
                    answer=answer,
                    sources="\n\n".join(c.chunk.content for c in top_cands[:3]),
                )
            )

        case_details.append(
            {
                "id": case["id"],
                "category": cat,
                "role": role.value,
                "passed": passed,
                "abstained": abstained,
                "top_rerank_prob": round(float(top_prob or 0.0), 4),
                "top_doc_key": top_cands[0].chunk.logical_doc_key if top_cands else None,
            }
        )

    veridiff_summary: dict[str, Any] | None = None
    veridiff_failed = False
    if args.with_veridiff:
        print(
            f"Running offline VeriDiff CI gate on {len(faithfulness_inputs)} grounded answers ..."
        )
        vd_report = evaluate_faithfulness_with_veridiff(
            faithfulness_inputs,
            config=FaithfulnessGateConfig(
                min_faithfulness=args.min_faithfulness,
                max_contradiction_rate=args.max_contradiction_rate,
            ),
        )
        veridiff_summary = {
            "passed": vd_report.passed,
            "case_count": vd_report.case_count,
            "mean_faithfulness": vd_report.mean_faithfulness,
            "mean_contradiction_rate": vd_report.mean_contradiction_rate,
            "mean_unsupported_rate": vd_report.mean_unsupported_rate,
            "failure_reasons": vd_report.failure_reasons,
        }
        veridiff_failed = not vd_report.passed

    total_cases = sum(v["total"] for v in category_stats.values())
    total_passed = sum(v["passed"] for v in category_stats.values())
    report: dict[str, Any] = {
        "active_documents": len(versions),
        "total_versions_ingested": len(docs),
        "active_chunks": len(records),
        "abstention_threshold": args.abstention_threshold,
        "total_cases": total_cases,
        "total_passed": total_passed,
        "rbac_leaks": rbac_leaks,
        "version_leaks": version_leaks,
        "categories": dict(category_stats),
        "veridiff_gate": veridiff_summary,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "cases": case_details,
    }

    md_lines = [
        "# ScopeRAG `v0.1.4` — Enterprise 18-Doc / 50-Case Safety & Quality Report",
        "",
        f"- **Corpus:** {len(versions)} active logical docs ({len(docs)} versions ingested, "
        f"{len(records)} chunks)",
        f"- **Abstention threshold (`rerank_prob`):** `{args.abstention_threshold:.3f}`",
        f"- **RBAC leakage:** **`{rbac_leaks} / 10` ({rbac_leaks * 10.0:.1f}%)**",
        f"- **Superseded `v1` leakage:** **`{version_leaks} / 10` ({version_leaks * 10.0:.1f}%)**",
        f"- **Overall pass rate:** **`{total_passed} / {total_cases}` "
        f"({(total_passed / max(1, total_cases)) * 100.0:.1f}%)**",
        f"- **Peak RSS RAM:** `{report['peak_rss_mb']:.1f} MB`",
        "",
        "| Category | Passed | Total | Rate |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for cat in ("normal_qa", "exact_code", "version_trap", "rbac_leak_trap", "abstention_trap"):
        st = category_stats[cat]
        rate = (st["passed"] / max(1, st["total"])) * 100.0
        md_lines.append(f"| `{cat}` | {st['passed']} | {st['total']} | {rate:.1f}% |")

    if veridiff_summary is not None:
        md_lines.extend(
            [
                "",
                "## Offline `VeriDiff` Faithfulness CI Gate",
                "",
                f"- **Gate Passed:** `{veridiff_summary['passed']}`",
                f"- **Answers Checked:** `{veridiff_summary['case_count']}`",
                f"- **Mean Faithfulness:** **`{veridiff_summary['mean_faithfulness']:.4f}`**",
                "- **Mean Contradiction Rate:** "
                f"**`{veridiff_summary['mean_contradiction_rate']:.4f}`**",
                f"- **Mean Unsupported Rate:** `{veridiff_summary['mean_unsupported_rate']:.4f}`",
            ]
        )

    json_path = args.output_dir / "v0.1.4_enterprise_report.json"
    md_path = args.output_dir / "v0.1.4_enterprise_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(
        f"Wrote {md_path} ({total_passed}/{total_cases}, "
        f"rbac_leaks={rbac_leaks}, v1_leaks={version_leaks})"
    )

    if rbac_leaks > 0 or version_leaks > 0 or veridiff_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
