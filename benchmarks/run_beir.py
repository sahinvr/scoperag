"""BEIR 4-way retrieval ablation runner (NFCorpus dev/test, SciFact test, optional FiQA).

Uses ScopeRAG's real quantized ONNX models (`Xenova/bge-small-en-v1.5` and
`Xenova/ms-marco-MiniLM-L-6-v2`) and real `reciprocal_rank_fusion`.
In `--backend inmemory` mode, the sparse baseline is clearly labeled as an
in-memory TF-IDF lexical baseline (live PostgreSQL 16 `PG FTS (tsvector)` +
`pgvector` HNSW + RLS is verified separately via CI integration tests).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import numpy.typing as npt

from scoperag.constants import (
    DEFAULT_RRF_K,
    AccessLevel,
    assert_not_reserved_seed,
)
from scoperag.eval.metrics import (
    calibrate_abstention_threshold,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from scoperag.ingest.embedder import OnnxBgeEmbedder, peak_rss_mb
from scoperag.retrieval.fusion import RankedHit, reciprocal_rank_fusion
from scoperag.retrieval.reranker import OnnxCrossEncoderReranker
from scoperag.schemas import ChunkRecord

_BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CACHE_ROOT = Path.home() / ".cache" / "scoperag" / "beir"
_DEV_CALIBRATION_SEED = 101


@dataclass(frozen=True, slots=True)
class BeirDataset:
    name: str
    doc_ids: list[str]
    doc_texts: list[str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


class _InMemoryTfIdfIndex:
    """Simple, transparent in-memory TF-IDF lexical index for local BEIR ablation."""

    def __init__(self, doc_ids: list[str], doc_texts: list[str]) -> None:
        self._doc_ids = doc_ids
        self._postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        df: Counter[str] = Counter()
        doc_tfs: list[Counter[str]] = []
        doc_lens: list[int] = []

        for text in doc_texts:
            tokens = _TOKEN_RE.findall(text.lower())
            tf = Counter(tokens)
            doc_tfs.append(tf)
            doc_lens.append(max(1, len(tokens)))
            for term in tf:
                df[term] += 1

        n_docs = len(doc_ids)
        self._idf: dict[str, float] = {
            term: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0 for term, count in df.items()
        }
        avg_len = sum(doc_lens) / max(1, n_docs)

        for idx, (tf, dlen) in enumerate(zip(doc_tfs, doc_lens, strict=True)):
            norm = 1.0 + 0.5 * ((dlen / avg_len) - 1.0)
            for term, count in tf.items():
                weight = (1.0 + math.log(count)) * self._idf[term] / max(0.5, norm)
                self._postings[term].append((idx, weight))

    def search(self, query: str, limit: int = 50) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(_TOKEN_RE.findall(query.lower())):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for doc_idx, weight in self._postings[term]:
                scores[doc_idx] += weight * idf
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:limit]


def _download_beir(dataset_name: str, cache_root: Path) -> Path:
    dataset_dir = cache_root / dataset_name
    if (dataset_dir / "corpus.jsonl").is_file():
        return dataset_dir

    cache_root.mkdir(parents=True, exist_ok=True)
    zip_path = cache_root / f"{dataset_name}.zip"
    url = f"{_BEIR_BASE_URL}/{dataset_name}.zip"
    print(f"Downloading BEIR dataset '{dataset_name}' from {url} ...")
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(cache_root)
    zip_path.unlink(missing_ok=True)
    return dataset_dir


def _load_beir_split(dataset_name: str, split: str, cache_root: Path) -> BeirDataset:
    dataset_dir = _download_beir(dataset_name, cache_root)
    doc_ids: list[str] = []
    doc_texts: list[str] = []
    with (dataset_dir / "corpus.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            title = str(row.get("title", "")).strip()
            text = str(row.get("text", "")).strip()
            combined = f"{title}\n\n{text}".strip() if title else text
            doc_ids.append(str(row["_id"]))
            doc_texts.append(combined)

    queries: dict[str, str] = {}
    with (dataset_dir / "queries.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            queries[str(row["_id"])] = str(row["text"]).strip()

    qrels_path = dataset_dir / "qrels" / f"{split}.tsv"
    if not qrels_path.is_file():
        raise FileNotFoundError(f"Qrels split not found: {qrels_path}")

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with qrels_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = int(row["score"])
            qrels[qid][did] = score

    return BeirDataset(
        name=dataset_name,
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        queries=queries,
        qrels=dict(qrels),
    )


def _cached_doc_embeddings(
    dataset: BeirDataset,
    embedder: OnnxBgeEmbedder,
    cache_root: Path,
) -> npt.NDArray[np.float32]:
    emb_path = cache_root / dataset.name / "bge_small_corpus_f32.npy"
    if emb_path.is_file():
        arr = np.load(emb_path)
        if arr.shape == (len(dataset.doc_ids), 384):
            return np.asarray(arr, dtype=np.float32)

    print(
        f"Embedding {len(dataset.doc_ids)} documents for '{dataset.name}' with ONNX BGE-small ...",
        flush=True,
    )
    t0 = time.perf_counter()
    chunks: list[list[float]] = []
    batch_step = 512
    total = len(dataset.doc_texts)
    for start in range(0, total, batch_step):
        sub = dataset.doc_texts[start : start + batch_step]
        chunks.extend(embedder.embed_passages(sub))
        done = min(start + batch_step, total)
        elapsed = time.perf_counter() - t0
        print(f"  [{dataset.name}] {done}/{total} docs embedded ({elapsed:.1f}s)", flush=True)
    arr = np.asarray(chunks, dtype=np.float32)
    np.save(emb_path, arr)
    print(f"  done in {time.perf_counter() - t0:.1f}s (saved to {emb_path})", flush=True)
    return arr


def _make_chunk_record(doc_id: str, doc_text: str) -> ChunkRecord:
    uid = uuid5(NAMESPACE_URL, f"scoperag:beir:{doc_id}")
    return ChunkRecord(
        id=uid,
        document_id=uid,
        logical_doc_key=doc_id,
        title=doc_id,
        version=1,
        access_level=AccessLevel.PUBLIC,
        chunk_index=0,
        section_breadcrumb="",
        page_num=None,
        content=doc_text,
        token_count=min(384, max(1, len(doc_text.split()))),
    )


def _evaluate_dataset_inmemory(
    dataset: BeirDataset,
    doc_matrix: npt.NDArray[np.float32],
    lexical_index: _InMemoryTfIdfIndex,
    embedder: OnnxBgeEmbedder,
    reranker: OnnxCrossEncoderReranker,
    *,
    candidate_k: int = 50,
    rerank_top_n: int = 20,
) -> tuple[dict[str, dict[str, float]], list[float], list[float]]:
    modes = ("lexical_tfidf", "vector_bge", "hybrid_rrf", "hybrid_rerank_minilm")
    metrics: dict[str, dict[str, list[float]]] = {
        m: {"ndcg@10": [], "recall@5": [], "recall@10": [], "mrr@10": [], "latency_ms": []}
        for m in modes
    }
    pos_probs: list[float] = []
    neg_probs: list[float] = []

    qids = sorted(dataset.qrels.keys())
    chunks_by_id = {
        did: _make_chunk_record(did, txt)
        for did, txt in zip(dataset.doc_ids, dataset.doc_texts, strict=True)
    }

    for qid in qids:
        query_text = dataset.queries[qid]
        qrel = dataset.qrels[qid]
        if not any(rel > 0 for rel in qrel.values()):
            continue

        # 1. Lexical TF-IDF
        t0 = time.perf_counter()
        lex_raw = lexical_index.search(query_text, limit=candidate_k)
        lex_ms = (time.perf_counter() - t0) * 1000.0
        lex_hits = [
            RankedHit(chunk=chunks_by_id[dataset.doc_ids[i]], rank=r, score=float(s))
            for r, (i, s) in enumerate(lex_raw, start=1)
        ]
        lex_ids = [h.chunk.logical_doc_key for h in lex_hits]

        # 2. Vector (ONNX BGE-small cosine similarity)
        t1 = time.perf_counter()
        qvec = np.asarray(embedder.embed_query(query_text), dtype=np.float32)
        sims = doc_matrix @ qvec
        top_idx = np.argpartition(sims, -candidate_k)[-candidate_k:]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        vec_ms = (time.perf_counter() - t1) * 1000.0
        vec_hits = [
            RankedHit(chunk=chunks_by_id[dataset.doc_ids[int(i)]], rank=r, score=float(sims[i]))
            for r, i in enumerate(top_idx, start=1)
        ]
        vec_ids = [h.chunk.logical_doc_key for h in vec_hits]

        # 3. Hybrid RRF (exact ScopeRAG fusion)
        t2 = time.perf_counter()
        fused = reciprocal_rank_fusion(vec_hits, lex_hits, rrf_k=DEFAULT_RRF_K)
        rrf_ms = lex_ms + vec_ms + (time.perf_counter() - t2) * 1000.0
        hyb_ids = [item.chunk.logical_doc_key for item in fused]

        # 4. Hybrid + ONNX Cross-Encoder Reranker
        t3 = time.perf_counter()
        to_rerank = fused[:rerank_top_n]
        scored = reranker.score_pairs(query_text, [item.chunk.content for item in to_rerank])
        paired = sorted(
            zip(to_rerank, scored, strict=True),
            key=lambda row: (-row[1][0], -row[0].rrf_score, str(row[0].chunk.id)),
        )
        rr_ms = rrf_ms + (time.perf_counter() - t3) * 1000.0
        rr_ids = [item.chunk.logical_doc_key for item, _ in paired]

        if paired:
            top_item, (_, top_prob) = paired[0]
            if qrel.get(top_item.chunk.logical_doc_key, 0) > 0:
                pos_probs.append(top_prob)
            else:
                neg_probs.append(top_prob)

        for mode_name, ranked_ids, latency in (
            ("lexical_tfidf", lex_ids, lex_ms),
            ("vector_bge", vec_ids, vec_ms),
            ("hybrid_rrf", hyb_ids, rrf_ms),
            ("hybrid_rerank_minilm", rr_ids, rr_ms),
        ):
            metrics[mode_name]["ndcg@10"].append(ndcg_at_k(ranked_ids, qrel, k=10))
            metrics[mode_name]["recall@5"].append(recall_at_k(ranked_ids, qrel, k=5))
            metrics[mode_name]["recall@10"].append(recall_at_k(ranked_ids, qrel, k=10))
            metrics[mode_name]["mrr@10"].append(mrr_at_k(ranked_ids, qrel, k=10))
            metrics[mode_name]["latency_ms"].append(latency)

    summary: dict[str, dict[str, float]] = {}
    for mode_name, mdict in metrics.items():
        summary[mode_name] = {
            "queries": float(len(mdict["ndcg@10"])),
            "ndcg@10": round(sum(mdict["ndcg@10"]) / max(1, len(mdict["ndcg@10"])), 4),
            "recall@5": round(sum(mdict["recall@5"]) / max(1, len(mdict["recall@5"])), 4),
            "recall@10": round(sum(mdict["recall@10"]) / max(1, len(mdict["recall@10"])), 4),
            "mrr@10": round(sum(mdict["mrr@10"]) / max(1, len(mdict["mrr@10"])), 4),
            "p50_ms": round(percentile(mdict["latency_ms"], 50.0), 1),
            "p95_ms": round(percentile(mdict["latency_ms"], 95.0), 1),
        }
    return (summary, pos_probs, neg_probs)


def _format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ScopeRAG `v0.1.4` — External BEIR 4-Way Retrieval Ablation Report",
        "",
        f"- **Backend:** `{report['backend']}`",
        "- **Embedder:** `Xenova/bge-small-en-v1.5` (`onnx/model_quantized.onnx`, CLS + L2 norm)",
        "- **Reranker:** `Xenova/ms-marco-MiniLM-L-6-v2` (`onnx/model_quantized.onnx`, top-20)",
        f"- **Fusion:** `reciprocal_rank_fusion(rrf_k={DEFAULT_RRF_K})`",
        f"- **Peak RSS RAM (combined ONNX + corpus):** **`{report['peak_rss_mb']:.1f} MB`**",
        f"- **Dev-calibrated `tau_abstain` (top-1 `rerank_prob`, `NFCorpus dev`, "
        f"seed={_DEV_CALIBRATION_SEED}):** "
        f"**`{report['calibrated_tau_abstain']:.3f}`** (F1=`{report['calibrated_dev_f1']:.4f}`)",
        "",
        "> **Honest baseline note:** `--backend inmemory` pairs an in-memory TF-IDF lexical "
        "baseline with ScopeRAG's exact ONNX BGE-small embedder, exact RRF fusion, and exact ONNX "
        "MiniLM reranker. Live PostgreSQL 16 (`pgvector` HNSW + 2-stage `PG FTS (tsvector)` + "
        "RLS) is verified separately in GitHub Actions CI (`test_rls_integration.py`).",
        "",
    ]

    for ds_name, ds_data in report["datasets"].items():
        lines.extend(
            [
                f"## {ds_name} (`{ds_data['split']}` — {ds_data['docs']} docs, "
                f"{ds_data['queries']} queries)",
                "",
                "| Method | nDCG@10 | Recall@5 | Recall@10 | MRR@10 | p50 (ms) | p95 (ms) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for method, vals in ds_data["metrics"].items():
            lines.append(
                f"| `{method}` | {vals['ndcg@10']:.4f} | {vals['recall@5']:.4f} | "
                f"{vals['recall@10']:.4f} | {vals['mrr@10']:.4f} | "
                f"{vals['p50_ms']:.1f} | {vals['p95_ms']:.1f} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ScopeRAG BEIR 4-way retrieval ablation.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["nfcorpus", "scifact"],
        choices=["nfcorpus", "scifact", "fiqa"],
    )
    parser.add_argument("--backend", choices=["inmemory"], default="inmemory")
    parser.add_argument("--cache-dir", type=Path, default=_CACHE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()

    assert_not_reserved_seed(_DEV_CALIBRATION_SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    embedder = OnnxBgeEmbedder(batch_size=32)
    reranker = OnnxCrossEncoderReranker(batch_size=20)

    # Zero-leakage threshold calibration strictly on NFCorpus dev split.
    print("Calibrating abstention threshold strictly on NFCorpus dev split ...")
    nf_dev = _load_beir_split("nfcorpus", "dev", args.cache_dir)
    nf_matrix = _cached_doc_embeddings(nf_dev, embedder, args.cache_dir)
    nf_lex = _InMemoryTfIdfIndex(nf_dev.doc_ids, nf_dev.doc_texts)
    _, dev_pos, dev_neg = _evaluate_dataset_inmemory(
        nf_dev,
        nf_matrix,
        nf_lex,
        embedder,
        reranker,
    )
    tau_abstain, dev_f1 = calibrate_abstention_threshold(dev_pos, dev_neg)
    print(f"  Calibrated top-1 tau_abstain={tau_abstain:.3f} (NFCorpus dev F1={dev_f1:.4f})")

    del nf_dev
    gc.collect()

    results: dict[str, Any] = {}
    has_nfcorpus = "nfcorpus" in args.datasets
    ordered_datasets = (
        ["nfcorpus"] + [n for n in args.datasets if n != "nfcorpus"]
        if has_nfcorpus
        else list(args.datasets)
    )
    if not has_nfcorpus:
        del nf_matrix, nf_lex
        gc.collect()

    for name in ordered_datasets:
        print(f"Evaluating held-out '{name}' test split ...")
        ds = _load_beir_split(name, "test", args.cache_dir)
        if name == "nfcorpus":
            matrix = nf_matrix
            lex = nf_lex
        else:
            matrix = _cached_doc_embeddings(ds, embedder, args.cache_dir)
            lex = _InMemoryTfIdfIndex(ds.doc_ids, ds.doc_texts)
        metrics, _, _ = _evaluate_dataset_inmemory(ds, matrix, lex, embedder, reranker)
        results[name] = {
            "split": "test",
            "docs": len(ds.doc_ids),
            "queries": len(ds.qrels),
            "metrics": metrics,
        }
        print(
            f"  {name} hybrid_rerank_minilm nDCG@10="
            f"{metrics['hybrid_rerank_minilm']['ndcg@10']:.4f}"
        )
        del ds, matrix, lex
        if name == "nfcorpus":
            del nf_matrix, nf_lex
        gc.collect()

    report: dict[str, Any] = {
        "backend": args.backend,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "calibrated_tau_abstain": tau_abstain,
        "calibrated_dev_f1": round(dev_f1, 4),
        "datasets": results,
    }

    json_path = args.output_dir / "v0.1.4_beir_report.json"
    md_path = args.output_dir / "v0.1.4_beir_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_format_markdown(report), encoding="utf-8")
    print(f"Wrote {md_path} and {json_path} (peak_rss={report['peak_rss_mb']:.1f} MB)")


if __name__ == "__main__":
    main()
