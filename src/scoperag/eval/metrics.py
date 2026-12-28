"""Standard IR ranking metrics and dev-only abstention threshold calibration."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def ndcg_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    """Compute graded nDCG@k using BEIR / pytrec_eval gain ``(2^rel - 1) / log2(rank + 1)``."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    positives = [rel for rel in qrels.values() if rel > 0]
    if not positives:
        return 0.0

    seen: set[str] = set()
    dcg = 0.0
    rank = 0
    for doc_id in ranked_doc_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        rank += 1
        rel = qrels.get(doc_id, 0)
        if rel > 0:
            dcg += (float(2**rel) - 1.0) / math.log2(rank + 1.0)
        if rank >= k:
            break

    ideal = sorted(positives, reverse=True)[:k]
    idcg = sum((float(2**rel) - 1.0) / math.log2(i + 2.0) for i, rel in enumerate(ideal))
    return dcg / idcg if idcg > 0.0 else 0.0


def recall_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, int], k: int = 5) -> float:
    """Compute Recall@k over all positive qrels (``rel > 0``)."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    relevant = {doc_id for doc_id, rel in qrels.items() if rel > 0}
    if not relevant:
        return 0.0

    top_unique: list[str] = []
    seen: set[str] = set()
    for doc_id in ranked_doc_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        top_unique.append(doc_id)
        if len(top_unique) >= k:
            break

    hits = sum(1 for doc_id in top_unique if doc_id in relevant)
    return hits / len(relevant)


def mrr_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    """Compute Mean Reciprocal Rank contribution at cutoff ``k`` for a single query."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    seen: set[str] = set()
    rank = 0
    for doc_id in ranked_doc_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        rank += 1
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
        if rank >= k:
            break
    return 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile ``pct`` in ``[0, 100]``."""
    if not values:
        return 0.0
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f"pct must be in [0, 100], got {pct}.")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def calibrate_abstention_threshold(
    positive_probs: Sequence[float],
    negative_probs: Sequence[float],
    *,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    step: float = 0.025,
) -> tuple[float, float]:
    """Sweep reranker sigmoid probability thresholds on ``dev`` to maximize binary F1.

    Positive = answerable query (``prob >= tau``); Negative = unanswerable/irrelevant.
    Returns ``(best_threshold, best_f1)``.
    """
    if not positive_probs or not negative_probs:
        raise ValueError("Both positive_probs and negative_probs must be non-empty.")

    best_tau = min_threshold
    best_f1 = -1.0
    tau = min_threshold
    while tau <= max_threshold + 1e-9:
        tp = sum(1 for p in positive_probs if p >= tau)
        fp = sum(1 for p in negative_probs if p >= tau)
        fn = len(positive_probs) - tp
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_tau = round(tau, 4)
        tau += step

    return (best_tau, best_f1)


def abstention_confusion_metrics(
    expected_abstain: Sequence[bool],
    predicted_abstain: Sequence[bool],
) -> dict[str, int | float]:
    """Compute binary confusion matrix and P/R/F1 treating ``abstain=True`` as positive."""
    if not expected_abstain or not predicted_abstain:
        raise ValueError("Both expected_abstain and predicted_abstain must be non-empty.")
    if len(expected_abstain) != len(predicted_abstain):
        raise ValueError(
            "expected_abstain and predicted_abstain must have equal length, "
            f"got {len(expected_abstain)} and {len(predicted_abstain)}."
        )

    tp = sum(1 for e, p in zip(expected_abstain, predicted_abstain, strict=True) if e and p)
    fp = sum(1 for e, p in zip(expected_abstain, predicted_abstain, strict=True) if (not e) and p)
    tn = sum(
        1 for e, p in zip(expected_abstain, predicted_abstain, strict=True) if (not e) and (not p)
    )
    fn = sum(1 for e, p in zip(expected_abstain, predicted_abstain, strict=True) if e and (not p))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }
