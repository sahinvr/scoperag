"""Information-retrieval evaluation metrics and optional VeriDiff CI gate."""

from __future__ import annotations

from scoperag.eval.metrics import (
    calibrate_abstention_threshold,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from scoperag.eval.veridiff_gate import (
    FaithfulnessCaseInput,
    FaithfulnessCaseResult,
    FaithfulnessGateConfig,
    FaithfulnessGateReport,
    evaluate_faithfulness_with_veridiff,
    strip_inline_citations,
)

__all__ = [
    "FaithfulnessCaseInput",
    "FaithfulnessCaseResult",
    "FaithfulnessGateConfig",
    "FaithfulnessGateReport",
    "calibrate_abstention_threshold",
    "evaluate_faithfulness_with_veridiff",
    "mrr_at_k",
    "ndcg_at_k",
    "percentile",
    "recall_at_k",
    "strip_inline_citations",
]
