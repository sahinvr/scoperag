"""Unit tests for IR ranking metrics, abstention calibration, VeriDiff gate, and corpus data."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scoperag.constants import AccessLevel
from scoperag.eval.metrics import (
    abstention_confusion_metrics,
    calibrate_abstention_threshold,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from scoperag.eval.veridiff_gate import (
    FaithfulnessCaseInput,
    FaithfulnessGateConfig,
    _build_default_veridiff_verifier,
    evaluate_faithfulness_with_veridiff,
    strip_inline_citations,
    verify_veridiff_rejects_hallucinations,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_FILE = REPO_ROOT / "benchmarks" / "data" / "enterprise_corpus" / "corpus.json"
CASES_FILE = REPO_ROOT / "benchmarks" / "data" / "enterprise_corpus" / "eval_cases.json"


def test_ir_metrics_exact_math() -> None:
    qrels = {"d1": 2, "d2": 1, "d3": 0}
    ranked = ["d2", "d_miss", "d1", "d2"]  # duplicate d2 ignored

    expected_dcg = (1.0 / math.log2(2.0)) + (3.0 / math.log2(4.0))
    expected_idcg = (3.0 / math.log2(2.0)) + (1.0 / math.log2(3.0))
    assert ndcg_at_k(ranked, qrels, k=10) == pytest.approx(expected_dcg / expected_idcg)
    assert ndcg_at_k(["d_miss"], {}, k=10) == 0.0

    assert recall_at_k(ranked, qrels, k=2) == pytest.approx(0.5)
    assert recall_at_k(ranked, qrels, k=3) == pytest.approx(1.0)
    assert recall_at_k(ranked, {}, k=5) == 0.0

    assert mrr_at_k(["d_miss", "d1"], qrels, k=10) == pytest.approx(0.5)
    assert mrr_at_k(["d_miss"], qrels, k=10) == 0.0

    assert percentile([], 50.0) == 0.0
    assert percentile([10.0], 95.0) == 10.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)

    with pytest.raises(ValueError, match="k must be >= 1"):
        ndcg_at_k(ranked, qrels, k=0)
    with pytest.raises(ValueError, match="k must be >= 1"):
        recall_at_k(ranked, qrels, k=0)
    with pytest.raises(ValueError, match="k must be >= 1"):
        mrr_at_k(ranked, qrels, k=0)
    with pytest.raises(ValueError, match="pct"):
        percentile([1.0, 2.0], 120.0)


def test_calibrate_abstention_threshold() -> None:
    pos = [0.72, 0.81, 0.65, 0.90]
    neg = [0.02, 0.11, 0.08, 0.19]
    tau, f1 = calibrate_abstention_threshold(pos, neg)
    assert 0.19 <= tau <= 0.65
    assert f1 == pytest.approx(1.0)

    with pytest.raises(ValueError, match="non-empty"):
        calibrate_abstention_threshold([], neg)


def test_veridiff_gate_strip_and_pass_fail() -> None:
    assert strip_inline_citations("Refunds take 14 days [1] [2].") == "Refunds take 14 days."

    cases = [
        FaithfulnessCaseInput(case_id="c1", answer="Refunds take 14 days [1].", sources="14 days."),
        FaithfulnessCaseInput(case_id="c2", answer="SLA is 99.95% [1].", sources="99.95% uptime."),
    ]

    empty_rep = evaluate_faithfulness_with_veridiff([])
    assert empty_rep.passed is False

    def _pass_verifier(_a: str, _s: str) -> Any:
        return SimpleNamespace(
            faithfulness_score=1.0,
            contradiction_rate=0.0,
            unsupported_rate=0.0,
            claims=[object()],
        )

    ok = evaluate_faithfulness_with_veridiff(cases, verifier_fn=_pass_verifier)
    assert ok.passed is True
    assert ok.mean_faithfulness == 1.0

    def _fail_verifier(_a: str, _s: str) -> Any:
        return SimpleNamespace(
            faithfulness_score=0.5,
            contradiction_rate=0.25,
            unsupported_rate=0.25,
            claims=[object(), object()],
        )

    bad = evaluate_faithfulness_with_veridiff(
        cases,
        config=FaithfulnessGateConfig(min_faithfulness=0.80, max_contradiction_rate=0.05),
        verifier_fn=_fail_verifier,
    )
    assert bad.passed is False
    assert len(bad.failure_reasons) == 2


def test_enterprise_corpus_and_50_cases_integrity() -> None:
    docs = json.loads(CORPUS_FILE.read_text(encoding="utf-8"))
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))

    assert len(docs) == 21
    active_keys = {d["logical_doc_key"] for d in docs}
    assert len(active_keys) == 18

    levels = {AccessLevel(d["access_level"]) for d in docs}
    assert levels == {AccessLevel.PUBLIC, AccessLevel.ENGINEERING, AccessLevel.ADMIN}

    assert len(cases) == 50
    by_cat: dict[str, int] = {}
    for case in cases:
        cat = str(case["category"])
        by_cat[cat] = by_cat.get(cat, 0) + 1
        AccessLevel(str(case["role"]))
        for key in case.get("expected_doc_keys", []):
            assert key in active_keys
        for key in case.get("forbidden_doc_keys", []):
            assert key in active_keys

    assert by_cat == {
        "normal_qa": 10,
        "exact_code": 10,
        "version_trap": 10,
        "rbac_leak_trap": 10,
        "abstention_trap": 10,
    }


def test_abstention_confusion_metrics() -> None:
    expected = [True, True, True, False, False, False]
    predicted = [True, True, False, True, False, False]
    res = abstention_confusion_metrics(expected, predicted)
    assert res == {
        "tp": 2,
        "fp": 1,
        "tn": 2,
        "fn": 1,
        "precision": pytest.approx(0.6667),
        "recall": pytest.approx(0.6667),
        "f1": pytest.approx(0.6667),
    }

    zero = abstention_confusion_metrics([False, False], [False, False])
    assert zero == {"tp": 0, "fp": 0, "tn": 2, "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    with pytest.raises(ValueError, match="non-empty"):
        abstention_confusion_metrics([], [])
    with pytest.raises(ValueError, match="equal length"):
        abstention_confusion_metrics([True], [True, False])


def test_veridiff_negative_controls_and_tokenizer_error(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = [
        FaithfulnessCaseInput(
            case_id="neg1",
            answer="Refunds take 90 days.",
            sources="Refunds take 14 days.",
        )
    ]

    def _contra_verifier(_a: str, _s: str) -> Any:
        return SimpleNamespace(
            faithfulness_score=0.0,
            contradiction_rate=1.0,
            unsupported_rate=0.0,
            claims=[object()],
        )

    ok_neg = verify_veridiff_rejects_hallucinations(cases, verifier_fn=_contra_verifier)
    assert ok_neg.rejected_correctly is True
    assert ok_neg.failure_reasons == []

    def _rubber_stamp(_a: str, _s: str) -> Any:
        return SimpleNamespace(
            faithfulness_score=1.0,
            contradiction_rate=0.0,
            unsupported_rate=0.0,
            claims=[object()],
        )

    bad_neg = verify_veridiff_rejects_hallucinations(cases, verifier_fn=_rubber_stamp)
    assert bad_neg.rejected_correctly is False
    assert len(bad_neg.failure_reasons) == 2

    empty_neg = verify_veridiff_rejects_hallucinations([])
    assert empty_neg.rejected_correctly is False

    class _FakeCfg:
        @staticmethod
        def for_profile(_lang: str, *, enable_llm_judge: bool) -> object:
            return object()

    class _BrokenEngine:
        def __init__(self, _cfg: object) -> None:
            raise AttributeError("'Tokenizer' object has no attribute 'enable_truncation'")

    monkeypatch.setitem(
        sys.modules,
        "veridiff",
        SimpleNamespace(VerificationConfig=_FakeCfg, VerificationEngine=_BrokenEngine),
    )
    with pytest.raises(RuntimeError, match="tokenizers<1.0"):
        _build_default_veridiff_verifier("en_accurate")


def test_enterprise_negative_controls_builder() -> None:
    import importlib.util

    script_path = REPO_ROOT / "benchmarks" / "run_enterprise_eval.py"
    spec = importlib.util.spec_from_file_location("run_enterprise_eval_test_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    docs = json.loads(CORPUS_FILE.read_text(encoding="utf-8"))
    controls = mod.build_veridiff_negative_controls(docs)
    assert len(controls) == 5
    assert all(c.case_id.startswith("neg_") and c.answer and c.sources for c in controls)
