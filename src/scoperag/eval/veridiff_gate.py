"""Offline VeriDiff faithfulness & contradiction CI regression gate adapter."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import Field

from scoperag.schemas import StrictModel

_INLINE_CITATION_RE = re.compile(r"\s*\[\d+\]")


class FaithfulnessGateConfig(StrictModel):
    """Thresholds enforced by the offline VeriDiff faithfulness CI gate.

    Defaults to ``language="en_accurate"`` (``deberta-v3-base-tasksource-nli``)
    because ``v0.1.4`` empirical testing showed the small ``en`` model
    (``T=2.5``) severely under-scores verbatim enterprise claims.
    """

    min_faithfulness: float = Field(default=0.80, ge=0.0, le=1.0)
    max_contradiction_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    language: str = "en_accurate"


class FaithfulnessCaseInput(StrictModel):
    """Single RAG answer paired with the retrieved source text sent to VeriDiff."""

    case_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    sources: str = Field(min_length=1)


class FaithfulnessCaseResult(StrictModel):
    """Per-case VeriDiff verification outcome."""

    case_id: str
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    contradiction_rate: float = Field(ge=0.0, le=1.0)
    unsupported_rate: float = Field(ge=0.0, le=1.0)
    claim_count: int = Field(ge=0)


class FaithfulnessGateReport(StrictModel):
    """Aggregate VeriDiff gate result suitable for CI exit-code checks."""

    passed: bool
    case_count: int = Field(ge=0)
    mean_faithfulness: float = Field(ge=0.0, le=1.0)
    mean_contradiction_rate: float = Field(ge=0.0, le=1.0)
    mean_unsupported_rate: float = Field(ge=0.0, le=1.0)
    failure_reasons: list[str] = Field(default_factory=list)
    cases: list[FaithfulnessCaseResult] = Field(default_factory=list)


class NegativeControlGateReport(StrictModel):
    """Result of verifying that VeriDiff rejects known hallucinated/contradicted answers."""

    rejected_correctly: bool
    case_count: int = Field(ge=0)
    mean_faithfulness: float = Field(ge=0.0, le=1.0)
    mean_contradiction_rate: float = Field(ge=0.0, le=1.0)
    mean_unsupported_rate: float = Field(ge=0.0, le=1.0)
    failure_reasons: list[str] = Field(default_factory=list)
    cases: list[FaithfulnessCaseResult] = Field(default_factory=list)


def strip_inline_citations(text: str) -> str:
    """Remove bracketed numeric citation markers (``[1]``, ``[2]``) before NLI checking."""
    cleaned = _INLINE_CITATION_RE.sub("", text)
    return re.sub(r"\s+([.,;:])", r"\1", cleaned).strip()


def _build_default_veridiff_verifier(language: str) -> Callable[[str, str], Any]:
    try:
        from veridiff import VerificationConfig, VerificationEngine
    except ImportError as exc:
        raise ImportError(
            "VeriDiff is not installed. Install the optional extra with "
            "`pip install -e '.[eval]'` or pass PYTHONPATH=/path/to/veridiff/src."
        ) from exc

    def _raise_if_tokenizer_mismatch(exc: AttributeError) -> None:
        msg = str(exc)
        if "enable_truncation" in msg or "tokenizer" in msg:
            raise RuntimeError(
                "veridiff v0.1.12 is incompatible with tokenizers>=1.0 "
                f"(caught AttributeError: {msg}). Install the pinned eval extra with "
                '`pip install -e ".[eval]"` (requires tokenizers<1.0).'
            ) from exc

    cfg = VerificationConfig.for_profile(language, enable_llm_judge=False)
    try:
        engine = VerificationEngine(cfg)
    except AttributeError as exc:
        _raise_if_tokenizer_mismatch(exc)
        raise

    def _verify(answer: str, sources: str) -> Any:
        try:
            return engine.verify(answer=answer, sources=sources)
        except AttributeError as exc:
            _raise_if_tokenizer_mismatch(exc)
            raise

    return _verify


def evaluate_faithfulness_with_veridiff(
    cases: Sequence[FaithfulnessCaseInput],
    *,
    config: FaithfulnessGateConfig | None = None,
    verifier_fn: Callable[[str, str], Any] | None = None,
) -> FaithfulnessGateReport:
    """Verify grounded RAG answers locally using VeriDiff (Layer 1 + Layer 2 ONNX NLI)."""
    cfg = config or FaithfulnessGateConfig()
    if not cases:
        return FaithfulnessGateReport(
            passed=False,
            case_count=0,
            mean_faithfulness=0.0,
            mean_contradiction_rate=0.0,
            mean_unsupported_rate=0.0,
            failure_reasons=["No faithfulness cases provided."],
            cases=[],
        )

    verify = verifier_fn or _build_default_veridiff_verifier(cfg.language)
    results: list[FaithfulnessCaseResult] = []
    for case in cases:
        clean_answer = strip_inline_citations(case.answer)
        report = verify(clean_answer, case.sources)
        results.append(
            FaithfulnessCaseResult(
                case_id=case.case_id,
                faithfulness_score=float(report.faithfulness_score),
                contradiction_rate=float(report.contradiction_rate),
                unsupported_rate=float(report.unsupported_rate),
                claim_count=len(report.claims),
            )
        )

    n = len(results)
    mean_faith = sum(r.faithfulness_score for r in results) / n
    mean_contra = sum(r.contradiction_rate for r in results) / n
    mean_unsup = sum(r.unsupported_rate for r in results) / n

    reasons: list[str] = []
    if mean_faith < cfg.min_faithfulness:
        reasons.append(
            f"mean_faithfulness ({mean_faith:.4f}) < min_faithfulness ({cfg.min_faithfulness:.4f})"
        )
    if mean_contra > cfg.max_contradiction_rate:
        reasons.append(
            f"mean_contradiction_rate ({mean_contra:.4f}) > "
            f"max_contradiction_rate ({cfg.max_contradiction_rate:.4f})"
        )

    return FaithfulnessGateReport(
        passed=not reasons,
        case_count=n,
        mean_faithfulness=round(mean_faith, 4),
        mean_contradiction_rate=round(mean_contra, 4),
        mean_unsupported_rate=round(mean_unsup, 4),
        failure_reasons=reasons,
        cases=results,
    )


def verify_veridiff_rejects_hallucinations(
    cases: Sequence[FaithfulnessCaseInput],
    *,
    config: FaithfulnessGateConfig | None = None,
    min_contradiction_rate: float = 0.50,
    verifier_fn: Callable[[str, str], Any] | None = None,
) -> NegativeControlGateReport:
    """Confirm VeriDiff catches and fails synthetic hallucinated/contradicted answers."""
    cfg = config or FaithfulnessGateConfig()
    rep = evaluate_faithfulness_with_veridiff(cases, config=cfg, verifier_fn=verifier_fn)

    reasons: list[str] = []
    if rep.case_count == 0:
        reasons.append("No negative-control hallucination cases provided.")
    else:
        if rep.passed:
            reasons.append("VeriDiff gate unexpectedly PASSED on hallucinated negative controls.")
        if rep.mean_contradiction_rate < min_contradiction_rate:
            reasons.append(
                f"mean_contradiction_rate ({rep.mean_contradiction_rate:.4f}) < "
                f"min_contradiction_rate ({min_contradiction_rate:.4f}) on negative controls"
            )

    return NegativeControlGateReport(
        rejected_correctly=(
            rep.case_count > 0
            and (not rep.passed)
            and rep.mean_contradiction_rate >= min_contradiction_rate
        ),
        case_count=rep.case_count,
        mean_faithfulness=rep.mean_faithfulness,
        mean_contradiction_rate=rep.mean_contradiction_rate,
        mean_unsupported_rate=rep.mean_unsupported_rate,
        failure_reasons=reasons,
        cases=rep.cases,
    )
