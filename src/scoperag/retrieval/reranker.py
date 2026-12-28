"""Local CPU quantized ONNX cross-encoder reranker (MiniLM-L-6-v2, zero PyTorch)."""

from __future__ import annotations

import math
import os
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from scoperag.constants import (
    DEFAULT_RERANKER_ONNX_FILE,
    DEFAULT_RERANKER_REPO_ID,
    RERANKER_MAX_LENGTH,
)
from scoperag.ingest.embedder import default_model_cache_dir, resolve_embedding_model_files

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")


class RerankerProvider(Protocol):
    """Protocol returning ``(raw_logit, sigmoid_prob)`` pairs for ``(query, passage)``."""

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[tuple[float, float]]: ...


def stable_sigmoid(logit: float) -> float:
    """Overflow-safe logistic sigmoid mapping finite raw logits into ``[0.0, 1.0]``."""
    if not math.isfinite(logit):
        raise ValueError(f"logit must be finite, got {logit!r}.")
    if logit >= 0.0:
        if logit >= 60.0:
            return 1.0
        exp_neg = math.exp(-logit)
        return 1.0 / (1.0 + exp_neg)
    if logit <= -60.0:
        return 0.0
    exp_pos = math.exp(logit)
    return exp_pos / (1.0 + exp_pos)


def resolve_reranker_model_files(
    repo_id: str = DEFAULT_RERANKER_REPO_ID,
    onnx_filename: str = DEFAULT_RERANKER_ONNX_FILE,
    cache_dir: Path | None = None,
    *,
    local_files_only: bool | None = None,
) -> tuple[Path, Path]:
    """Resolve local filesystem paths for the quantized ONNX reranker and tokenizer.json."""
    target_cache = cache_dir or default_model_cache_dir()
    try:
        return resolve_embedding_model_files(
            repo_id=repo_id,
            onnx_filename=onnx_filename,
            cache_dir=target_cache,
            local_files_only=local_files_only,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Reranker model '{repo_id}' ({onnx_filename}) is not cached in '{target_cache}' "
            "and offline mode is active. Run once with network access to download it."
        ) from exc


class OnnxCrossEncoderReranker:
    """Quantized ONNX Runtime cross-encoder for ``Xenova/ms-marco-MiniLM-L-6-v2``."""

    def __init__(
        self,
        *,
        repo_id: str = DEFAULT_RERANKER_REPO_ID,
        onnx_filename: str = DEFAULT_RERANKER_ONNX_FILE,
        cache_dir: Path | None = None,
        local_files_only: bool | None = None,
        max_length: int = RERANKER_MAX_LENGTH,
        batch_size: int = 16,
        session: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self._repo_id = repo_id
        self._onnx_filename = onnx_filename
        self._cache_dir = cache_dir
        self._local_files_only = local_files_only
        self._max_length = max_length
        self._batch_size = max(1, batch_size)
        self._session = session
        self._tokenizer = tokenizer
        self._load_lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return

        with self._load_lock:
            if self._session is not None and self._tokenizer is not None:
                return

            model_path, tokenizer_path = resolve_reranker_model_files(
                repo_id=self._repo_id,
                onnx_filename=self._onnx_filename,
                cache_dir=self._cache_dir,
                local_files_only=self._local_files_only,
            )

            import onnxruntime as ort

            if self._tokenizer is None:
                import tokenizers as tok_mod

                raw_tok: Any = tok_mod.Tokenizer.from_file(str(tokenizer_path))
                if hasattr(raw_tok, "compile") and hasattr(tok_mod, "Truncation"):
                    raw_tok.truncation = tok_mod.Truncation(max_length=self._max_length)
                    raw_tok.padding = tok_mod.Padding(pad_id=0, pad_token="[PAD]")
                    self._tokenizer = raw_tok.compile()
                else:
                    raw_tok.enable_truncation(max_length=self._max_length)
                    raw_tok.enable_padding(pad_id=0, pad_token="[PAD]")
                    self._tokenizer = raw_tok

            if self._session is None:
                options = ort.SessionOptions()
                options.intra_op_num_threads = min(4, os.cpu_count() or 1)
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._session = ort.InferenceSession(
                    str(model_path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )

    def _score_batch(self, query: str, passages: Sequence[str]) -> list[tuple[float, float]]:
        self._ensure_loaded()
        assert self._session is not None
        assert self._tokenizer is not None

        pairs = [(query, passage) for passage in passages]
        encodings = self._tokenizer.encode_batch(pairs)
        input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)

        expected_inputs = {inp.name for inp in self._session.get_inputs()}
        feed: dict[str, npt.NDArray[np.int64]] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in expected_inputs:
            feed["token_type_ids"] = np.asarray(
                [enc.type_ids for enc in encodings],
                dtype=np.int64,
            )

        outputs = self._session.run(None, feed)
        logits_arr = np.asarray(outputs[0], dtype=np.float32)
        if logits_arr.ndim == 2 and logits_arr.shape[1] == 1:
            flat_logits = logits_arr[:, 0]
        elif logits_arr.ndim == 1:
            flat_logits = logits_arr
        else:
            raise ValueError(
                f"Unexpected reranker output shape {logits_arr.shape}; expected (N, 1) or (N,)."
            )

        return [(float(raw), stable_sigmoid(float(raw))) for raw in flat_logits]

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[tuple[float, float]]:
        """Score ``(query, passage)`` pairs returning ``(logit, sigmoid_prob)`` tuples."""
        if not passages:
            return []
        scores: list[tuple[float, float]] = []
        for start in range(0, len(passages), self._batch_size):
            batch = passages[start : start + self._batch_size]
            scores.extend(self._score_batch(query, batch))
        return scores


class LexicalTestReranker:
    """Deterministic offline token-overlap reranker for fast unit and DB tests."""

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[tuple[float, float]]:
        query_terms = set(_TOKEN_RE.findall(query.lower()))
        results: list[tuple[float, float]] = []
        for passage in passages:
            passage_terms = set(_TOKEN_RE.findall(passage.lower()))
            if not query_terms:
                logit = -2.0
            else:
                overlap = len(query_terms & passage_terms) / len(query_terms)
                logit = -4.0 + 8.0 * overlap
            results.append((logit, stable_sigmoid(logit)))
        return results
