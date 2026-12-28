"""Unit tests for stable_sigmoid, LexicalTestReranker, and OnnxCrossEncoderReranker."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scoperag.retrieval.reranker import (
    LexicalTestReranker,
    OnnxCrossEncoderReranker,
    resolve_reranker_model_files,
    stable_sigmoid,
)


class _FakeInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeEncoding:
    def __init__(self) -> None:
        self.ids = [101, 2000, 102, 3000, 102]
        self.attention_mask = [1, 1, 1, 1, 1]
        self.type_ids = [0, 0, 0, 1, 1]


class _FakeTokenizer:
    def __init__(self) -> None:
        self.seen_pairs: list[list[tuple[str, str]]] = []

    def encode_batch(self, pairs: list[tuple[str, str]]) -> list[_FakeEncoding]:
        self.seen_pairs.append(list(pairs))
        return [_FakeEncoding() for _ in pairs]


class _FakeRerankSession:
    def __init__(self, input_names: Sequence[str], shape_2d: bool = True) -> None:
        self._inputs = [_FakeInput(name) for name in input_names]
        self.seen_feeds: list[dict[str, Any]] = []
        self._shape_2d = shape_2d

    def get_inputs(self) -> list[_FakeInput]:
        return self._inputs

    def run(self, _outputs: Any, feed: dict[str, Any]) -> list[np.ndarray]:
        self.seen_feeds.append(feed)
        n = int(feed["input_ids"].shape[0])
        base = np.linspace(3.0, -3.0, num=n, dtype=np.float32)
        return [base.reshape(n, 1) if self._shape_2d else base]


def test_stable_sigmoid_bounds_and_symmetry() -> None:
    assert stable_sigmoid(0.0) == pytest.approx(0.5)
    assert stable_sigmoid(1000.0) == 1.0
    assert stable_sigmoid(-1000.0) == 0.0
    assert stable_sigmoid(2.0) + stable_sigmoid(-2.0) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="finite"):
        stable_sigmoid(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        stable_sigmoid(float("inf"))


def test_lexical_test_reranker_ranks_overlap_higher() -> None:
    reranker = LexicalTestReranker()
    scores = reranker.score_pairs(
        "ERR-4092 dead letter queue",
        [
            "ERR-4092 indicates dead letter queue retries exhausted.",
            "Annual vacation policy for remote employees.",
        ],
    )
    assert scores[0][0] > scores[1][0]
    assert scores[0][1] > 0.9
    assert scores[1][1] < 0.1

    blank = reranker.score_pairs("???", ["something"])
    assert 0.0 <= blank[0][1] <= 1.0


def test_onnx_reranker_pair_encoding_shapes_and_optional_type_ids() -> None:
    tok = _FakeTokenizer()
    sess = _FakeRerankSession(["input_ids", "attention_mask", "token_type_ids"], shape_2d=True)
    reranker = OnnxCrossEncoderReranker(session=sess, tokenizer=tok, batch_size=2)

    assert reranker.score_pairs("query", []) == []

    scores = reranker.score_pairs("my query", ["p1", "p2", "p3"])
    assert len(scores) == 3
    assert tok.seen_pairs == [[("my query", "p1"), ("my query", "p2")], [("my query", "p3")]]
    assert "token_type_ids" in sess.seen_feeds[0]
    assert scores[0][0] == pytest.approx(3.0)
    assert scores[0][1] == pytest.approx(stable_sigmoid(3.0))

    # 1D output shape and no token_type_ids
    sess_1d = _FakeRerankSession(["input_ids", "attention_mask"], shape_2d=False)
    r_1d = OnnxCrossEncoderReranker(session=sess_1d, tokenizer=_FakeTokenizer())
    scores_1d = r_1d.score_pairs("q", ["a", "b"])
    assert len(scores_1d) == 2
    assert "token_type_ids" not in sess_1d.seen_feeds[0]

    # Invalid output shape raises ValueError
    class _BadSession(_FakeRerankSession):
        def run(self, _outputs: Any, feed: dict[str, Any]) -> list[np.ndarray]:
            return [np.zeros((1, 3), dtype=np.float32)]

    bad = OnnxCrossEncoderReranker(session=_BadSession(["input_ids"]), tokenizer=_FakeTokenizer())
    with pytest.raises(ValueError, match="Unexpected reranker output shape"):
        bad.score_pairs("q", ["a"])


def test_reranker_offline_missing_cache_and_thread_safe_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(FileNotFoundError, match="Reranker model"):
        resolve_reranker_model_files(cache_dir=tmp_path, local_files_only=True)

    from scoperag.retrieval import reranker as rr_mod

    load_calls = 0

    def _slow_resolve(**_kwargs: Any) -> tuple[Path, Path]:
        nonlocal load_calls
        load_calls += 1
        time.sleep(0.02)
        return (Path("/fake/rerank.onnx"), Path("/fake/tokenizer.json"))

    class _LegacyTok:
        def enable_truncation(self, **_k: Any) -> None:
            return None

        def enable_padding(self, **_k: Any) -> None:
            return None

    class _FakeTokMod:
        class Tokenizer:
            @staticmethod
            def from_file(_path: str) -> Any:
                return _LegacyTok()

    class _FakeOrtMod:
        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            def __init__(self) -> None:
                self.intra_op_num_threads = 1
                self.graph_optimization_level = 0

        @staticmethod
        def InferenceSession(_path: str, **_kwargs: Any) -> _FakeRerankSession:
            return _FakeRerankSession(["input_ids", "attention_mask"])

    monkeypatch.setattr(rr_mod, "resolve_reranker_model_files", _slow_resolve)
    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeOrtMod)
    monkeypatch.setitem(sys.modules, "tokenizers", _FakeTokMod)

    lazy = OnnxCrossEncoderReranker()
    threads = [threading.Thread(target=lazy._ensure_loaded) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert load_calls == 1
