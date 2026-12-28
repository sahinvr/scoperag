"""Unit tests for HashTestEmbedder and OnnxBgeEmbedder (offline, no downloads)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scoperag.constants import BGE_QUERY_PREFIX, EMBEDDING_DIM
from scoperag.ingest.embedder import (
    HashTestEmbedder,
    OnnxBgeEmbedder,
    default_model_cache_dir,
    peak_rss_mb,
    resolve_embedding_model_files,
)


class _FakeInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeEncoding:
    def __init__(self, length: int = 3) -> None:
        self.ids = [101, 2000, 102][:length]
        self.attention_mask = [1] * len(self.ids)
        self.type_ids = [0] * len(self.ids)


class _FakeTokenizer:
    def __init__(self) -> None:
        self.seen_batches: list[list[str]] = []

    def encode_batch(self, texts: list[str]) -> list[_FakeEncoding]:
        self.seen_batches.append(list(texts))
        return [_FakeEncoding() for _ in texts]


class _FakeSession:
    def __init__(self, input_names: Sequence[str]) -> None:
        self._inputs = [_FakeInput(name) for name in input_names]
        self.seen_feeds: list[dict[str, Any]] = []

    def get_inputs(self) -> list[_FakeInput]:
        return self._inputs

    def run(self, _outputs: Any, feed: dict[str, Any]) -> list[np.ndarray]:
        self.seen_feeds.append(feed)
        batch_size = int(feed["input_ids"].shape[0])
        hidden = np.zeros((batch_size, 3, EMBEDDING_DIM), dtype=np.float32)
        # CLS token (index 0) points along dim 0 with magnitude 3.0;
        # other tokens point along dim 1 with magnitude 100.0 to prove CLS pooling is used.
        hidden[:, 0, 0] = 3.0
        hidden[:, 1, 1] = 100.0
        hidden[:, 2, 1] = 100.0
        return [hidden]


def test_hash_test_embedder_deterministic_and_unit_norm() -> None:
    embedder = HashTestEmbedder()
    assert embedder.dimension == EMBEDDING_DIM

    p1 = embedder.embed_passages(["refund policy", "incident runbook"])
    p2 = embedder.embed_passages(["refund policy", "incident runbook"])
    assert p1 == p2
    assert p1[0] != p1[1]

    for vec in p1:
        assert len(vec) == EMBEDDING_DIM
        norm = float(np.linalg.norm(np.asarray(vec, dtype=np.float32)))
        assert abs(norm - 1.0) < 1e-5

    q_vec = embedder.embed_query("refund policy")
    assert len(q_vec) == EMBEDDING_DIM
    assert q_vec != p1[0]  # query prefix changes hash vector


def test_onnx_bge_embedder_cls_pooling_l2_norm_and_prefix() -> None:
    tok = _FakeTokenizer()
    sess = _FakeSession(["input_ids", "attention_mask"])
    embedder = OnnxBgeEmbedder(session=sess, tokenizer=tok, batch_size=2)

    assert embedder.dimension == EMBEDDING_DIM
    assert embedder.tokenizer is tok

    assert embedder.embed_passages([]) == []

    passages = embedder.embed_passages(["first doc", "second doc", "third doc"])
    assert len(passages) == 3
    assert tok.seen_batches == [["first doc", "second doc"], ["third doc"]]
    # Optional token_type_ids must NOT be sent when session does not declare it.
    assert "token_type_ids" not in sess.seen_feeds[0]

    for vec in passages:
        # CLS token [3, 0, ...] normalized -> [1, 0, ...], NOT mean pooling along dim 1!
        assert abs(vec[0] - 1.0) < 1e-5
        assert abs(vec[1]) < 1e-5

    query_vec = embedder.embed_query("What is the refund policy?")
    assert tok.seen_batches[-1] == [f"{BGE_QUERY_PREFIX}What is the refund policy?"]
    assert abs(query_vec[0] - 1.0) < 1e-5


def test_onnx_bge_embedder_sends_token_type_ids_when_required() -> None:
    tok = _FakeTokenizer()
    sess = _FakeSession(["input_ids", "attention_mask", "token_type_ids"])
    embedder = OnnxBgeEmbedder(session=sess, tokenizer=tok)

    _ = embedder.embed_passages(["alpha"])
    assert "token_type_ids" in sess.seen_feeds[0]


def test_resolve_embedding_model_files_direct_cache_and_offline_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SCOPERAG_CACHE_DIR", str(tmp_path))
    assert default_model_cache_dir() == tmp_path
    assert peak_rss_mb() > 0.0

    with pytest.raises(FileNotFoundError, match="not cached"):
        resolve_embedding_model_files(cache_dir=tmp_path, local_files_only=True)

    repo_dir = tmp_path / "Xenova--bge-small-en-v1.5"
    (repo_dir / "onnx").mkdir(parents=True)
    model_file = repo_dir / "onnx" / "model_quantized.onnx"
    tok_file = repo_dir / "tokenizer.json"
    model_file.write_bytes(b"fake-onnx")
    tok_file.write_text("{}", encoding="utf-8")

    resolved_model, resolved_tok = resolve_embedding_model_files(
        cache_dir=tmp_path,
        local_files_only=True,
    )
    assert resolved_model == model_file
    assert resolved_tok == tok_file


def test_onnx_bge_embedder_counting_tokenizer_and_thread_safe_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import time

    from scoperag.ingest import embedder as emb_mod

    tok = _FakeTokenizer()
    sess = _FakeSession(["input_ids", "attention_mask"])
    direct = OnnxBgeEmbedder(session=sess, tokenizer=tok)
    assert direct.counting_tokenizer is tok

    load_calls = 0

    def _slow_resolve(**_kwargs: Any) -> tuple[Path, Path]:
        nonlocal load_calls
        load_calls += 1
        time.sleep(0.02)
        return (Path("/fake/model.onnx"), Path("/fake/tokenizer.json"))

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

        class Truncation:
            def __init__(self, max_length: int) -> None:
                self.max_length = max_length

        class Padding:
            def __init__(self, pad_id: int, pad_token: str) -> None:
                self.pad_id = pad_id
                self.pad_token = pad_token

    class _FakeOrtMod:
        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            def __init__(self) -> None:
                self.intra_op_num_threads = 1
                self.graph_optimization_level = 0

        @staticmethod
        def InferenceSession(_path: str, **_kwargs: Any) -> _FakeSession:
            return _FakeSession(["input_ids", "attention_mask"])

    import sys

    monkeypatch.setattr(emb_mod, "resolve_embedding_model_files", _slow_resolve)
    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeOrtMod)
    monkeypatch.setitem(sys.modules, "tokenizers", _FakeTokMod)

    lazy = OnnxBgeEmbedder()
    threads = [threading.Thread(target=lazy._ensure_loaded) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert load_calls == 1
    assert lazy.counting_tokenizer is not lazy.tokenizer
