"""Local CPU quantized ONNX BGE-small-en-v1.5 embedder (zero PyTorch dependency)."""

from __future__ import annotations

import hashlib
import os
import resource
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from scoperag.constants import (
    BGE_QUERY_PREFIX,
    DEFAULT_EMBEDDING_ONNX_FILE,
    DEFAULT_EMBEDDING_REPO_ID,
    EMBEDDING_DIM,
    EMBEDDING_MAX_LENGTH,
)


class EmbeddingProvider(Protocol):
    """Protocol for passage and query dense vector encoders."""

    @property
    def dimension(self) -> int: ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


def peak_rss_mb() -> float:
    """Return peak resident set size (RSS) of the current process in MB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def default_model_cache_dir() -> Path:
    """Return the local ScopeRAG model cache directory (honors SCOPERAG_CACHE_DIR)."""
    override = os.environ.get("SCOPERAG_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "scoperag" / "models"


def _is_offline_env() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}


def resolve_embedding_model_files(
    repo_id: str = DEFAULT_EMBEDDING_REPO_ID,
    onnx_filename: str = DEFAULT_EMBEDDING_ONNX_FILE,
    cache_dir: Path | None = None,
    *,
    local_files_only: bool | None = None,
) -> tuple[Path, Path]:
    """Resolve local filesystem paths for the quantized ONNX model and tokenizer.json."""
    target_cache = cache_dir or default_model_cache_dir()
    repo_dir = target_cache / repo_id.replace("/", "--")
    local_model = repo_dir / onnx_filename
    local_tokenizer = repo_dir / "tokenizer.json"
    if local_model.is_file() and local_tokenizer.is_file():
        return (local_model, local_tokenizer)

    offline = _is_offline_env() if local_files_only is None else local_files_only
    target_cache.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download

    try:
        model_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=onnx_filename,
                cache_dir=str(target_cache),
                local_files_only=offline,
            )
        )
        tokenizer_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename="tokenizer.json",
                cache_dir=str(target_cache),
                local_files_only=offline,
            )
        )
    except Exception as exc:
        if offline:
            raise FileNotFoundError(
                f"Embedding model '{repo_id}' ({onnx_filename}) is not cached in '{target_cache}' "
                "and offline mode is active. Run once with network access to download it."
            ) from exc
        raise

    return (model_path, tokenizer_path)


def _l2_normalize(vectors: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, np.float32(1e-12))
    result: npt.NDArray[np.float32] = np.asarray(vectors / safe_norms, dtype=np.float32)
    return result


class OnnxBgeEmbedder:
    """Quantized ONNX Runtime encoder for ``Xenova/bge-small-en-v1.5`` (CLS + L2 norm)."""

    def __init__(
        self,
        *,
        repo_id: str = DEFAULT_EMBEDDING_REPO_ID,
        onnx_filename: str = DEFAULT_EMBEDDING_ONNX_FILE,
        cache_dir: Path | None = None,
        local_files_only: bool | None = None,
        max_length: int = EMBEDDING_MAX_LENGTH,
        batch_size: int = 16,
        query_prefix: str = BGE_QUERY_PREFIX,
        session: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self._repo_id = repo_id
        self._onnx_filename = onnx_filename
        self._cache_dir = cache_dir
        self._local_files_only = local_files_only
        self._max_length = max_length
        self._batch_size = max(1, batch_size)
        self._query_prefix = query_prefix
        self._session = session
        self._tokenizer = tokenizer
        self._count_tokenizer: Any | None = tokenizer
        self._load_lock = threading.Lock()

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIM

    @property
    def tokenizer(self) -> Any:
        """Expose the loaded (truncated/padded) encoding tokenizer."""
        self._ensure_loaded()
        return self._tokenizer

    @property
    def counting_tokenizer(self) -> Any:
        """Expose an untruncated tokenizer handle for exact ``HfTokenCounter`` budgeting."""
        self._ensure_loaded()
        return self._count_tokenizer

    def _ensure_loaded(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return

        with self._load_lock:
            if self._session is not None and self._tokenizer is not None:
                return

            model_path, tokenizer_path = resolve_embedding_model_files(
                repo_id=self._repo_id,
                onnx_filename=self._onnx_filename,
                cache_dir=self._cache_dir,
                local_files_only=self._local_files_only,
            )

            import onnxruntime as ort

            if self._tokenizer is None:
                import tokenizers as tok_mod

                raw_tok: Any = tok_mod.Tokenizer.from_file(str(tokenizer_path))
                count_tok: Any = tok_mod.Tokenizer.from_file(str(tokenizer_path))
                if hasattr(raw_tok, "compile") and hasattr(tok_mod, "Truncation"):
                    raw_tok.truncation = tok_mod.Truncation(max_length=self._max_length)
                    raw_tok.padding = tok_mod.Padding(pad_id=0, pad_token="[PAD]")
                    self._tokenizer = raw_tok.compile()
                    self._count_tokenizer = count_tok.compile()
                else:
                    raw_tok.enable_truncation(max_length=self._max_length)
                    raw_tok.enable_padding(pad_id=0, pad_token="[PAD]")
                    self._tokenizer = raw_tok
                    self._count_tokenizer = count_tok
            elif self._count_tokenizer is None:
                self._count_tokenizer = self._tokenizer

            if self._session is None:
                options = ort.SessionOptions()
                options.intra_op_num_threads = min(4, os.cpu_count() or 1)
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._session = ort.InferenceSession(
                    str(model_path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )

    def _encode_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self._ensure_loaded()
        assert self._session is not None
        assert self._tokenizer is not None

        encodings = self._tokenizer.encode_batch(list(texts))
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
        hidden = np.asarray(outputs[0], dtype=np.float32)
        # BAAI/bge-small-en-v1.5 1_Pooling/config.json specifies CLS pooling (index 0).
        cls_vectors = hidden[:, 0, :]
        normalized = _l2_normalize(cls_vectors)
        return [[float(x) for x in row] for row in normalized]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode passage texts WITHOUT query prefix in bounded CPU batches."""
        if not texts:
            return []
        results: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            results.extend(self._encode_batch(batch))
        return results

    def embed_query(self, query: str) -> list[float]:
        """Encode a search query WITH the BGE retrieval instruction prefix."""
        prefixed = f"{self._query_prefix}{query}"
        return self._encode_batch([prefixed])[0]


class HashTestEmbedder:
    """Deterministic unit-norm SHA-256 embedder for fast offline unit and DB tests."""

    def __init__(self, dimension: int = EMBEDDING_DIM) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_one(self, text: str) -> list[float]:
        raw: list[float] = []
        block = 0
        while len(raw) < self._dimension:
            digest = hashlib.sha256(f"{block}:{text}".encode()).digest()
            for idx in range(0, len(digest), 2):
                val = int.from_bytes(digest[idx : idx + 2], "big") / 65535.0
                raw.append(val * 2.0 - 1.0)
                if len(raw) == self._dimension:
                    break
            block += 1
        arr = np.asarray(raw, dtype=np.float32).reshape(1, -1)
        normed = _l2_normalize(arr)[0]
        return [float(x) for x in normed]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(f"{BGE_QUERY_PREFIX}{query}")
