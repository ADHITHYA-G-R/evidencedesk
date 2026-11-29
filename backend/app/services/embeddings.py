"""Embedding provider abstraction, vector serialization and real backends.

Supports:
* ``openai_compatible``: HTTP ``/embeddings`` via ``httpx`` (OpenAI, Ollama,
  vLLM, LM Studio, compatible gateways).
* ``onnx_local``: Offline local inference via ``onnxruntime`` + ``numpy`` +
  pure-Python BERT WordPiece tokenization over ``model.onnx`` and ``vocab.txt``.

Never fabricates random or placeholder embeddings. Unconfigured, missing-model,
invalid-credential, dimension-mismatch and transport failures raise explicit
domain errors.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import threading
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx
import numpy as np
from pydantic import SecretStr

from app.core.config import PROJECT_ROOT, Settings, settings
from app.core.external_requests import guarded_transport


class EmbeddingError(Exception):
    """Base error for embedding provider configuration and generation."""


class EmbeddingUnavailableError(EmbeddingError):
    """No usable embedding provider or local model artifact is available."""


class EmbeddingCredentialsError(EmbeddingError):
    """Missing, rejected or invalid embedding provider credentials."""


class EmbeddingGenerationError(EmbeddingError):
    """Embedding backend request, inference or payload decoding failed."""


class EmbeddingDimensionMismatchError(EmbeddingError):
    """Returned embedding dimensions disagree with the expected model contract."""


@dataclass(frozen=True, slots=True)
class EmbeddingModelIdentity:
    """Truthful identity of the embedding model that produced persisted vectors."""

    provider: str
    model_name: str
    model_version: str
    dimensions: int | None = None

    def __post_init__(self) -> None:
        for field_name, value in (
            ("provider", self.provider),
            ("model_name", self.model_name),
            ("model_version", self.model_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"EmbeddingModelIdentity.{field_name} must be non-empty.")
        if self.dimensions is not None and (
            isinstance(self.dimensions, bool)
            or not isinstance(self.dimensions, int)
            or self.dimensions < 1
        ):
            raise ValueError("EmbeddingModelIdentity.dimensions must be None or int >= 1.")


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Synchronous batch text embedding provider."""

    @property
    def identity(self) -> EmbeddingModelIdentity: ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


def pack_embedding_vector(
    values: Sequence[float],
    *,
    expected_dimensions: int | None = None,
) -> tuple[bytes, int, float]:
    """Validate finite non-zero float vector and pack to little-endian float32."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 1 or arr.size < 1:
        raise EmbeddingGenerationError("Embedding vector must be a non-empty 1D array.")
    if not bool(np.all(np.isfinite(arr))):
        raise EmbeddingGenerationError("Embedding vector contains NaN or Inf values.")
    dims = int(arr.size)
    if expected_dimensions is not None and dims != expected_dimensions:
        raise EmbeddingDimensionMismatchError(
            f"Expected {expected_dimensions}-dimensional embedding, got {dims}."
        )
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 0.0:
        raise EmbeddingGenerationError("Embedding vector has zero L2 norm.")
    le_arr = np.asarray(arr, dtype="<f4")
    return le_arr.tobytes(), dims, norm


def unpack_embedding_vector(blob: bytes, *, dimensions: int) -> np.ndarray:
    """Decode little-endian float32 vector blob and validate byte length."""
    expected_bytes = dimensions * 4
    if len(blob) != expected_bytes:
        raise EmbeddingDimensionMismatchError(
            f"Corrupt embedding blob length {len(blob)}; expected {expected_bytes} bytes "
            f"for dimensions={dimensions}."
        )
    arr = np.frombuffer(blob, dtype="<f4")
    if not bool(np.all(np.isfinite(arr))):
        raise EmbeddingGenerationError("Stored embedding blob contains non-finite values.")
    return arr


def _is_loopback_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    if host in {"localhost", "test", "testserver"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_and_normalize_batch(
    raw_vectors: Sequence[Sequence[float]],
    *,
    expected_count: int,
    expected_dimensions: int | None,
) -> list[list[float]]:
    if len(raw_vectors) != expected_count:
        raise EmbeddingGenerationError(
            f"Embedding response returned {len(raw_vectors)} vector(s) for "
            f"{expected_count} input text(s)."
        )
    batch_dims = expected_dimensions
    result: list[list[float]] = []
    for vec in raw_vectors:
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or arr.size < 1:
            raise EmbeddingGenerationError("Embedding response vector must be 1D and non-empty.")
        if not bool(np.all(np.isfinite(arr))):
            raise EmbeddingGenerationError("Embedding response vector contains NaN or Inf.")
        dims = int(arr.size)
        if batch_dims is None:
            batch_dims = dims
        elif dims != batch_dims:
            raise EmbeddingDimensionMismatchError(
                f"Inconsistent embedding dimensions: expected {batch_dims}, got {dims}."
            )
        norm = float(np.linalg.norm(arr))
        if not math.isfinite(norm) or norm <= 0.0:
            raise EmbeddingGenerationError("Embedding response vector has zero L2 norm.")
        result.append([float(x) for x in arr.tolist()])
    return result


class OpenAICompatibleEmbeddingProvider:
    """Calls an OpenAI-compatible ``POST /embeddings`` endpoint via ``httpx``."""

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        api_key: SecretStr | None = None,
        model_version: str = "1",
        dimensions: int | None = None,
        timeout_seconds: float = 30.0,
        batch_size: int = 32,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise EmbeddingUnavailableError("Embedding base URL cannot be empty.")
        if not model_name.strip():
            raise EmbeddingUnavailableError("Embedding model name must be configured.")
        if api_key is None and not _is_loopback_url(cleaned_url):
            raise EmbeddingCredentialsError(
                "EVIDENCEDESK_EMBEDDING_API_KEY is required for non-local embedding endpoints."
            )
        if api_key is not None and not api_key.get_secret_value().strip():
            raise EmbeddingCredentialsError("Configured embedding API key is empty.")

        self._base_url = cleaned_url
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._batch_size = max(1, batch_size)
        self._transport = transport
        self._dimensions = dimensions
        self._identity = EmbeddingModelIdentity(
            provider="openai_compatible",
            model_name=model_name.strip(),
            model_version=model_version.strip() or "1",
            dimensions=dimensions,
        )

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleEmbeddingProvider(base_url={self._base_url!r}, "
            f"model={self._identity.model_name!r}, api_key='***')"
        )

    @property
    def identity(self) -> EmbeddingModelIdentity:
        return self._identity

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key.get_secret_value()}"

        all_vectors: list[list[float]] = []
        url = f"{self._base_url}/embeddings"
        with httpx.Client(
            timeout=self._timeout_seconds,
            transport=guarded_transport(self._transport),
        ) as client:
            for offset in range(0, len(texts), self._batch_size):
                batch = list(texts[offset : offset + self._batch_size])
                payload: dict[str, Any] = {
                    "model": self._identity.model_name,
                    "input": batch,
                }
                if self._identity.dimensions is not None:
                    payload["dimensions"] = self._identity.dimensions
                try:
                    response = client.post(url, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    raise EmbeddingGenerationError(
                        f"Embedding endpoint request failed: {type(exc).__name__}."
                    ) from exc

                if response.status_code in (401, 403):
                    raise EmbeddingCredentialsError(
                        f"Embedding endpoint rejected credentials (HTTP {response.status_code})."
                    )
                if response.status_code >= 400:
                    raise EmbeddingGenerationError(
                        f"Embedding endpoint returned HTTP {response.status_code}."
                    )

                try:
                    body = response.json()
                    items = body["data"]
                    if not isinstance(items, list):
                        raise TypeError("data must be a list")
                    ordered = sorted(items, key=lambda item: int(item["index"]))
                    raw_vectors = [item["embedding"] for item in ordered]
                except Exception as exc:  # noqa: BLE001
                    raise EmbeddingGenerationError(
                        "Embedding endpoint returned a malformed response payload."
                    ) from exc

                expected_dims = (
                    self._dimensions
                    if self._dimensions is not None
                    else (len(all_vectors[0]) if all_vectors else None)
                )
                normalized = _validate_and_normalize_batch(
                    raw_vectors,
                    expected_count=len(batch),
                    expected_dimensions=expected_dims,
                )
                if self._dimensions is None and normalized:
                    self._dimensions = len(normalized[0])
                    self._identity = EmbeddingModelIdentity(
                        provider=self._identity.provider,
                        model_name=self._identity.model_name,
                        model_version=self._identity.model_version,
                        dimensions=self._dimensions,
                    )
                all_vectors.extend(normalized)
        return all_vectors


class _WordPieceTokenizer:
    """Minimal BERT WordPiece tokenizer over a standard ``vocab.txt`` file."""

    def __init__(
        self,
        vocab: dict[str, int],
        *,
        do_lower_case: bool = True,
        max_length: int = 512,
    ) -> None:
        self._vocab = vocab
        self._do_lower_case = do_lower_case
        self._max_length = max(8, max_length)
        self._cls_id = vocab.get("[CLS]", 101)
        self._sep_id = vocab.get("[SEP]", 102)
        self._unk_id = vocab.get("[UNK]", 100)
        self._pad_id = vocab.get("[PAD]", 0)

    @classmethod
    def from_vocab_file(
        cls,
        vocab_path: Path,
        *,
        do_lower_case: bool = True,
        max_length: int = 512,
    ) -> _WordPieceTokenizer:
        vocab: dict[str, int] = {}
        with vocab_path.open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                token = line.rstrip("\r\n")
                vocab[token] = idx
        if not vocab:
            raise EmbeddingUnavailableError(f"Empty WordPiece vocabulary at {vocab_path.name}.")
        return cls(vocab, do_lower_case=do_lower_case, max_length=max_length)

    def _basic_tokenize(self, text: str) -> list[str]:
        """Mirror ``transformers.BasicTokenizer`` (clean, CJK split, lower/strip accents, punctuation)."""
        cleaned_chars: list[str] = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_control(ch):
                continue
            if _is_whitespace(ch):
                cleaned_chars.append(" ")
            elif _is_cjk_char(cp):
                cleaned_chars.extend((" ", ch, " "))
            else:
                cleaned_chars.append(ch)
        tokens: list[str] = []
        for word in "".join(cleaned_chars).split():
            if self._do_lower_case:
                word = "".join(
                    ch for ch in unicodedata.normalize("NFD", word.lower())
                    if unicodedata.category(ch) != "Mn"
                )
            current: list[str] = []
            for ch in word:
                if _is_punctuation(ch):
                    if current:
                        tokens.append("".join(current))
                        current = []
                    tokens.append(ch)
                else:
                    current.append(ch)
            if current:
                tokens.append("".join(current))
        return tokens

    def _wordpiece(self, word: str) -> list[int]:
        if len(word) > 100:
            return [self._unk_id]
        sub_ids: list[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            matched_id: int | None = None
            while start < end:
                sub = word[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self._vocab:
                    matched_id = self._vocab[sub]
                    break
                end -= 1
            if matched_id is None:
                return [self._unk_id]
            sub_ids.append(matched_id)
            start = end
        return sub_ids

    def encode_batch(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        encoded_rows: list[list[int]] = []
        max_len = 2
        limit = self._max_length - 2
        for text in texts:
            ids: list[int] = []
            for word in self._basic_tokenize(text):
                ids.extend(self._wordpiece(word))
                if len(ids) >= limit:
                    ids = ids[:limit]
                    break
            row = [self._cls_id, *ids, self._sep_id]
            encoded_rows.append(row)
            if len(row) > max_len:
                max_len = len(row)

        batch_size = len(encoded_rows)
        input_ids = np.full((batch_size, max_len), self._pad_id, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
        token_type_ids = np.zeros((batch_size, max_len), dtype=np.int64)
        for idx, row in enumerate(encoded_rows):
            n = len(row)
            input_ids[idx, :n] = row
            attention_mask[idx, :n] = 1
        return input_ids, attention_mask, token_type_ids


def _is_cjk_char(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F
        or 0x2B820 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
    )


def _is_whitespace(ch: str) -> bool:
    return ch in " \t\n\r" or unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    if ch in "\t\n\r":
        return False
    return unicodedata.category(ch) in ("Cc", "Cf")


def _is_punctuation(ch: str) -> bool:
    # BERT treats every non-alphanumeric ASCII character as punctuation, plus Unicode P*.
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _resolve_pooling(directory: Path) -> str:
    """Pooling declared by a sentence-transformers export; mean when undeclared."""
    modules = directory / "modules.json"
    if any(directory.glob("*_Dense")) or "Dense" in (
        modules.read_text(encoding="utf-8", errors="ignore") if modules.is_file() else ""
    ):
        raise EmbeddingUnavailableError(
            "This embedding model needs a Dense projection layer after pooling, which the "
            "local ONNX provider does not implement."
        )
    cfg = _read_json(directory / "1_Pooling" / "config.json")
    if not cfg:
        return "mean"
    if cfg.get("pooling_mode_cls_token") is True:
        modes = ["cls"]
    else:
        modes = []
    if cfg.get("pooling_mode_mean_tokens") is True:
        modes.append("mean")
    if cfg.get("pooling_mode_max_tokens") is True or cfg.get("pooling_mode_mean_sqrt_len_tokens") is True:
        modes.append("unsupported")
    if len(modes) != 1 or modes[0] == "unsupported":
        raise EmbeddingUnavailableError(
            "Unsupported pooling configuration in 1_Pooling/config.json; only a single mean or "
            "CLS pooling mode is supported."
        )
    return modes[0]


class LocalOnnxEmbeddingProvider:
    """Offline local embedding provider backed by ``onnxruntime`` + ``vocab.txt``.

    Supports BERT-family models with a WordPiece ``vocab.txt``, mean or CLS pooling
    (read from ``1_Pooling/config.json``) and no Dense head. The sequence limit comes
    from ``sentence_bert_config.json`` when present, because sentence-transformers
    models are trained at that length rather than at the position-embedding maximum.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        model_name: str | None = None,
        max_length: int | None = None,
        batch_size: int = 32,
        session: Any | None = None,
    ) -> None:
        directory = Path(model_dir)
        model_path = directory / "model.onnx"
        vocab_path = directory / "vocab.txt"
        if not directory.is_dir():
            raise EmbeddingUnavailableError(
                f"Local ONNX model directory does not exist: {directory.name}."
            )
        if not model_path.is_file() or not vocab_path.is_file():
            raise EmbeddingUnavailableError(
                "Local ONNX embedding directory must contain 'model.onnx' and 'vocab.txt'."
            )

        cfg = _read_json(directory / "config.json")
        tcfg = _read_json(directory / "tokenizer_config.json")
        stcfg = _read_json(directory / "sentence_bert_config.json")
        inferred_dims = cfg.get("hidden_size") if isinstance(cfg.get("hidden_size"), int) else None
        do_lower_case = tcfg.get("do_lower_case") if isinstance(tcfg.get("do_lower_case"), bool) else True
        position_limit = (
            cfg["max_position_embeddings"] if isinstance(cfg.get("max_position_embeddings"), int) else 512
        )
        if max_length is None:
            declared = stcfg.get("max_seq_length")
            max_length = declared if isinstance(declared, int) and declared > 0 else 512
        self._max_length = max(8, min(max_length, position_limit))
        self._pooling = _resolve_pooling(directory)
        self._batch_size = max(1, batch_size)

        self._tokenizer = _WordPieceTokenizer.from_vocab_file(
            vocab_path,
            do_lower_case=do_lower_case,
            max_length=self._max_length,
        )
        if session is None:
            try:
                import onnxruntime as ort

                self._session = ort.InferenceSession(
                    str(model_path),
                    providers=["CPUExecutionProvider"],
                )
            except Exception as exc:  # noqa: BLE001
                raise EmbeddingUnavailableError(
                    f"Unable to load ONNX embedding model: {type(exc).__name__}."
                ) from exc
        else:
            self._session = session

        sha = hashlib.sha256()
        with model_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                sha.update(block)
        model_sha = sha.hexdigest()[:12]
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        get_outputs = getattr(self._session, "get_outputs", None)
        output_names = [out.name for out in get_outputs()] if callable(get_outputs) else []
        self._output_name = next(
            (name for name in ("last_hidden_state", "token_embeddings") if name in output_names),
            None,
        )
        self._dimensions = inferred_dims
        # Vectors depend on weights, pooling, sequence limit and tokenizer behaviour, so all
        # are part of the stored identity; changing any of them requires re-embedding.
        self._identity = EmbeddingModelIdentity(
            provider="onnx_local",
            model_name=(model_name or directory.name).strip() or "onnx_local",
            model_version=f"onnx-sha256:{model_sha};pool={self._pooling};max={self._max_length};wp=2",
            dimensions=inferred_dims,
        )

    @property
    def identity(self) -> EmbeddingModelIdentity:
        return self._identity

    @property
    def pooling(self) -> str:
        return self._pooling

    @property
    def max_length(self) -> int:
        return self._max_length

    def _embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        input_ids, attention_mask, token_type_ids = self._tokenizer.encode_batch(texts)
        feeds: dict[str, np.ndarray] = {}
        if "input_ids" in self._input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = token_type_ids

        try:
            outputs = self._session.run(
                [self._output_name] if self._output_name else None, feeds
            )
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingGenerationError(
                f"ONNX inference failed: {type(exc).__name__}."
            ) from exc

        if not outputs:
            raise EmbeddingGenerationError("ONNX model returned no outputs.")
        tensor = np.asarray(outputs[0], dtype=np.float32)
        if tensor.ndim == 3:
            if self._pooling == "cls":
                pooled = tensor[:, 0, :]
            else:
                mask = attention_mask[:, :, None].astype(np.float32)
                summed = np.sum(tensor * mask, axis=1)
                counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
                pooled = summed / counts
        elif tensor.ndim == 2:
            pooled = tensor
        else:
            raise EmbeddingGenerationError(
                f"Unexpected ONNX output tensor rank {tensor.ndim}; expected 2 or 3."
            )

        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not bool(np.all(np.isfinite(norms))) or bool(np.any(norms <= 0.0)):
            raise EmbeddingGenerationError("ONNX inference produced zero-norm or NaN vector.")
        return pooled / norms

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        batches = [
            self._embed_batch(texts[offset : offset + self._batch_size])
            for offset in range(0, len(texts), self._batch_size)
        ]
        unit_vectors = np.concatenate(batches, axis=0)
        normalized = _validate_and_normalize_batch(
            unit_vectors.tolist(),
            expected_count=len(texts),
            expected_dimensions=self._dimensions,
        )
        if self._dimensions is None and normalized:
            self._dimensions = len(normalized[0])
            self._identity = EmbeddingModelIdentity(
                provider=self._identity.provider,
                model_name=self._identity.model_name,
                model_version=self._identity.model_version,
                dimensions=self._dimensions,
            )
        return normalized


_ONNX_CACHE: dict[tuple[Any, ...], LocalOnnxEmbeddingProvider] = {}
_ONNX_CACHE_LOCK = threading.Lock()


def _cached_onnx_provider(
    model_dir: str,
    *,
    model_name: str | None,
    max_length: int | None,
    batch_size: int,
) -> LocalOnnxEmbeddingProvider:
    """Load (and hash) the ONNX model once per process instead of on every request.

    A relative directory is resolved against the project root, not the launch directory.
    """
    configured = Path(model_dir).expanduser()
    model_dir = str(configured if configured.is_absolute() else PROJECT_ROOT / configured)
    model_path = Path(model_dir) / "model.onnx"
    try:
        stat = model_path.stat()
        file_key: tuple[Any, ...] = (stat.st_size, stat.st_mtime_ns)
    except OSError:
        file_key = (None, None)
    key = (str(Path(model_dir).resolve()), model_name, max_length, batch_size, *file_key)
    with _ONNX_CACHE_LOCK:
        cached = _ONNX_CACHE.get(key)
        if cached is None:
            cached = LocalOnnxEmbeddingProvider(
                model_dir, model_name=model_name, max_length=max_length, batch_size=batch_size
            )
            _ONNX_CACHE.clear()
            _ONNX_CACHE[key] = cached
        return cached


def build_embedding_provider(app_settings: Settings = settings) -> EmbeddingProvider | None:
    """Instantiate the configured embedding provider, or ``None`` if disabled."""
    mode = (app_settings.embedding_provider or "none").strip().lower()
    if mode in ("", "none", "disabled"):
        return None
    if mode == "openai_compatible":
        if not app_settings.embedding_model or not app_settings.embedding_model.strip():
            raise EmbeddingUnavailableError(
                "EMBEDDING_MODEL must be set when EMBEDDING_PROVIDER='openai_compatible'."
            )
        return OpenAICompatibleEmbeddingProvider(
            base_url=app_settings.embedding_base_url,
            model_name=app_settings.embedding_model,
            api_key=app_settings.embedding_api_key,
            model_version=app_settings.embedding_model_version,
            dimensions=app_settings.embedding_dimensions,
            timeout_seconds=app_settings.embedding_timeout_seconds,
            batch_size=app_settings.embedding_batch_size,
        )
    if mode == "onnx_local":
        if not app_settings.onnx_embedding_model_dir:
            raise EmbeddingUnavailableError(
                "ONNX_EMBEDDING_MODEL_DIR must be set when EMBEDDING_PROVIDER='onnx_local'."
            )
        return _cached_onnx_provider(
            app_settings.onnx_embedding_model_dir,
            model_name=app_settings.embedding_model,
            max_length=app_settings.onnx_embedding_max_length,
            batch_size=app_settings.embedding_batch_size,
        )
    raise EmbeddingUnavailableError(
        f"Unsupported EMBEDDING_PROVIDER='{app_settings.embedding_provider}'. "
        "Supported values: 'none', 'openai_compatible', 'onnx_local'."
    )
