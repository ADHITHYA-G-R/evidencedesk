"""Local ONNX embedding provider: pooling, limits, tokenizer fidelity and caching.

Uses a synthetic vocabulary and a fake ONNX session, so no model is downloaded. Parity with the
reference Hugging Face tokenizer and real ONNX weights is checked by the setup verification
described in the README, not here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.services import embeddings
from app.services.embeddings import (
    EmbeddingUnavailableError,
    LocalOnnxEmbeddingProvider,
    _WordPieceTokenizer,
)

VOCAB = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
    "hello", "world", "hotel", "limit", "inr", "6", ",", "500", ".", "-", "(", ")", "#", "$", "+",
    "cafe", "play", "##ing", "un", "##believ", "##able", "中", "文",
]  # fmt: skip


class _Meta:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSession:
    """Returns a per-token hidden state whose first token and mean differ, so pooling is observable."""

    def __init__(self, outputs: list[str] | None = None) -> None:
        self.outputs = outputs or ["last_hidden_state"]
        self.last_feeds: dict[str, np.ndarray] = {}
        self.requested_outputs: list[str] | None = None
        self.calls = 0

    def get_inputs(self):  # noqa: ANN201
        return [_Meta("input_ids"), _Meta("attention_mask"), _Meta("token_type_ids")]

    def get_outputs(self):  # noqa: ANN201
        return [_Meta(name) for name in self.outputs]

    def run(self, output_names, feeds):  # noqa: ANN001, ANN201
        self.calls += 1
        self.last_feeds = feeds
        self.requested_outputs = output_names
        ids = feeds["input_ids"]
        hidden = np.zeros((ids.shape[0], ids.shape[1], 3), dtype=np.float32)
        hidden[:, 0, 0] = 1.0  # [CLS] position points along axis 0
        hidden[:, 1:, 1] = 1.0  # every other position points along axis 1
        return [hidden]


def _model_dir(tmp_path: Path, *, pooling: dict | None = None, st_config: dict | None = None, extra: dict | None = None) -> Path:
    directory = tmp_path / "model"
    directory.mkdir(parents=True)
    (directory / "model.onnx").write_bytes(b"synthetic-onnx")
    (directory / "vocab.txt").write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    (directory / "config.json").write_text(
        json.dumps({"hidden_size": 3, "max_position_embeddings": 512}), encoding="utf-8"
    )
    (directory / "tokenizer_config.json").write_text(json.dumps({"do_lower_case": True}), encoding="utf-8")
    if st_config is not None:
        (directory / "sentence_bert_config.json").write_text(json.dumps(st_config), encoding="utf-8")
    if pooling is not None:
        (directory / "1_Pooling").mkdir()
        (directory / "1_Pooling" / "config.json").write_text(json.dumps(pooling), encoding="utf-8")
    for name, content in (extra or {}).items():
        (directory / name).write_text(json.dumps(content), encoding="utf-8")
    return directory


def test_cls_pooling_is_read_from_the_model_configuration(tmp_path: Path) -> None:
    directory = _model_dir(tmp_path, pooling={"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False})
    provider = LocalOnnxEmbeddingProvider(directory, session=_FakeSession())
    assert provider.pooling == "cls"
    vector = provider.embed_texts(["hello world"])[0]
    assert vector == pytest.approx([1.0, 0.0, 0.0])
    assert "pool=cls" in provider.identity.model_version


def test_mean_pooling_is_the_default_and_ignores_padding(tmp_path: Path) -> None:
    directory = _model_dir(tmp_path, pooling={"pooling_mode_mean_tokens": True})
    provider = LocalOnnxEmbeddingProvider(directory, session=_FakeSession())
    assert provider.pooling == "mean"
    short, long = provider.embed_texts(["hello", "hello world hello world"])
    expected_short = np.array([1.0, 2.0, 0.0]) / np.sqrt(5.0)  # tokens: CLS, hello, SEP
    assert short == pytest.approx(expected_short.tolist(), abs=1e-6)
    assert float(np.linalg.norm(long)) == pytest.approx(1.0, abs=1e-6)

    without_config = LocalOnnxEmbeddingProvider(_model_dir(tmp_path / "b"), session=_FakeSession())
    assert without_config.pooling == "mean"


@pytest.mark.parametrize(
    "pooling",
    [
        {"pooling_mode_max_tokens": True},
        {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": True},
        {"pooling_mode_mean_sqrt_len_tokens": True},
        {"pooling_mode_cls_token": False, "pooling_mode_mean_tokens": False},
    ],
)
def test_unsupported_pooling_is_rejected_instead_of_silently_misused(tmp_path: Path, pooling: dict) -> None:
    directory = _model_dir(tmp_path, pooling=pooling)
    with pytest.raises(EmbeddingUnavailableError, match="pooling"):
        LocalOnnxEmbeddingProvider(directory, session=_FakeSession())


def test_models_that_need_a_dense_projection_are_rejected(tmp_path: Path) -> None:
    directory = _model_dir(tmp_path, extra={"modules.json": [{"type": "sentence_transformers.models.Dense"}]})
    with pytest.raises(EmbeddingUnavailableError, match="Dense"):
        LocalOnnxEmbeddingProvider(directory, session=_FakeSession())

    other = _model_dir(tmp_path / "x")
    (other / "2_Dense").mkdir()
    with pytest.raises(EmbeddingUnavailableError, match="Dense"):
        LocalOnnxEmbeddingProvider(other, session=_FakeSession())


def test_sequence_limit_comes_from_sentence_transformers_config_and_can_be_overridden(tmp_path: Path) -> None:
    directory = _model_dir(tmp_path, st_config={"max_seq_length": 64})
    assert LocalOnnxEmbeddingProvider(directory, session=_FakeSession()).max_length == 64
    assert LocalOnnxEmbeddingProvider(directory, max_length=32, session=_FakeSession()).max_length == 32
    # Never beyond the model's position embeddings.
    assert LocalOnnxEmbeddingProvider(directory, max_length=4096, session=_FakeSession()).max_length == 512

    session = _FakeSession()
    provider = LocalOnnxEmbeddingProvider(directory, max_length=16, session=session)
    provider.embed_texts([" ".join(["hello"] * 100)])
    assert session.last_feeds["input_ids"].shape[1] == 16
    assert session.last_feeds["input_ids"][0, 0] == 2 and session.last_feeds["input_ids"][0, -1] == 3


def test_identity_changes_when_pooling_or_limit_changes(tmp_path: Path) -> None:
    mean = LocalOnnxEmbeddingProvider(_model_dir(tmp_path / "a", pooling={"pooling_mode_mean_tokens": True}), session=_FakeSession())
    cls = LocalOnnxEmbeddingProvider(_model_dir(tmp_path / "b", pooling={"pooling_mode_cls_token": True}), session=_FakeSession())
    short = LocalOnnxEmbeddingProvider(_model_dir(tmp_path / "c"), max_length=64, session=_FakeSession())
    versions = {mean.identity.model_version, cls.identity.model_version, short.identity.model_version}
    assert len(versions) == 3  # stored vectors from one configuration are never mixed with another


def test_hidden_state_output_is_selected_by_name_and_batches_are_split(tmp_path: Path) -> None:
    directory = _model_dir(tmp_path)
    session = _FakeSession(outputs=["pooler_output", "last_hidden_state"])
    provider = LocalOnnxEmbeddingProvider(directory, batch_size=2, session=session)
    vectors = provider.embed_texts(["hello"] * 5)
    assert len(vectors) == 5
    assert session.calls == 3
    assert session.requested_outputs == ["last_hidden_state"]


def test_basic_tokenizer_matches_bert_for_punctuation_symbols_controls_and_cjk() -> None:
    vocab = {token: index for index, token in enumerate(VOCAB)}
    tokenizer = _WordPieceTokenizer(vocab, do_lower_case=True, max_length=64)
    basic = tokenizer._basic_tokenize  # noqa: SLF001

    # ASCII symbols split like punctuation (BERT), including "$", "+" and "#".
    assert basic("INR 6,500 ($5) a+b #1") == ["inr", "6", ",", "500", "(", "$", "5", ")", "a", "+", "b", "#", "1"]
    assert basic("Hotel-limit.") == ["hotel", "-", "limit", "."]
    # Control and zero-width format characters are removed, not turned into separators.
    assert basic("hel\u200blo wor\x07ld") == ["hello", "world"]
    assert basic("a\u00a0b\tc") == ["a", "b", "c"]
    # Accents are stripped when lower-casing; CJK ideographs become single tokens.
    assert basic("Café") == ["cafe"]
    assert basic("中文x") == ["中", "文", "x"]

    ids, mask, _types = tokenizer.encode_batch(["Unbelievable playing"])
    names = [VOCAB[i] for i in ids[0] if i]
    assert names == ["[CLS]", "un", "##believ", "##able", "play", "##ing", "[SEP]"]
    assert mask[0].sum() == len(names)
    unknown, _, _ = tokenizer.encode_batch(["zzzz"])
    assert VOCAB[int(unknown[0, 1])] == "[UNK]"


def test_provider_instances_are_cached_per_model_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = _model_dir(tmp_path)
    created: list[Path] = []

    class _Counting(LocalOnnxEmbeddingProvider):
        def __init__(self, model_dir, **kwargs):  # noqa: ANN001, ANN003
            created.append(Path(model_dir))
            super().__init__(model_dir, session=_FakeSession(), **kwargs)

    monkeypatch.setattr(embeddings, "LocalOnnxEmbeddingProvider", _Counting)
    embeddings._ONNX_CACHE.clear()  # noqa: SLF001
    first = embeddings._cached_onnx_provider(str(directory), model_name="m", max_length=None, batch_size=8)  # noqa: SLF001
    second = embeddings._cached_onnx_provider(str(directory), model_name="m", max_length=None, batch_size=8)  # noqa: SLF001
    assert first is second and len(created) == 1

    (directory / "model.onnx").write_bytes(b"synthetic-onnx-replaced-with-new-weights")
    third = embeddings._cached_onnx_provider(str(directory), model_name="m", max_length=None, batch_size=8)  # noqa: SLF001
    assert third is not first and len(created) == 2
    embeddings._ONNX_CACHE.clear()  # noqa: SLF001


def test_relative_model_directory_is_resolved_against_the_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []

    class _Recording(LocalOnnxEmbeddingProvider):
        def __init__(self, model_dir, **kwargs):  # noqa: ANN001, ANN003
            seen.append(Path(model_dir))
            raise EmbeddingUnavailableError("stop here")

    monkeypatch.setattr(embeddings, "LocalOnnxEmbeddingProvider", _Recording)
    monkeypatch.setattr(embeddings, "PROJECT_ROOT", tmp_path)
    embeddings._ONNX_CACHE.clear()  # noqa: SLF001
    with pytest.raises(EmbeddingUnavailableError):
        embeddings._cached_onnx_provider("models/bge-small-en-v1.5", model_name=None, max_length=None, batch_size=8)  # noqa: SLF001
    assert seen == [tmp_path / "models" / "bge-small-en-v1.5"]
