"""Unit tests for Phase 2 engineering improvements:
- Unicode hyphen (U+2010/U+2011), NFC, soft-hyphen, and NBSP canonicalization in clean.py;
- Zero-truncation overlapping chunked encoding + L2 pooling in EmbeddingBlock;
- Pure-NumPy experimental S-norm, split-conformal abstention, and length-regime guardrails.
"""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

from stylo.config import load_config, with_overrides
from stylo.features.embeddings import EmbeddingBlock
from stylo.features.registry import build_blocks
from stylo.models.open_set import (
    ConformalAbstentionGate,
    assess_length_regime,
    beta_binomial_upper_quantile,
    clopper_pearson_upper,
    symmetric_snorm,
    top1_margin_score,
)
from stylo.pipeline import clean


# --------------------------------------------------------------------------- #
# clean.py Unicode canonicalization & hyphen preservation
# --------------------------------------------------------------------------- #
def test_canonicalize_unicode_preserves_hyphens_and_repairs_nfd_and_soft_hyphen():
    raw = "какой\u2010то из\u2011за про\u00adизведение мои\u0306\u00a0текст\u200b!"
    assert clean.canonicalize_unicode(raw) == "какой-то из-за произведение мой текст!"


def test_normalize_dashes_keeps_unicode_hyphens_intact_and_spaces_real_dashes():
    assert clean.normalize_dashes("какой\u2010то и из\u2011за") == "какой-то и из-за"
    assert clean.normalize_dashes("он\u2014пришёл") == "он — пришёл"
    assert clean.normalize_dashes("1920\u20131930") == "1920 — 1930"
    assert clean.normalize_dashes("слово--слово") == "слово — слово"


def test_normalize_full_pipeline_preserves_hyphenated_words_and_nfd_cyrillic(monkeypatch):
    fake_nlp = lambda text: types.SimpleNamespace(ents=[])
    monkeypatch.setattr(clean, "load_ner", lambda model, fallback: fake_nlp)
    raw = "Какой\u2010то\u00a0про\u00adизведение мои\u0306 \u2014 е\u0308жик из\u2011за угла."
    out = clean.normalize(raw, model="unused", fallback=None)
    assert out == "Какой-то произведение мой — ежик из-за угла."


# --------------------------------------------------------------------------- #
# EmbeddingBlock overlapping chunked pooling & cache isolation
# --------------------------------------------------------------------------- #
class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr)

    def unsqueeze(self, axis: int) -> "_FakeTensor":
        return _FakeTensor(np.expand_dims(self._arr, axis=axis))

    def float(self) -> "_FakeTensor":
        return _FakeTensor(self._arr.astype(np.float32))

    def sum(self, axis: int) -> "_FakeTensor":
        return _FakeTensor(self._arr.sum(axis=axis))

    def clamp(self, min: float) -> "_FakeTensor":
        return _FakeTensor(np.maximum(self._arr, min))

    def __mul__(self, other: "_FakeTensor") -> "_FakeTensor":
        return _FakeTensor(self._arr * other._arr)

    def __truediv__(self, other: "_FakeTensor") -> "_FakeTensor":
        return _FakeTensor(self._arr / other._arr)

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeNoGrad:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _attach_fake_chunk_runtime(block: EmbeddingBlock):
    class FakeTok:
        pad_token_id = 0

        def num_special_tokens_to_add(self, pair: bool = False) -> int:
            return 2

        def build_inputs_with_special_tokens(self, ids: list[int]) -> list[int]:
            return [101] + list(ids) + [102]

        def __call__(self, text, add_special_tokens=True, truncation=True, **kwargs):
            # Each whitespace token maps to a deterministic positive integer ID.
            ids = [sum(ord(ch) for ch in tok) % 97 + 1 for tok in text.split()]
            return {"input_ids": ids}

    def fake_model(input_ids, attention_mask):
        # Embed each token ID into 3 deterministic features so tail tokens visibly alter output.
        raw = input_ids._arr.astype(np.float32)
        h = np.stack([raw, raw * 0.5, (raw % 7) + 1.0], axis=-1)
        return types.SimpleNamespace(last_hidden_state=_FakeTensor(h))

    fake_torch = types.SimpleNamespace(
        long="int64",
        no_grad=lambda: _FakeNoGrad(),
        tensor=lambda arr, dtype=None, device=None: _FakeTensor(np.asarray(arr, dtype=np.int64)),
    )
    block._tok = FakeTok()
    block._model = fake_model
    block._torch = fake_torch
    block._device = "cpu"
    block._dimension = 3
    block._ensure_model = lambda: None


def test_embedding_block_chunked_encoding_sees_tail_tokens_and_l2_normalizes(tmp_path):
    block = EmbeddingBlock(
        cache_dir=tmp_path,
        max_length=8,
        chunk_stride=4,
        l2_normalize=True,
        batch_size=2,
    )
    _attach_fake_chunk_runtime(block)
    prefix = " ".join(f"w{i}" for i in range(10))
    t1 = prefix + " alpha beta"
    t2 = prefix + " zzz yyy"
    vecs = block.transform([t1, t2], []).toarray()

    assert vecs.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), [1.0, 1.0], atol=1e-5)
    # Tail tokens past max_length=8 must influence the pooled embedding (zero silent truncation).
    assert not np.allclose(vecs[0], vecs[1])


def test_embedding_block_chunked_cache_keys_never_collide_with_truncated(monkeypatch, tmp_path):
    rev = "a" * 40
    trunc = EmbeddingBlock(cache_dir=tmp_path, revision=rev, max_length=256)
    chunked = EmbeddingBlock(cache_dir=tmp_path, revision=rev, max_length=256, chunk_stride=128)
    chunked_l2 = EmbeddingBlock(
        cache_dir=tmp_path, revision=rev, max_length=256, chunk_stride=128, l2_normalize=True
    )
    for b in (trunc, chunked, chunked_l2):
        b._dimension = 4
        b._device = "cpu"
        monkeypatch.setattr(b, "_ensure_model", lambda: None)
        monkeypatch.setattr(b, "_runtime_identity", lambda: {"device": "cpu"})

    keys = {b._key("пример текста") for b in (trunc, chunked, chunked_l2)}
    assert len(keys) == 3


def test_embedding_block_validation_adapter_disables_cache_and_registry_forwarding(tmp_path):
    with pytest.raises(ValueError, match="chunk_stride"):
        EmbeddingBlock(max_length=16, chunk_stride=0)
    with pytest.raises(ValueError, match="chunk_stride"):
        EmbeddingBlock(max_length=16, chunk_stride=15)
    with pytest.raises(ValueError, match="l2_normalize"):
        EmbeddingBlock(l2_normalize="yes")  # type: ignore[arg-type]

    adapted = EmbeddingBlock(
        cache_dir=tmp_path,
        revision="a" * 40,
        adapter_path=str(tmp_path / "lora"),
    )
    assert not adapted._cache_enabled()

    cfg = with_overrides(
        load_config(),
        {
            "paths.data": str(tmp_path),
            "features.embeddings.enabled": True,
            "features.embeddings.max_length": 448,
            "features.embeddings.chunk_stride": 320,
            "features.embeddings.l2_normalize": True,
        },
    )
    block = next(b for b in build_blocks(cfg) if b.name == "embeddings")
    assert block.max_length == 448
    assert block.chunk_stride == 320
    assert block.l2_normalize is True


# --------------------------------------------------------------------------- #
# open_set.py: S-norm, split-conformal abstention & regime guardrails
# --------------------------------------------------------------------------- #
def test_symmetric_snorm_and_top1_margin_score():
    sim_qc = np.array([[0.9, 0.2], [0.1, 0.8]])
    sim_qm = np.array([[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5]])
    sim_cm = np.array([[0.1, 0.2, 0.35, 0.45], [0.0, 0.1, 0.2, 0.3]])

    sn = symmetric_snorm(sim_qc, sim_qm, sim_cm)
    assert sn.shape == (2, 2)
    # Manual check for entry (0, 0):
    mu_q0, sd_q0 = sim_qm[0].mean(), sim_qm[0].std(ddof=0)
    mu_c0, sd_c0 = sim_cm[0].mean(), sim_cm[0].std(ddof=0)
    expected_00 = 0.5 * ((0.9 - mu_q0) / sd_q0 + (0.9 - mu_c0) / sd_c0)
    assert sn[0, 0] == pytest.approx(expected_00)

    # Exact manual check for AS-norm (top_k=2):
    sn_topk = symmetric_snorm(sim_qc, sim_qm, sim_cm, top_k=2)
    mu_q_top = np.mean([0.3, 0.4])
    sd_q_top = np.std([0.3, 0.4], ddof=0)
    mu_c_top = np.mean([0.35, 0.45])
    sd_c_top = np.std([0.35, 0.45], ddof=0)
    expected_top_00 = 0.5 * ((0.9 - mu_q_top) / sd_q_top + (0.9 - mu_c_top) / sd_c_top)
    assert sn_topk.shape == (2, 2)
    assert sn_topk[0, 0] == pytest.approx(expected_top_00)

    pred, score = top1_margin_score(sn, margin_weight=0.5)
    np.testing.assert_array_equal(pred, [0, 1])
    assert score[0] == pytest.approx(sn[0, 0] + 0.5 * (sn[0, 0] - sn[0, 1]))


def test_conformal_abstention_strict_rule_fail_closed_and_exact_bounds():
    gate = ConformalAbstentionGate.fit(np.arange(1, 61, dtype=float), alpha=0.05)
    assert gate.n_cal == 60
    assert gate.rank == 58
    assert gate.threshold == 58.0
    # Strict inequality: equality at threshold is rejected.
    np.testing.assert_array_equal(gate.accept_mask([57.9, 58.0, 58.0001]), [False, False, True])

    # Matches Phase 2 Astra audit §7 exact Beta-Binomial and Clopper-Pearson values:
    assert gate.predictive_false_accept_upper(320, level=0.95) == 34
    assert beta_binomial_upper_quantile(400, 381, 320, level=0.95) == 25
    assert clopper_pearson_upper(2, 320, alpha=0.05) == pytest.approx(0.01954, abs=1e-4)
    assert clopper_pearson_upper(11, 320, alpha=0.05) == pytest.approx(0.05626, abs=1e-4)

    # Too few calibration points for alpha=0.05 -> fail closed (tau=+inf, accepts nothing).
    tiny = ConformalAbstentionGate.fit(np.arange(1, 11, dtype=float), alpha=0.05)
    assert math.isinf(tiny.threshold) and tiny.threshold > 0
    assert not tiny.accept_mask([1e9]).any()


def test_assess_length_regime_enforces_two_regime_guardrails():
    # Classic literature always stays on classical pipeline even with opt-in flag.
    adv_classic = assess_length_regime(
        300, domain="classic_literature", experimental_short_text_hybrid=True
    )
    assert adv_classic.recommended_engine == "classical_pipeline"
    assert adv_classic.experimental is False

    # Long modern prose (>= 1000 words) stays on classical pipeline.
    adv_long = assess_length_regime(
        1500, domain="modern_prose", experimental_short_text_hybrid=True
    )
    assert adv_long.recommended_engine == "classical_pipeline"

    # Short modern prose requires explicit opt-in flag.
    adv_short_default = assess_length_regime(300, domain="modern_prose")
    assert adv_short_default.recommended_engine == "classical_pipeline"
    adv_short_optin = assess_length_regime(
        300, domain="modern_prose", experimental_short_text_hybrid=True
    )
    assert adv_short_optin.recommended_engine == "experimental_short_text_hybrid"
    assert adv_short_optin.experimental is True

    # Transition band defaults to classical.
    adv_mid = assess_length_regime(700, domain="modern_prose", experimental_short_text_hybrid=True)
    assert adv_mid.recommended_engine == "transition_classical_default"


def test_split_token_windows_transformers_v5_bos_eos_fallback():
    """When build_inputs_with_special_tokens is absent (transformers 5.x), wrap with BOS/EOS."""
    from stylo.features.embeddings import EmbeddingBlock

    class _V5Tok:
        bos_token_id = 0
        eos_token_id = 2

        def num_special_tokens_to_add(self, pair=False):
            return 2

    emb = EmbeddingBlock(max_length=8, chunk_stride=4)
    emb._tok = _V5Tok()
    wins = emb._split_token_windows([10, 11, 12, 13, 14, 15, 16, 17])
    assert wins == [[0, 10, 11, 12, 13, 14, 15, 2], [0, 14, 15, 16, 17, 2]]

