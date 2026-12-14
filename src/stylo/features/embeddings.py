"""Контекстные эмбеддинги (ruBERT, mean-pooled) — ЭКСПЕРИМЕНТАЛЬНЫЙ блок.

ВНИМАНИЕ — РИСК УТЕЧКИ ТЕМЫ: BERT кодирует прежде всего тему/семантику, а в корпусе
по 2–8 книг на автора темы коррелируют с автором. Поэтому LOBO-точность с эмбеддингами
может отражать тему, а не стиль. Блок off по умолчанию и используется ТОЛЬКО в
topic-controlled эксперименте (см. eval/sweep.py: cross-topic фолд) и всегда
сравнивается с char-baseline.

Зависимости (torch/transformers) импортируются лениво — нужны лишь при enabled=true.
Disk cache v2 binds text, immutable model/tokenizer commits, inference settings,
pooling, dimension and numerical runtime. Pass full 40-hex commit IDs through
``revision`` and optionally ``tokenizer_revision`` (defaults to ``revision``).
Branches, tags, unspecified revisions and local model directories disable disk
caching; inference remains available. Model loading is still lazy, including
when checking cached vector dimensions. Old sha1(text+model) cache files are
ignored and can be removed separately; they are never migrated or reused.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import logging
import os
import pathlib
import re
import tempfile
from typing import List, Optional

import numpy as np
from scipy.sparse import csr_matrix
from ..jsonio import dumps_strict
from .base import FeatureBlock

log = logging.getLogger("stylo.features.embeddings")


class EmbeddingBlock(FeatureBlock):
    group = "embeddings"
    name = "embeddings"

    def __init__(self, model_name: str = "ai-forever/ruBert-base",
                 batch_size: int = 16, max_length: int = 256,
                 cache_dir: str | pathlib.Path = "data/emb_cache",
                 revision: Optional[str] = None,
                 tokenizer_revision: Optional[str] = None,
                 chunk_stride: Optional[int] = None,
                 l2_normalize: bool = False,
                 adapter_path: Optional[str] = None):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("embedding batch_size must be a positive integer")
        if type(max_length) is not int or max_length <= 0:
            raise ValueError("embedding max_length must be a positive integer")
        if type(l2_normalize) is not bool:
            raise ValueError("embedding l2_normalize must be a bool")
        if chunk_stride is not None:
            if type(chunk_stride) is not int or chunk_stride <= 0:
                raise ValueError("embedding chunk_stride must be a positive integer or None")
            if max_length < 4:
                raise ValueError("embedding max_length must be >= 4 when chunk_stride is set")
            if chunk_stride > max_length - 2:
                raise ValueError(
                    "embedding chunk_stride must not exceed max_length - 2"
                )
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.cache_dir = pathlib.Path(cache_dir)
        self.revision = revision
        self.tokenizer_revision = revision if tokenizer_revision is None else tokenizer_revision
        self.chunk_stride = chunk_stride
        self.l2_normalize = l2_normalize
        self.adapter_path = adapter_path
        self._tok = None
        self._model = None
        self._torch = None
        self._dimension = None
        if not self._cache_enabled():
            log.warning(
                "Embedding disk cache disabled: model and tokenizer require immutable "
                "40-hex commit revisions and a remote model ID."
            )

    def __setstate__(self, state):
        # Old pickled models remain usable but their unbound disk cache is disabled.
        super().__setstate__(state)
        defaults = {
            "revision": None,
            "tokenizer_revision": None,
            "_dimension": None,
            "chunk_stride": None,
            "l2_normalize": False,
            "adapter_path": None,
        }
        for key, value in defaults.items():
            self.__dict__.setdefault(key, value)
            if isinstance(self.__dict__.get("_ctor_state"), dict):
                self._ctor_state.setdefault(key, value)

    def _cache_enabled(self) -> bool:
        if self.adapter_path is not None:
            return False
        revisions = (self.revision, self.tokenizer_revision)
        return (
            not pathlib.Path(self.model_name).is_dir()
            and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value)
                    for value in revisions)
        )

    def _ensure_model(self):
        if self._model is None:
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "Для embeddings нужен extra: pip install '.[embeddings]' "
                    "(torch, transformers)."
                ) from exc
            self._torch = torch
            self._tok = AutoTokenizer.from_pretrained(
                self.model_name, revision=self.tokenizer_revision
            )
            self._model = AutoModel.from_pretrained(self.model_name, revision=self.revision)
            if self.adapter_path is not None:
                try:
                    from peft import PeftModel
                except ImportError as exc:  # pragma: no cover
                    raise ImportError(
                        "Для adapter_path нужен пакет peft (pip install peft)."
                    ) from exc
                self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
            self._model.eval()
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self._device)
            log.info("ruBERT %s загружена на %s", self.model_name, self._device)
        dimension = getattr(self._model.config, "hidden_size", None)
        if type(dimension) is not int or dimension <= 0:
            raise ValueError("embedding model config requires a positive hidden_size")
        self._dimension = dimension

    def _runtime_identity(self) -> dict:
        versions = {}
        for package in ("numpy", "torch", "transformers", "tokenizers"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        versions["device"] = self._device
        if self._device == "cuda":
            versions["cuda"] = self._torch.version.cuda
            versions["gpu"] = self._torch.cuda.get_device_name()
        return versions

    def _key(self, text: str) -> str:
        if not self._cache_enabled():
            raise ValueError("embedding cache identity requires immutable commit revisions")
        self._ensure_model()
        pooling = (
            "attention_mask_mean_including_special_tokens.v1"
            if self.chunk_stride is None and not self.l2_normalize
            else "chunked_attention_mask_mean.v1"
        )
        identity = {
            "schema": "stylo.embedding-cache.v2",
            "model_name": self.model_name,
            "model_revision": self.revision,
            "tokenizer_revision": self.tokenizer_revision,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "pooling": pooling,
            "dtype": "float32",
            "dimension": self._dimension,
            "runtime": self._runtime_identity(),
            "text": text,
        }
        if self.chunk_stride is not None or self.l2_normalize:
            identity["chunk_stride"] = self.chunk_stride
            identity["l2_normalize"] = self.l2_normalize
        return hashlib.sha256(
            dumps_strict(identity, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def _cache_path(self, text: str) -> pathlib.Path:
        key = self._key(text)
        return self.cache_dir / "v2" / key[:2] / f"{key}.npy"

    def _validate_array(self, values, shape: tuple[int, ...]) -> np.ndarray:
        array = np.asarray(values)
        if array.shape != shape or array.dtype.kind not in "fiu":
            raise ValueError(f"embedding array must be numeric with shape {shape}")
        with np.errstate(over="ignore", invalid="ignore"):
            array = array.astype(np.float32)
        if not np.all(np.isfinite(array)):
            raise ValueError("embedding array must contain only finite float32 values")
        return array

    def _cached(self, text: str) -> Optional[np.ndarray]:
        if not self._cache_enabled():
            return None
        p = self._cache_path(text)
        try:
            vector = np.load(p, allow_pickle=False)
            if not isinstance(vector, np.ndarray):
                vector.close()
                return None
            if vector.dtype != np.float32:
                return None
            return self._validate_array(vector, (self._dimension,))
        except (OSError, ValueError, EOFError):
            return None

    def _store(self, text: str, vec: np.ndarray) -> None:
        if not self._cache_enabled():
            return
        p = self._cache_path(text)
        vector = self._validate_array(vec, (self._dimension,))
        p.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=p.parent, suffix=".npy", delete=False) as stream:
                temporary_path = pathlib.Path(stream.name)
                np.save(stream, vector, allow_pickle=False)
            os.replace(temporary_path, p)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _l2_rows(self, arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)

    def _split_token_windows(self, raw_ids: List[int]) -> List[List[int]]:
        n_special = 2
        if hasattr(self._tok, "num_special_tokens_to_add"):
            n_special = max(0, int(self._tok.num_special_tokens_to_add(pair=False)))
        inner_max = max(1, self.max_length - n_special)
        if len(raw_ids) <= inner_max:
            windows = [raw_ids]
        else:
            windows = []
            step = self.chunk_stride if self.chunk_stride is not None else inner_max
            for pos in range(0, len(raw_ids), step):
                windows.append(raw_ids[pos:pos + inner_max])
                if pos + inner_max >= len(raw_ids):
                    break
        if hasattr(self._tok, "build_inputs_with_special_tokens"):
            return [self._tok.build_inputs_with_special_tokens(w) for w in windows]
        bos = getattr(self._tok, "bos_token_id", None)
        if bos is None:
            bos = getattr(self._tok, "cls_token_id", None)
        eos = getattr(self._tok, "eos_token_id", None)
        if eos is None:
            eos = getattr(self._tok, "sep_token_id", None)
        prefix = [int(bos)] if bos is not None else []
        suffix = [int(eos)] if eos is not None else []
        if prefix or suffix:
            return [prefix + w + suffix for w in windows]
        return windows

    def _encode_token_windows(self, window_id_lists: List[List[int]]) -> np.ndarray:
        torch = self._torch
        pad_id = getattr(self._tok, "pad_token_id", 0)
        if pad_id is None:
            pad_id = 0
        chunks_out: List[np.ndarray] = []
        for start in range(0, len(window_id_lists), self.batch_size):
            batch_ids = window_id_lists[start:start + self.batch_size]
            max_t = max(len(seq) for seq in batch_ids)
            input_ids = np.full((len(batch_ids), max_t), pad_id, dtype=np.int64)
            attn_mask = np.zeros((len(batch_ids), max_t), dtype=np.int64)
            for row_i, seq in enumerate(batch_ids):
                input_ids[row_i, :len(seq)] = seq
                attn_mask[row_i, :len(seq)] = 1
            enc = {
                "input_ids": torch.tensor(input_ids, dtype=torch.long, device=self._device),
                "attention_mask": torch.tensor(attn_mask, dtype=torch.long, device=self._device),
            }
            with torch.no_grad():
                out = self._model(**enc).last_hidden_state          # (B, T, H)
            mask = enc["attention_mask"].unsqueeze(-1).float()       # (B, T, 1)
            summed = (out * mask).sum(1)
            counts = mask.sum(1).clamp(min=1e-9)
            chunks_out.append((summed / counts).cpu().numpy())
        return np.vstack(chunks_out)

    def _encode_batch(self, texts: List[str]) -> np.ndarray:
        self._ensure_model()
        if self.chunk_stride is None:
            torch = self._torch
            enc = self._tok(texts, padding=True, truncation=True,
                            max_length=self.max_length, return_tensors="pt").to(self._device)
            with torch.no_grad():
                out = self._model(**enc).last_hidden_state          # (B, T, H)
            mask = enc["attention_mask"].unsqueeze(-1).float()       # (B, T, 1)
            summed = (out * mask).sum(1)
            counts = mask.sum(1).clamp(min=1e-9)
            mean = (summed / counts).cpu().numpy()
            return self._l2_rows(mean) if self.l2_normalize else mean

        all_windows: List[List[int]] = []
        doc_slices: List[tuple[int, int]] = []
        for text in texts:
            raw_ids = self._tok(text, add_special_tokens=False, truncation=False)["input_ids"]
            windows = self._split_token_windows(list(raw_ids))
            start = len(all_windows)
            all_windows.extend(windows)
            doc_slices.append((start, len(all_windows)))
        win_vecs = self._encode_token_windows(all_windows)
        if self.l2_normalize:
            win_vecs = self._l2_rows(win_vecs)
        pooled = np.vstack([win_vecs[s:e].mean(axis=0) for s, e in doc_slices])
        return self._l2_rows(pooled) if self.l2_normalize else pooled

    def fit(self, texts, reps, groups=None):
        return self

    def transform(self, texts, reps) -> csr_matrix:
        texts = list(texts)
        self._ensure_model()
        out: List[Optional[np.ndarray]] = [self._cached(t) for t in texts]
        todo = [i for i, v in enumerate(out) if v is None]
        for start in range(0, len(todo), self.batch_size):
            idx = todo[start:start + self.batch_size]
            vecs = self._validate_array(
                self._encode_batch([texts[i] for i in idx]), (len(idx), self._dimension)
            )
            for i, v in zip(idx, vecs):
                out[i] = v
                self._store(texts[i], v)
        arr = np.vstack(out).astype(np.float32) if out else np.zeros((0, self._dimension), np.float32)
        return csr_matrix(arr)

    def feature_names(self) -> List[str]:
        self._ensure_model()
        return [f"emb::{i}" for i in range(self._dimension)]
