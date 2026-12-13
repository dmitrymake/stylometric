"""Experimental open-set scoring (S-norm), split-conformal abstention, and length-regime guardrails.

This module is strictly experimental and opt-in; it does not alter Stylo's default
classical pipeline or claim calibrated probabilities of historical authorship.

Empirical grounding (local Phase 2 research):
- Symmetric cohort S-normalization + top-1/margin scoring applies uniformly to both
  classical and neural/hybrid similarity matrices so open-set comparisons stay symmetric.
- Split-conformal abstention requires an independent unknown-author calibration sample
  (one unknown target per calibration group when groups share candidate references).
- Two-regime length guardrail: on long texts (>= 1,000 words) and classic Russian prose,
  classical models (char-SVM / CLR / stylo) outperform neural hybrids and avoid
  pretraining-contamination risks; short-text neural hybrids (< 500 words) remain
  opt-in research-only and do not separate topic/genre from authorial style.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Literal

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import betabinom

RegimeName = Literal[
    "classical_pipeline",
    "transition_classical_default",
    "experimental_short_text_hybrid",
]
DomainName = Literal["unknown", "classic_literature", "modern_prose"]


def _as_finite_2d(values, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D numeric array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numeric values")
    return arr


def _cohort_stats(sim_to_cohort: np.ndarray, *, top_k: int | None, eps: float) -> tuple[np.ndarray, np.ndarray]:
    n_cohort = sim_to_cohort.shape[1]
    if n_cohort < 2:
        raise ValueError("cohort matrix must have at least 2 cohort columns")
    if top_k is not None:
        if type(top_k) is not int or top_k < 2 or top_k > n_cohort:
            raise ValueError(f"top_k must be an int in [2, {n_cohort}], got {top_k!r}")
        part = np.partition(sim_to_cohort, n_cohort - top_k, axis=1)[:, n_cohort - top_k:]
    else:
        part = sim_to_cohort
    mu = part.mean(axis=1, keepdims=True)
    sd = np.maximum(part.std(axis=1, ddof=0, keepdims=True), eps)
    return mu, sd


def symmetric_snorm(
    sim_query_to_cand,
    sim_query_to_cohort,
    sim_cand_to_cohort,
    *,
    top_k: int | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Symmetric cohort Z-normalization (S-norm / AS-norm when ``top_k`` is set).

    Parameters
    ----------
    sim_query_to_cand:
        Similarity matrix of shape ``(n_queries, n_candidates)``.
    sim_query_to_cohort:
        Similarity matrix of shape ``(n_queries, n_cohort)``.
    sim_cand_to_cohort:
        Similarity matrix of shape ``(n_candidates, n_cohort)``.
    top_k:
        Optional adaptive cohort size (top-k closest cohort entries per row).
    eps:
        Minimum cohort standard deviation floor.
    """
    if not isinstance(eps, (int, float)) or isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be a positive finite float")
    q_c = _as_finite_2d(sim_query_to_cand, name="sim_query_to_cand")
    q_m = _as_finite_2d(sim_query_to_cohort, name="sim_query_to_cohort")
    c_m = _as_finite_2d(sim_cand_to_cohort, name="sim_cand_to_cohort")
    if q_m.shape[0] != q_c.shape[0]:
        raise ValueError("sim_query_to_cohort row count must match sim_query_to_cand")
    if c_m.shape[0] != q_c.shape[1]:
        raise ValueError("sim_cand_to_cohort row count must match candidate count")
    if q_m.shape[1] != c_m.shape[1]:
        raise ValueError("query and candidate cohort matrices must share cohort size")

    mu_q, sd_q = _cohort_stats(q_m, top_k=top_k, eps=float(eps))
    mu_c, sd_c = _cohort_stats(c_m, top_k=top_k, eps=float(eps))
    z_q = (q_c - mu_q) / sd_q
    z_c = (q_c - mu_c.T) / sd_c.T
    return 0.5 * (z_q + z_c)


def top1_margin_score(scores, *, margin_weight: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-1 candidate index and combined ``top1 + w * (top1 - top2)`` open-set score."""
    if (
        not isinstance(margin_weight, (int, float))
        or isinstance(margin_weight, bool)
        or not math.isfinite(margin_weight)
        or margin_weight < 0.0
    ):
        raise ValueError("margin_weight must be a non-negative finite float")
    mat = _as_finite_2d(scores, name="scores")
    if mat.shape[1] < 2:
        raise ValueError("scores must contain at least 2 candidates to compute a margin")
    pred_idx = np.argmax(mat, axis=1)
    top2 = np.partition(mat, mat.shape[1] - 2, axis=1)[:, -2:]
    s_top1 = np.maximum(top2[:, 0], top2[:, 1])
    s_top2 = np.minimum(top2[:, 0], top2[:, 1])
    open_score = s_top1 + float(margin_weight) * (s_top1 - s_top2)
    return pred_idx, open_score


def clopper_pearson_upper(k: int, n: int, *, alpha: float = 0.05) -> float:
    """Exact one-sided upper ``(1 - alpha)`` Clopper-Pearson confidence bound for ``k / n``."""
    if type(k) is not int or type(n) is not int or n <= 0 or k < 0 or k > n:
        raise ValueError("k and n must be integers with 0 <= k <= n and n > 0")
    if not isinstance(alpha, float) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be a float in (0, 1)")
    if k == n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def beta_binomial_upper_quantile(
    n_cal: int,
    r_cal: int,
    m_test: int,
    *,
    level: float = 0.95,
) -> int:
    """Exact predictive upper quantile of accepted unknowns on ``m_test`` exchangeable trials.

    Under exchangeability of ``n_cal`` calibration unknowns and ``m_test`` test unknowns,
    the count of test unknowns exceeding the ``r_cal``-th order statistic follows
    ``BetaBinomial(m_test, a = n_cal + 1 - r_cal, b = r_cal)``.
    """
    if type(n_cal) is not int or type(r_cal) is not int or type(m_test) is not int:
        raise ValueError("n_cal, r_cal, and m_test must be integers")
    if n_cal < 1 or m_test < 1 or not (1 <= r_cal <= n_cal + 1):
        raise ValueError("invalid conformal rank or sample size")
    if not isinstance(level, float) or not (0.0 < level < 1.0):
        raise ValueError("level must be a float in (0, 1)")
    if r_cal == n_cal + 1:
        return 0
    a = n_cal + 1 - r_cal
    b = r_cal
    return int(betabinom.ppf(level, m_test, a, b))


@dataclasses.dataclass(frozen=True)
class ConformalAbstentionGate:
    """Finite-sample split-conformal abstention gate using strict acceptance ``score > tau``."""

    alpha: float
    n_cal: int
    rank: int
    threshold: float

    @classmethod
    def fit(cls, unknown_scores, *, alpha: float = 0.05) -> "ConformalAbstentionGate":
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha must be a float in (0, 1)")
        arr = np.asarray(unknown_scores, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] < 1:
            raise ValueError("unknown_scores must be a non-empty 1-D numeric array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("unknown_scores must contain only finite values")
        n = int(arr.shape[0])
        rank = int(math.ceil((n + 1) * (1.0 - float(alpha))))
        if rank > n:
            # Fail closed when n is too small to support target alpha.
            return cls(alpha=float(alpha), n_cal=n, rank=n + 1, threshold=float("inf"))
        ordered = np.sort(arr)
        return cls(
            alpha=float(alpha),
            n_cal=n,
            rank=rank,
            threshold=float(ordered[rank - 1]),
        )

    def accept_mask(self, scores) -> np.ndarray:
        """Return boolean mask of accepted items under strict inequality ``score > threshold``."""
        arr = np.asarray(scores, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("scores must contain only finite values")
        return arr > self.threshold

    def predictive_false_accept_upper(self, m_test: int, *, level: float = 0.95) -> int:
        return beta_binomial_upper_quantile(self.n_cal, self.rank, m_test, level=level)


@dataclasses.dataclass(frozen=True)
class RegimeAdvisory:
    """Explicit applicability advisory for length and domain routing."""

    recommended_engine: RegimeName
    experimental: bool
    word_count: int
    domain: DomainName
    reasons: tuple[str, ...]
    caveats: tuple[str, ...]


def assess_length_regime(
    word_count: int,
    *,
    domain: DomainName = "unknown",
    experimental_short_text_hybrid: bool = False,
) -> RegimeAdvisory:
    """Select the empirically justified engine regime and surface domain guardrails."""
    if type(word_count) is not int or word_count < 0:
        raise ValueError("word_count must be a non-negative integer")
    if domain not in ("unknown", "classic_literature", "modern_prose"):
        raise ValueError(f"unsupported domain: {domain!r}")
    if type(experimental_short_text_hybrid) is not bool:
        raise ValueError("experimental_short_text_hybrid must be a bool")

    if domain == "classic_literature":
        return RegimeAdvisory(
            recommended_engine="classical_pipeline",
            experimental=False,
            word_count=word_count,
            domain=domain,
            reasons=(
                "Classic Russian literature exhibits pretraining-contamination risk for neural encoders "
                "and reverses in favor of classical char-SVM / CLR / Delta pipelines on long texts (>= 1000 words).",
            ),
            caveats=(
                "Neural superiority on classic literature is not established; use classical pipeline "
                "with edition-invariance controls (e.g. PairedEditionResidualizer).",
            ),
        )

    if word_count >= 1000:
        return RegimeAdvisory(
            recommended_engine="classical_pipeline",
            experimental=False,
            word_count=word_count,
            domain=domain,
            reasons=(
                "Long texts (>= 1000 words) favor classical lexical/character-n-gram models without "
                "transformer context truncation.",
            ),
            caveats=(
                "Verify source/edition neutrality and topic/genre controls before interpreting rankings.",
            ),
        )

    if word_count < 500:
        if experimental_short_text_hybrid and domain == "modern_prose":
            return RegimeAdvisory(
                recommended_engine="experimental_short_text_hybrid",
                experimental=True,
                word_count=word_count,
                domain=domain,
                reasons=(
                    "Opt-in short-text modern prose regime (< 500 words): contrastive neural hybrid "
                    "with S-norm + conformal abstention is available for research evaluation.",
                ),
                caveats=(
                    "Domain-bounded to short modern prose; entity masking removes named entities "
                    "but does not separate topic, plot, or genre from authorial style.",
                    "Open-set FPR guarantees require independent unknown-author calibration.",
                ),
            )
        return RegimeAdvisory(
            recommended_engine="classical_pipeline",
            experimental=False,
            word_count=word_count,
            domain=domain,
            reasons=(
                "Short text (< 500 words) defaults to the classical pipeline unless "
                "experimental_short_text_hybrid=True is explicitly enabled for modern_prose.",
            ),
            caveats=(
                "Classical attribution accuracy degrades on short passages (< 500 words); "
                "treat results as diagnostic and consider open-set abstention.",
            ),
        )

    return RegimeAdvisory(
        recommended_engine="transition_classical_default",
        experimental=False,
        word_count=word_count,
        domain=domain,
        reasons=(
            "Intermediate length (500-999 words) defaults to the classical pipeline.",
        ),
        caveats=(
            "Neural hybrid transfer in the 500-999 word band is exploratory.",
        ),
    )


__all__ = [
    "ConformalAbstentionGate",
    "DomainName",
    "RegimeAdvisory",
    "RegimeName",
    "assess_length_regime",
    "beta_binomial_upper_quantile",
    "clopper_pearson_upper",
    "symmetric_snorm",
    "top1_margin_score",
]
