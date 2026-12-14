"""Проверка покрытия стихотворной формы цели в панели кандидатов.

Охранник формы реализует только детерминированные правила отказа по покрытию
формы (``R0u``, ``R0``, ``R1u``, ``R2``, ``R1``, ``R1b``).

Область применимости:
  Метка формы — прокси схемы рифмовки по буквенному совпадению клаузульных
  слов без ударений (``kind:rhyme_scheme_proxy``). Она не определяет метр,
  стопность, тип и чередование клаузул и систему стихосложения. Исход
  ``compatible`` означает лишь то, что проверенные правила покрытия не
  сработали, и не является подтверждением авторства, отсутствия жанровых
  конфаундов или стиховедческой эквивалентности формы.
"""
from __future__ import annotations

import collections
import unicodedata
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

from .errors import VerseContractError
from .rhyme import RHYMED_SCHEMES
from .screen import TextScreen

_FORM_KINDS = frozenset({"verse", "mixed"})

GUARD_FORM_SCOPE = (
    "Метка формы — прокси схемы рифмовки по буквенному совпадению клаузульных слов "
    "без ударений (kind:rhyme_scheme_proxy). Она не определяет метр, стопность, тип и "
    "чередование клаузул и систему стихосложения. Исход compatible означает только то, "
    "что проверенные правила покрытия не сработали, и не подтверждает авторство."
)


def form_label(screen: TextScreen) -> str:
    """Возвращает каноническую метку формы (прокси схемы рифмовки) для текста."""
    if not isinstance(screen, TextScreen):
        raise VerseContractError("screen must be a TextScreen instance")
    if screen.kind == "prose":
        return "prose"
    if screen.kind == "undetermined":
        return "undetermined"
    scheme = screen.form.label if screen.form is not None else "UNDETERMINED"
    return f"{screen.kind}:{scheme}"


def _rhyme_class(screen: TextScreen) -> str | None:
    if screen.kind not in _FORM_KINDS or screen.form is None:
        return None
    scheme = screen.form.rhyme.scheme
    if scheme == "UNRHYMED":
        return "UNRHYMED"
    if scheme in RHYMED_SCHEMES:
        return "RHYMED"
    return None


@dataclass(frozen=True)
class GuardRule:
    """Одно сработавшее правило отказа охранника формы."""

    code: str
    detail: str

    def to_dict(self) -> dict:
        return {"code": self.code, "detail": self.detail}


@dataclass(frozen=True)
class FormGuardReport:
    """Итог проверки покрытия формы цели в панели кандидатов."""

    decision: Literal["compatible", "abstain"]
    rules: tuple[GuardRule, ...]
    target_label: str
    panel_labels: Mapping[str, Mapping[str, int]]
    hypothesis: tuple[str, ...]
    min_candidates: int

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "rules": [rule.to_dict() for rule in self.rules],
            "target_label": self.target_label,
            "label_definition": "kind:rhyme_scheme_proxy",
            "form_scope": GUARD_FORM_SCOPE,
            "panel_labels": {
                author: dict(sorted(counts.items()))
                for author, counts in sorted(self.panel_labels.items())
            },
            "hypothesis": list(self.hypothesis),
            "min_candidates": self.min_candidates,
        }


def _validate_author_key(author: object) -> str:
    if not isinstance(author, str) or not author.strip() or author != author.strip():
        raise VerseContractError(
            f"author key must be a non-empty trimmed string: {author!r}"
        )
    return unicodedata.normalize("NFC", author)


def assess_form_coverage(
    target: TextScreen,
    panel: Mapping[str, Sequence[TextScreen]],
    *,
    hypothesis: Sequence[str] = (),
    min_candidates: int = 2,
) -> FormGuardReport:
    """Проверяет, покрывает ли панель кандидатов форму целевого текста.

    Проверяются все применимые правила; срабатывание хотя бы одного переводит
    решение в ``abstain``. Произведения панели с видом ``undetermined`` форму
    не покрывают.
    """
    if not isinstance(target, TextScreen):
        raise VerseContractError("target must be a TextScreen instance")
    if isinstance(min_candidates, bool) or not isinstance(min_candidates, int) or min_candidates < 1:
        raise VerseContractError(
            f"min_candidates must be an integer >= 1, got {min_candidates!r}"
        )
    if not isinstance(panel, Mapping) or len(panel) == 0:
        raise VerseContractError("panel must be a non-empty mapping of author -> screens")

    normalized_panel: dict[str, tuple[TextScreen, ...]] = {}
    panel_label_counts: dict[str, dict[str, int]] = {}
    for raw_author, raw_screens in panel.items():
        author = _validate_author_key(raw_author)
        if author in normalized_panel:
            raise VerseContractError(
                f"duplicate author key after NFC normalization: {author!r}"
            )
        if isinstance(raw_screens, (str, bytes)):
            raise VerseContractError(f"panel entry for {author!r} must be a sequence of TextScreen")
        try:
            screens = tuple(raw_screens)
        except TypeError as exc:
            raise VerseContractError(
                f"panel entry for {author!r} must be an iterable of TextScreen"
            ) from exc
        if not screens:
            raise VerseContractError(f"panel author {author!r} has no works")
        for item in screens:
            if not isinstance(item, TextScreen):
                raise VerseContractError(
                    f"panel author {author!r} contains non-TextScreen entry: {type(item).__name__}"
                )
        normalized_panel[author] = screens
        counts = collections.Counter(form_label(item) for item in screens)
        panel_label_counts[author] = dict(sorted(counts.items()))

    if isinstance(hypothesis, (str, bytes)):
        raise VerseContractError("hypothesis must be a sequence of author keys, not a string")
    try:
        hyp_items = tuple(hypothesis)
    except TypeError as exc:
        raise VerseContractError("hypothesis must be an iterable of author keys") from exc

    hyp_list: list[str] = []
    seen_hyp: set[str] = set()
    for raw_hyp in hyp_items:
        hyp = _validate_author_key(raw_hyp)
        if hyp not in normalized_panel:
            raise VerseContractError(f"hypothesis author {hyp!r} is absent from panel")
        if hyp not in seen_hyp:
            hyp_list.append(hyp)
            seen_hyp.add(hyp)
    hyp_tuple = tuple(hyp_list)

    target_lbl = form_label(target)
    rules: list[GuardRule] = []
    authors_sorted = sorted(normalized_panel)

    if target.kind == "undetermined":
        rules.append(
            GuardRule(
                code="R0u_target_kind_undetermined",
                detail=(
                    f"Target kind is undetermined (reasons={list(target.reasons)}); "
                    "cannot verify panel form coverage"
                ),
            )
        )
        return FormGuardReport(
            decision="abstain",
            rules=tuple(rules),
            target_label=target_lbl,
            panel_labels=panel_label_counts,
            hypothesis=hyp_tuple,
            min_candidates=min_candidates,
        )

    kind_authors = [
        author
        for author in authors_sorted
        if any(item.kind == target.kind for item in normalized_panel[author])
    ]
    if len(kind_authors) < min_candidates:
        rules.append(
            GuardRule(
                code="R0_kind_not_covered",
                detail=(
                    f"Target kind {target.kind!r} present in {len(kind_authors)} "
                    f"candidate(s) (< {min_candidates}): {kind_authors}"
                ),
            )
        )

    if target.kind in _FORM_KINDS:
        target_scheme = target.form.label if target.form is not None else "UNDETERMINED"
        if target_scheme == "UNDETERMINED":
            rules.append(
                GuardRule(
                    code="R1u_target_form_undetermined",
                    detail=(
                        f"Target kind {target.kind!r} has UNDETERMINED rhyme scheme; "
                        "cannot match panel forms"
                    ),
                )
            )
        else:
            target_rc = _rhyme_class(target)
            rc_authors = [
                author
                for author in authors_sorted
                if any(
                    item.kind in _FORM_KINDS and _rhyme_class(item) == target_rc
                    for item in normalized_panel[author]
                )
            ]
            if len(rc_authors) < min_candidates:
                rules.append(
                    GuardRule(
                        code="R2_rhymed_unrhymed_mismatch",
                        detail=(
                            f"Target rhyme status {target_rc!r} ({target_lbl}) matched by "
                            f"{len(rc_authors)} candidate(s) (< {min_candidates}): {rc_authors}"
                        ),
                    )
                )

            label_authors = [
                author
                for author in authors_sorted
                if panel_label_counts[author].get(target_lbl, 0) > 0
            ]
            if len(label_authors) < min_candidates:
                rules.append(
                    GuardRule(
                        code="R1_form_coupled_to_single_candidate",
                        detail=(
                            f"Target form {target_lbl!r} present in {len(label_authors)} "
                            f"candidate(s) (< {min_candidates}): {label_authors}"
                        ),
                    )
                )

    if hyp_tuple and not target_lbl.endswith(":UNDETERMINED"):
        missing_hyp = [
            author
            for author in hyp_tuple
            if panel_label_counts[author].get(target_lbl, 0) == 0
        ]
        if missing_hyp:
            matched_lbl = [
                author
                for author in authors_sorted
                if panel_label_counts[author].get(target_lbl, 0) > 0
            ]
            rules.append(
                GuardRule(
                    code="R1b_hypothesis_candidate_missing_target_form",
                    detail=(
                        f"Hypothesis candidate(s) {missing_hyp} lack target form "
                        f"{target_lbl!r}; matched={matched_lbl}"
                    ),
                )
            )

    decision: Literal["compatible", "abstain"] = "abstain" if rules else "compatible"
    return FormGuardReport(
        decision=decision,
        rules=tuple(rules),
        target_label=target_lbl,
        panel_labels=panel_label_counts,
        hypothesis=hyp_tuple,
        min_candidates=min_candidates,
    )
