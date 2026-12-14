"""Классификация сырого текста: проза, стих, смешанный или неопределимый.

Решающий список проверяет сырой текст с сохранёнными переносами строк и не
использует внешние модели или словари ударений. При преобладании коротких строк
без подтверждённой стиховой формы и без положительных признаков прозы (строчные
переносы или диалоговые реплики с тире) классификатор воздерживается
(``undetermined``, ``A4_unresolved_line_structure``), а не пропускает текст как
прозу.

Известные ограничения и классы ошибок:
  - текст с 1–2 непустыми строками (например, вывод ``stylo clean`` или
    однострочный файл) нельзя оценить: срабатывает ``A0_no_line_structure``;
  - стих, склеенный по строфам (3 и более длинных строк без разрывов стихов),
    и цитатная запись через « / » не распознаются как стих;
  - стихотворная драма с именами персонажей и строка длиннее 17 слогов могут
    разрывать серии коротких строк;
  - списки и перечни из коротких строк с повторяющимися окончаниями или
    концевыми точками способны имитировать рифму или изосиллабизм;
  - без ударений сигнатура формы описывает только прокси схемы рифмовки,
    слоговой профиль и графическую строфику (метр, стопность и чередование
    клаузул не определяются).
"""
from __future__ import annotations

import collections
import statistics
from dataclasses import dataclass
from typing import Literal, Sequence

from .errors import VerseContractError
from .layout import (
    CAPITAL_CONTINUATION_MIN,
    CAPITAL_CONTINUATION_MIN_PAIRS,
    CYRILLIC_MIN,
    DIALOGUE_DASH_SHARE_MIN,
    EVIDENCE_MIN_LINES,
    ISOSYLLABIC_IQR_MAX,
    ISOSYLLABIC_MEDIAN,
    MIN_WORDS,
    MIXED_SHARE_MIN,
    NO_LAYOUT_MAX_LINES,
    UNRESOLVED_SHORT_SHARE_MIN,
    VERSE_SHARE_MIN,
    LineRecord,
    SyllableProfile,
    line_records,
    run_line_step,
    short_line_runs,
    stanzas,
    strip_accent_marks,
    syllable_profile,
)
from .rhyme import RHYMED_SCHEMES, RhymeProfile, RhymeScheme, rhyme_profile

TextKind = Literal["prose", "verse", "mixed", "undetermined"]
SpanEvidence = Literal["rhyme", "isosyllabic", "rhyme+isosyllabic"]

_TRAILING_CLOSERS = "»\"”’)]'"
_LEADING_OPENERS = "«\"“„‘'([—–-… "
_DIALOGUE_DASHES = ("—", "–", "-")


@dataclass(frozen=True)
class VerseSpan:
    """Интервал строк сырого текста, распознанный как стихотворный."""

    first_line: int
    last_line: int
    n_lines: int
    n_words: int
    evidence: SpanEvidence
    scheme: RhymeScheme

    def to_dict(self) -> dict:
        return {
            "first_line": self.first_line,
            "last_line": self.last_line,
            "n_lines": self.n_lines,
            "n_words": self.n_words,
            "evidence": self.evidence,
            "scheme": self.scheme,
        }


@dataclass(frozen=True)
class FormSignature:
    """Сигнатура стихотворной формы без ударений (прокси рифмы, слоги, строфика)."""

    rhyme: RhymeProfile
    syllables: SyllableProfile
    stanza_size_mode: int | None
    mean_stanza_lines: float | None
    stress_source: Literal["none"] = "none"

    @property
    def label(self) -> str:
        return self.rhyme.scheme

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "stress_source": self.stress_source,
            "rhyme": self.rhyme.to_dict(),
            "syllables": self.syllables.to_dict(),
            "stanza_size_mode": self.stanza_size_mode,
            "mean_stanza_lines": (
                None
                if self.mean_stanza_lines is None
                else round(self.mean_stanza_lines, 4)
            ),
        }


@dataclass(frozen=True)
class TextScreen:
    """Результат проверки сырого текста на наличие стихотворной формы."""

    kind: TextKind
    reasons: tuple[str, ...]
    n_lines: int
    n_words: int
    verse_word_share: float | None
    spans: tuple[VerseSpan, ...]
    form: FormSignature | None

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "reasons": list(self.reasons),
            "n_lines": self.n_lines,
            "n_words": self.n_words,
            "verse_word_share": (
                None
                if self.verse_word_share is None
                else round(self.verse_word_share, 4)
            ),
            "spans": [span.to_dict() for span in self.spans],
            "form": None if self.form is None else self.form.to_dict(),
        }


def _open_line_end(text: str) -> bool:
    stripped = strip_accent_marks(text).rstrip(_TRAILING_CLOSERS).rstrip()
    if not stripped:
        return False
    last = stripped[-1]
    return last.isalpha() or last in (",", ";")


def _starts_uppercase(text: str) -> bool:
    stripped = text.lstrip(_LEADING_OPENERS)
    if not stripped:
        return False
    return stripped[0].isupper()


def _capital_continuation_stats(run: Sequence[LineRecord]) -> tuple[int, int]:
    """Считает пары строк серии с открытым концом и долю заглавных начал следующей."""
    step = run_line_step(run)
    open_pairs = 0
    upper_continuations = 0
    for prev, curr in zip(run, run[1:]):
        gap = curr.number - prev.number
        if not (0 < gap <= step):
            continue
        if not _open_line_end(prev.text):
            continue
        open_pairs += 1
        if _starts_uppercase(curr.text):
            upper_continuations += 1
    return upper_continuations, open_pairs


def _has_positive_prose_evidence(run: Sequence[LineRecord]) -> bool:
    """Проверяет положительный признак прозы в серии коротких строк: переносы или тире-диалог."""
    upper_cnt, open_cnt = _capital_continuation_stats(run)
    if open_cnt >= CAPITAL_CONTINUATION_MIN_PAIRS and (upper_cnt / open_cnt) < CAPITAL_CONTINUATION_MIN:
        return True
    dash_lines = sum(1 for rec in run if rec.text.lstrip().startswith(_DIALOGUE_DASHES))
    return (dash_lines / len(run)) >= DIALOGUE_DASH_SHARE_MIN


def _build_form_signature(runs: Sequence[tuple[LineRecord, ...]]) -> FormSignature:
    all_lines: list[LineRecord] = []
    all_stanzas: list[tuple[LineRecord, ...]] = []
    for run in runs:
        all_lines.extend(run)
        all_stanzas.extend(stanzas(run))
    rhyme = rhyme_profile([[rec.text for rec in st] for st in all_stanzas])
    syl = syllable_profile(all_lines)
    if syl is None:
        raise VerseContractError(
            f"cannot build FormSignature from fewer than 8 lines (got {len(all_lines)})"
        )
    stanza_lengths = [len(st) for st in all_stanzas]
    if stanza_lengths:
        counts = collections.Counter(stanza_lengths)
        stanza_mode = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        mean_stanza = statistics.fmean(stanza_lengths)
    else:
        stanza_mode = None
        mean_stanza = None
    return FormSignature(
        rhyme=rhyme,
        syllables=syl,
        stanza_size_mode=stanza_mode,
        mean_stanza_lines=mean_stanza,
        stress_source="none",
    )


def screen_text(text: str) -> TextScreen:
    """Классифицирует сырой текст на ``prose``, ``verse``, ``mixed`` или ``undetermined``."""
    records = line_records(text)
    nonblank = [rec for rec in records if not rec.blank]
    n_lines = len(nonblank)
    n_words = sum(rec.words for rec in nonblank)
    total_letters = sum(rec.letters for rec in nonblank)
    cyr_letters = sum(rec.cyrillic_letters for rec in nonblank)

    if n_words < MIN_WORDS:
        return TextScreen(
            kind="undetermined",
            reasons=("A1_too_short",),
            n_lines=n_lines,
            n_words=n_words,
            verse_word_share=None,
            spans=(),
            form=None,
        )

    if total_letters == 0 or (cyr_letters / total_letters) < CYRILLIC_MIN:
        return TextScreen(
            kind="undetermined",
            reasons=("A2_non_cyrillic",),
            n_lines=n_lines,
            n_words=n_words,
            verse_word_share=None,
            spans=(),
            form=None,
        )

    if n_lines <= NO_LAYOUT_MAX_LINES:
        return TextScreen(
            kind="undetermined",
            reasons=("A0_no_line_structure",),
            n_lines=n_lines,
            n_words=n_words,
            verse_word_share=None,
            spans=(),
            form=None,
        )

    runs = short_line_runs(records)
    eligible_runs = [run for run in runs if len(run) >= EVIDENCE_MIN_LINES]
    run_words_total = sum(sum(rec.words for rec in run) for run in runs)

    verse_spans: list[VerseSpan] = []
    verse_runs: list[tuple[LineRecord, ...]] = []
    unclassified_runs = 0
    unresolved_run_words = 0
    seen_evidence: set[str] = set()

    for run in runs:
        run_words = sum(rec.words for rec in run)
        if len(run) < EVIDENCE_MIN_LINES:
            unclassified_runs += 1
            unresolved_run_words += run_words
            continue
        run_stanzas = stanzas(run)
        rp = rhyme_profile([[rec.text for rec in st] for st in run_stanzas])
        e1_rhyme = rp.scheme in RHYMED_SCHEMES

        sp = syllable_profile(run)
        e2_iso = False
        if sp is not None:
            med_min, med_max = ISOSYLLABIC_MEDIAN
            if sp.iqr <= ISOSYLLABIC_IQR_MAX and med_min <= sp.median <= med_max:
                upper_cnt, open_cnt = _capital_continuation_stats(run)
                if (
                    open_cnt < CAPITAL_CONTINUATION_MIN_PAIRS
                    or (upper_cnt / open_cnt) >= CAPITAL_CONTINUATION_MIN
                ):
                    e2_iso = True

        if e1_rhyme or e2_iso:
            if e1_rhyme and e2_iso:
                evidence: SpanEvidence = "rhyme+isosyllabic"
                seen_evidence.add("E1_rhyme")
                seen_evidence.add("E2_isosyllabic")
            elif e1_rhyme:
                evidence = "rhyme"
                seen_evidence.add("E1_rhyme")
            else:
                evidence = "isosyllabic"
                seen_evidence.add("E2_isosyllabic")
            verse_spans.append(
                VerseSpan(
                    first_line=run[0].number,
                    last_line=run[-1].number,
                    n_lines=len(run),
                    n_words=run_words,
                    evidence=evidence,
                    scheme=rp.scheme,
                )
            )
            verse_runs.append(run)
        else:
            unclassified_runs += 1
            if not _has_positive_prose_evidence(run):
                unresolved_run_words += run_words

    if not eligible_runs and (run_words_total / n_words) >= VERSE_SHARE_MIN:
        return TextScreen(
            kind="undetermined",
            reasons=("A3_too_few_lines_for_form",),
            n_lines=n_lines,
            n_words=n_words,
            verse_word_share=None,
            spans=(),
            form=None,
        )

    verse_words = sum(span.n_words for span in verse_spans)
    verse_share = verse_words / n_words

    if verse_share >= VERSE_SHARE_MIN:
        return TextScreen(
            kind="verse",
            reasons=tuple(sorted(seen_evidence)),
            n_lines=n_lines,
            n_words=n_words,
            verse_word_share=verse_share,
            spans=tuple(verse_spans),
            form=_build_form_signature(verse_runs),
        )

    if verse_share >= MIXED_SHARE_MIN:
        return TextScreen(
            kind="mixed",
            reasons=tuple(sorted(seen_evidence)),
            n_lines=n_lines,
            n_words=n_words,
            verse_word_share=verse_share,
            spans=tuple(verse_spans),
            form=_build_form_signature(verse_runs),
        )

    if (unresolved_run_words / n_words) >= UNRESOLVED_SHORT_SHARE_MIN:
        return TextScreen(
            kind="undetermined",
            reasons=("A4_unresolved_line_structure",),
            n_lines=n_lines,
            n_words=n_words,
            verse_word_share=None,
            spans=tuple(verse_spans),
            form=None,
        )

    warnings: list[str] = []
    if unclassified_runs > 0:
        warnings.append("W1_unclassified_short_runs")
    if verse_spans:
        warnings.append("W2_minor_verse_spans")
    return TextScreen(
        kind="prose",
        reasons=tuple(warnings),
        n_lines=n_lines,
        n_words=n_words,
        verse_word_share=verse_share,
        spans=tuple(verse_spans),
        form=None,
    )
