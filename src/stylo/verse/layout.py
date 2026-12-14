"""Разбор строчной разметки, слоговой длины и строфики сырых русских текстов.

Модуль работает только со стандартной библиотекой и предназначен для сырых
текстов с сохранёнными переносами строк. Дореформенные буквы приводятся к
современным (ѣ→е, і/ї/ѵ→и, ѳ→ф, конечный ъ/Ъ удаляется); дореформенные
окончания -аго/-ыя не нормализуются.
"""
from __future__ import annotations

import collections
import re
import statistics
import unicodedata
from dataclasses import dataclass
from types import MappingProxyType
from typing import Sequence

from .errors import VerseContractError

VERSE_CONTRACT = "stylo.verse/v1"
SCREEN_SCHEMA = "stylo.verse.screen-report.v1"
GUARD_SCHEMA = "stylo.verse.guard-report.v1"

SHORT_LINE_SYLLABLES = (3, 17)
RUN_MIN_LINES = 4
EVIDENCE_MIN_LINES = 24
ISOSYLLABIC_IQR_MAX = 2
ISOSYLLABIC_MEDIAN = (5, 17)
CAPITAL_CONTINUATION_MIN = 0.5
CAPITAL_CONTINUATION_MIN_PAIRS = 8
MIN_WORDS = 40
NO_LAYOUT_MAX_LINES = 2
CYRILLIC_MIN = 0.6
VERSE_SHARE_MIN = 0.85
MIXED_SHARE_MIN = 0.05
UNRESOLVED_SHORT_SHARE_MIN = 0.5
DIALOGUE_DASH_SHARE_MIN = 0.5

_FORMAT_CHARS_RE = re.compile(
    r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]"
)
_ACCENT_MARKS_RE = re.compile(r"[\u0300\u0301]")
_UNICODE_SPACE_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
_INLINE_WS_RE = re.compile(r"[ \t]+")
_NEWLINE_RE = re.compile(r"\r\n|\r|\u0085|\u2028|\u2029|\f|\v")

_PREREFORM_TABLE = str.maketrans({
    "ѣ": "е",
    "Ѣ": "Е",
    "і": "и",
    "І": "И",
    "ї": "и",
    "Ї": "И",
    "ѳ": "ф",
    "Ѳ": "Ф",
    "ѵ": "и",
    "Ѵ": "И",
})
_FINAL_HARD_RE = re.compile(r"[ъЪ](?![а-яёА-ЯЁ])")

_VOWELS = frozenset("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
_CYR_LETTER_RE = re.compile(r"[а-яёА-ЯЁ]")
_WORD_RE = re.compile(r"[а-яёА-ЯЁa-zA-Z]+(?:-[а-яёА-ЯЁa-zA-Z]+)*")
_ROMAN_DIVIDER_RE = re.compile(
    r"^[\s\-—–*·•()\[\]]*[IVXLCDMivxlcdmІіХх]+[\s\-—–*·•()\[\].]*$"
)

LAYOUT_THRESHOLDS = MappingProxyType({
    "short_line_syllables": SHORT_LINE_SYLLABLES,
    "run_min_lines": RUN_MIN_LINES,
    "evidence_min_lines": EVIDENCE_MIN_LINES,
    "isosyllabic_iqr_max": ISOSYLLABIC_IQR_MAX,
    "isosyllabic_median": ISOSYLLABIC_MEDIAN,
    "capital_continuation_min": CAPITAL_CONTINUATION_MIN,
    "capital_continuation_min_pairs": CAPITAL_CONTINUATION_MIN_PAIRS,
    "min_words": MIN_WORDS,
    "no_layout_max_lines": NO_LAYOUT_MAX_LINES,
    "cyrillic_min": CYRILLIC_MIN,
    "verse_share_min": VERSE_SHARE_MIN,
    "mixed_share_min": MIXED_SHARE_MIN,
    "unresolved_short_share_min": UNRESOLVED_SHORT_SHARE_MIN,
    "dialogue_dash_share_min": DIALOGUE_DASH_SHARE_MIN,
})


def normalize_newlines(text: str) -> str:
    """Приводит переводы строк (CRLF, CR, NEL, FF, VT, U+2028, U+2029) к LF."""
    if not isinstance(text, str):
        raise VerseContractError(f"text must be str, got {type(text).__name__}")
    return _NEWLINE_RE.sub("\n", text)


def strip_accent_marks(text: str) -> str:
    """Снимает знаки ударения U+0300 и U+0301 (включая составные ѐ/ѝ), сохраняя ё и й."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = _ACCENT_MARKS_RE.sub("", decomposed)
    return unicodedata.normalize("NFC", stripped)


def normalize_prereform(text: str) -> str:
    """Заменяет дореформенные буквы и удаляет конечный твёрдый знак."""
    return _FINAL_HARD_RE.sub("", text.translate(_PREREFORM_TABLE))


def count_syllables(text: str) -> int:
    """Считает число слогов по русским гласным буквам (с учётом дореформенных)."""
    if not isinstance(text, str):
        raise VerseContractError(f"text must be str, got {type(text).__name__}")
    normalized = normalize_prereform(strip_accent_marks(text))
    return sum(1 for ch in normalized if ch in _VOWELS)


@dataclass(frozen=True)
class LineRecord:
    """Нормализованная запись одной исходной строки текста (нумерация с 1)."""

    number: int
    text: str
    syllables: int
    words: int
    letters: int
    cyrillic_letters: int
    blank: bool


@dataclass(frozen=True)
class SyllableProfile:
    """Квартильное распределение слоговой длины строк."""

    n_lines: int
    mean: float
    q1: float
    median: float
    q3: float

    @property
    def iqr(self) -> float:
        return self.q3 - self.q1

    def to_dict(self) -> dict:
        return {
            "n_lines": self.n_lines,
            "mean": round(self.mean, 4),
            "q1": round(self.q1, 4),
            "median": round(self.median, 4),
            "q3": round(self.q3, 4),
            "iqr": round(self.iqr, 4),
        }


def line_records(text: str) -> tuple[LineRecord, ...]:
    """Строит последовательность записей строк для сырого текста.

    Пустые строки, разделители без букв («* * *») и строки-разделители с
    римскими цифрами (включая «— I —», кириллические «І/ІІ/ІІІ» и «Х/ХІ/ХІІ»)
    помечаются флагом ``blank=True``.
    """
    normalized = normalize_newlines(text)
    if not normalized:
        return ()
    records: list[LineRecord] = []
    for idx, raw_line in enumerate(normalized.split("\n"), start=1):
        pre_clean = _INLINE_WS_RE.sub(
            " ",
            _UNICODE_SPACE_RE.sub(" ", _FORMAT_CHARS_RE.sub("", strip_accent_marks(raw_line))),
        ).strip()
        is_roman_divider = bool(_ROMAN_DIVIDER_RE.match(pre_clean))
        line_text = _INLINE_WS_RE.sub(" ", normalize_prereform(pre_clean)).strip()
        cyr = len(_CYR_LETTER_RE.findall(line_text))
        letters = sum(1 for ch in line_text if ch.isalpha())
        if letters == 0 or is_roman_divider:
            records.append(
                LineRecord(
                    number=idx,
                    text=line_text,
                    syllables=0,
                    words=0,
                    letters=0,
                    cyrillic_letters=0,
                    blank=True,
                )
            )
            continue
        words = len(_WORD_RE.findall(line_text))
        syllables = count_syllables(line_text)
        records.append(
            LineRecord(
                number=idx,
                text=line_text,
                syllables=syllables,
                words=words,
                letters=letters,
                cyrillic_letters=cyr,
                blank=False,
            )
        )
    return tuple(records)


def syllable_profile(
    lines: Sequence[LineRecord | int],
) -> SyllableProfile | None:
    """Возвращает квартильный профиль слогов или ``None``, если строк меньше 8."""
    counts = [
        item.syllables if isinstance(item, LineRecord) else int(item)
        for item in lines
    ]
    if len(counts) < 8:
        return None
    q1, med, q3 = statistics.quantiles(counts, n=4, method="exclusive")
    return SyllableProfile(
        n_lines=len(counts),
        mean=statistics.fmean(counts),
        q1=float(q1),
        median=float(med),
        q3=float(q3),
    )


def short_line_runs(
    records: Sequence[LineRecord],
) -> tuple[tuple[LineRecord, ...], ...]:
    """Выделяет максимальные серии коротких строк длиной 3–17 слогов.

    Пустые строки и разделители не обрывают серию; любая непустая строка вне
    диапазона 3–17 слогов завершает текущую серию. Серии короче 4 непустых
    строк отбрасываются.
    """
    min_syl, max_syl = SHORT_LINE_SYLLABLES
    runs: list[tuple[LineRecord, ...]] = []
    current: list[LineRecord] = []
    for rec in records:
        if rec.blank:
            continue
        if min_syl <= rec.syllables <= max_syl:
            current.append(rec)
        else:
            if len(current) >= RUN_MIN_LINES:
                runs.append(tuple(current))
            current = []
    if len(current) >= RUN_MIN_LINES:
        runs.append(tuple(current))
    return tuple(runs)


def run_line_step(run: Sequence[LineRecord]) -> int:
    """Возвращает модальный шаг нумерации между соседними непустыми строками серии.

    При равенстве частот выбирается меньший шаг. Для обычной записи шаг равен 1;
    для стиха, набранного через пустую строку (даже при наличии единичных
    смежных строк вроде заголовка, эпиграфа или пропущенной пустой строки),
    модальный шаг равен 2.
    """
    nonblank = [rec for rec in run if not rec.blank]
    if len(nonblank) < 2:
        return 1
    gaps = [
        curr.number - prev.number
        for prev, curr in zip(nonblank, nonblank[1:])
        if curr.number > prev.number
    ]
    if not gaps:
        return 1
    counts = collections.Counter(gaps)
    return min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]


def stanzas(
    run: Sequence[LineRecord],
) -> tuple[tuple[LineRecord, ...], ...]:
    """Разбивает серию строк на графические строфы с учётом модального шага серии."""
    step = run_line_step(run)
    groups: list[tuple[LineRecord, ...]] = []
    current: list[LineRecord] = []
    prev_number: int | None = None
    for rec in run:
        if rec.blank:
            if step == 1:
                if current:
                    groups.append(tuple(current))
                    current = []
                prev_number = None
            continue
        if prev_number is not None and (rec.number - prev_number) > step:
            if current:
                groups.append(tuple(current))
                current = []
        current.append(rec)
        prev_number = rec.number
    if current:
        groups.append(tuple(current))
    return tuple(groups)
