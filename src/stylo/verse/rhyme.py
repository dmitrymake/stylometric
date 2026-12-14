"""Оценка рифмованности и грубой схемы рифмовки без внешнего словаря ударений.

Прокси-ключ строится по окончанию последнего слова строки (после отбрасывания
хвостовых энклитик и знаков ударения U+0300/U+0301), а пары в пределах строфы
находятся динамическим программированием по набору локальных строфических
шаблонов с лагами 1–3.

Известные ограничения прокси без ударений:
  - мужская рифма многосложных слов оценивается только со слабым весом ``approx``;
  - грамматические окончания (например, «доброго / старого») и списки с
    одинаковыми окончаниями дают ложные совпадения женского ключа;
  - фонетические явления (оглушение, йотация, безударная редукция, неточная
    рифма XX века) и разница ё/е в прокси без ударений не моделируются;
  - ДП покрывает только локальные шаблоны (пары лага 1–3, четверостишия ABAB
    и ABBA) и не является точным глобальным паросочетанием для произвольных
    схем (например, ABCABC); xAxA и терцины могут получать метку ABAB;
  - в ``lag_shares`` обе пары блока ABBA засчитываются в корзину ABBA (третий
    компонент кортежа);
  - ``UNRHYMED`` означает отсутствие рифменных совпадений по данному прокси,
    а не доказательство белого стиха; качество рифмы, тип клаузулы и метр
    без ударений не определяются.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Sequence

from .errors import VerseContractError
from .layout import EVIDENCE_MIN_LINES, normalize_prereform, strip_accent_marks

RHYME_LAGS = (1, 2, 3)
BACKGROUND_LAGS = (5, 6, 7)
EXACT_WEIGHT = 1.05
APPROX_WEIGHT = 0.90
QUATRAIN_BONUS = 0.02
RHYMED_RATE_MIN = 0.35
PAIR_SHARE_MIN = 0.15
MIN_PAIRS = 3
SCHEME_DOMINANCE = 0.55

ENCLITICS = frozenset({"же", "ж", "ли", "ль", "бы", "б"})

RHYME_THRESHOLDS = MappingProxyType({
    "rhyme_lags": RHYME_LAGS,
    "background_lags": BACKGROUND_LAGS,
    "exact_weight": EXACT_WEIGHT,
    "approx_weight": APPROX_WEIGHT,
    "quatrain_bonus": QUATRAIN_BONUS,
    "rhymed_rate_min": RHYMED_RATE_MIN,
    "pair_share_min": PAIR_SHARE_MIN,
    "min_pairs": MIN_PAIRS,
    "scheme_dominance": SCHEME_DOMINANCE,
})

_FORMAT_AND_ACCENT_RE = re.compile(
    r"[\u00ad\u0300\u0301\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]"
)
_CYR_WORD_RE = re.compile(r"[а-я]+")
_LOWER_VOWELS = frozenset("аеиоуыэюя")

RhymeScheme = Literal[
    "AABB",
    "ABAB",
    "ABBA",
    "MIXED_RHYMED",
    "UNRHYMED",
    "UNDETERMINED",
]

RHYMED_SCHEMES = frozenset({"AABB", "ABAB", "ABBA", "MIXED_RHYMED"})


@dataclass(frozen=True)
class RhymeKey:
    """Окончание клаузульного слова строки для прокси-сравнения без ударений."""

    monosyllabic: bool
    masculine: str
    feminine: str | None


@dataclass(frozen=True)
class RhymeProfile:
    """Сводка рифмованности и преобладающей схемы по строфам."""

    scheme: RhymeScheme
    n_lines: int
    n_pairs: int
    rhymed_line_rate: float | None
    lag_shares: tuple[float, float, float] | None
    local_partner_rate: float | None
    background_partner_rate: float | None

    def to_dict(self) -> dict:
        return {
            "scheme": self.scheme,
            "n_lines": self.n_lines,
            "n_pairs": self.n_pairs,
            "rhymed_line_rate": (
                None if self.rhymed_line_rate is None else round(self.rhymed_line_rate, 4)
            ),
            "lag_shares": (
                None
                if self.lag_shares is None
                else [round(value, 4) for value in self.lag_shares]
            ),
            "local_partner_rate": (
                None
                if self.local_partner_rate is None
                else round(self.local_partner_rate, 4)
            ),
            "background_partner_rate": (
                None
                if self.background_partner_rate is None
                else round(self.background_partner_rate, 4)
            ),
        }


def rhyme_key(line: str) -> RhymeKey | None:
    """Извлекает мужской и женский прокси-ключи из последнего слова строки."""
    if not isinstance(line, str):
        raise VerseContractError(f"line must be str, got {type(line).__name__}")
    cleaned = strip_accent_marks(line)
    cleaned = _FORMAT_AND_ACCENT_RE.sub("", cleaned)
    cleaned = normalize_prereform(cleaned).lower().replace("ё", "е")
    words = _CYR_WORD_RE.findall(cleaned)
    while len(words) > 1 and words[-1] in ENCLITICS:
        words.pop()
    if not words:
        return None
    word = words[-1]
    vowel_indices = [idx for idx, ch in enumerate(word) if ch in _LOWER_VOWELS]
    if not vowel_indices:
        return None
    last_v = vowel_indices[-1]
    if last_v == len(word) - 1:
        masculine = word[max(0, last_v - 1):]
    else:
        masculine = word[last_v:]
    feminine = word[vowel_indices[-2]:] if len(vowel_indices) >= 2 else None
    return RhymeKey(
        monosyllabic=len(vowel_indices) == 1,
        masculine=masculine,
        feminine=feminine,
    )


def keys_rhyme(
    a: RhymeKey | None,
    b: RhymeKey | None,
) -> Literal["exact", "approx"] | None:
    """Сравнивает два прокси-ключа и возвращает ``exact``, ``approx`` или ``None``."""
    if a is None or b is None:
        return None
    if a.feminine is not None and b.feminine is not None and a.feminine == b.feminine:
        return "exact"
    if a.masculine == b.masculine:
        if a.monosyllabic and b.monosyllabic:
            return "exact"
        return "approx"
    return None


def _match_stanza_keys(
    keys: Sequence[RhymeKey | None],
) -> tuple[int, int, dict[int, int]]:
    """Подбирает непересекающиеся рифменные пары в одной строфе через ДП."""
    n = len(keys)
    if n < 2:
        return 0, 0, {1: 0, 2: 0, 3: 0}

    pair_weight: dict[tuple[int, int], float] = {}
    for i in range(n):
        for lag in RHYME_LAGS:
            j = i + lag
            if j < n:
                quality = keys_rhyme(keys[i], keys[j])
                if quality is not None:
                    pair_weight[(i, j)] = (
                        EXACT_WEIGHT if quality == "exact" else APPROX_WEIGHT
                    )

    dp = [0.0] * (n + 1)
    choice: list[tuple[str, int, tuple[tuple[int, int], ...]]] = [
        ("skip", i + 1, ()) for i in range(n)
    ]

    for i in range(n - 1, -1, -1):
        best_sc = dp[i + 1]
        best_ch: tuple[str, int, tuple[tuple[int, int], ...]] = ("skip", i + 1, ())

        if (i, i + 1) in pair_weight:
            sc = pair_weight[(i, i + 1)] + dp[i + 2]
            if sc > best_sc + 1e-9:
                best_sc = sc
                best_ch = ("pair1", i + 2, ((i, i + 1),))

        # Бонус четверостишия не начисляется, если обе смежные пары (i,i+1) и (i+2,i+3)
        # уже рифмуются (монорим AAAA не должен принудительно превращаться в ABAB).
        both_adjacent = (i, i + 1) in pair_weight and (i + 2, i + 3) in pair_weight
        quatrain_bonus = 0.0 if both_adjacent else QUATRAIN_BONUS

        if i + 3 < n and (i, i + 2) in pair_weight and (i + 1, i + 3) in pair_weight:
            sc = (
                pair_weight[(i, i + 2)]
                + pair_weight[(i + 1, i + 3)]
                + quatrain_bonus
                + dp[i + 4]
            )
            if sc > best_sc + 1e-9:
                best_sc = sc
                best_ch = ("abab", i + 4, ((i, i + 2), (i + 1, i + 3)))

        if i + 3 < n and (i, i + 3) in pair_weight and (i + 1, i + 2) in pair_weight:
            sc = (
                pair_weight[(i, i + 3)]
                + pair_weight[(i + 1, i + 2)]
                + quatrain_bonus
                + dp[i + 4]
            )
            if sc > best_sc + 1e-9:
                best_sc = sc
                best_ch = ("abba", i + 4, ((i, i + 3), (i + 1, i + 2)))

        if i + 2 < n and (i, i + 2) in pair_weight:
            sc = pair_weight[(i, i + 2)] + dp[i + 3]
            if sc > best_sc + 1e-9:
                best_sc = sc
                best_ch = ("pair2", i + 3, ((i, i + 2),))

        if i + 3 < n and (i, i + 3) in pair_weight:
            sc = pair_weight[(i, i + 3)] + dp[i + 4]
            if sc > best_sc + 1e-9:
                best_sc = sc
                best_ch = ("pair3", i + 4, ((i, i + 3),))

        dp[i] = best_sc
        choice[i] = best_ch

    lag_counts = {1: 0, 2: 0, 3: 0}
    used: set[int] = set()
    n_pairs = 0
    cur = 0
    while cur < n:
        kind, nxt, pairs = choice[cur]
        for a, b in pairs:
            n_pairs += 1
            used.add(a)
            used.add(b)
            if kind == "abba":
                lag_counts[3] += 1
            else:
                lag_counts[b - a] += 1
        cur = nxt

    return n_pairs, len(used), lag_counts


def _partner_counts(
    keys: Sequence[RhymeKey | None],
    lags: tuple[int, ...],
) -> tuple[int, int]:
    """Считает строки с хотя бы одним партнёром на заданных расстояниях в строфе."""
    n = len(keys)
    eligible = 0
    matched = 0
    for i in range(n):
        has_neighbor = any(0 <= i + sign * lag < n for lag in lags for sign in (-1, 1))
        if not has_neighbor:
            continue
        eligible += 1
        if any(
            0 <= i + sign * lag < n and keys_rhyme(keys[i], keys[i + sign * lag]) is not None
            for lag in lags
            for sign in (-1, 1)
        ):
            matched += 1
    return matched, eligible


def rhyme_profile(stanzas: Sequence[Sequence[str]]) -> RhymeProfile:
    """Вычисляет профиль рифмовки по набору строф.

    При числе строк меньше ``EVIDENCE_MIN_LINES`` (24) возвращает схему
    ``UNDETERMINED``. Диагностические поля ``local_partner_rate`` и
    ``background_partner_rate`` в решающее правило схемы не входят.
    """
    if isinstance(stanzas, (str, bytes)):
        raise VerseContractError("stanzas must be a sequence of line sequences, not str/bytes")
    total_lines = 0
    total_pairs = 0
    total_rhymed_lines = 0
    lag_totals = {1: 0, 2: 0, 3: 0}
    local_matched = 0
    local_eligible = 0
    bg_matched = 0
    bg_eligible = 0

    try:
        stanza_list = tuple(stanzas)
    except TypeError as exc:
        raise VerseContractError("stanzas must be an iterable of line sequences") from exc

    for stanza in stanza_list:
        if isinstance(stanza, (str, bytes)):
            raise VerseContractError("each stanza must be a sequence of lines, not str/bytes")
        try:
            lines = tuple(stanza)
        except TypeError as exc:
            raise VerseContractError("each stanza must be an iterable of lines") from exc
        if not lines:
            continue
        keys = [rhyme_key(line) for line in lines]
        total_lines += len(keys)
        st_pairs, st_rhymed, st_lags = _match_stanza_keys(keys)
        total_pairs += st_pairs
        total_rhymed_lines += st_rhymed
        for lag in RHYME_LAGS:
            lag_totals[lag] += st_lags[lag]
        loc_m, loc_e = _partner_counts(keys, RHYME_LAGS)
        local_matched += loc_m
        local_eligible += loc_e
        bg_m, bg_e = _partner_counts(keys, BACKGROUND_LAGS)
        bg_matched += bg_m
        bg_eligible += bg_e

    rhymed_rate = (total_rhymed_lines / total_lines) if total_lines > 0 else None
    local_rate = (local_matched / local_eligible) if local_eligible > 0 else None
    bg_rate = (bg_matched / bg_eligible) if bg_eligible > 0 else None

    tot_lag_pairs = lag_totals[1] + lag_totals[2] + lag_totals[3]
    lag_shares = (
        (
            lag_totals[1] / tot_lag_pairs,
            lag_totals[2] / tot_lag_pairs,
            lag_totals[3] / tot_lag_pairs,
        )
        if tot_lag_pairs > 0
        else None
    )

    if total_lines < EVIDENCE_MIN_LINES:
        scheme: RhymeScheme = "UNDETERMINED"
    elif (
        rhymed_rate is None
        or rhymed_rate < RHYMED_RATE_MIN
        or total_pairs < max(MIN_PAIRS, int(PAIR_SHARE_MIN * total_lines))
    ):
        scheme = "UNRHYMED"
    elif lag_shares is not None:
        f1, f2, f3 = lag_shares
        best_share, best_name = max(
            (f1, "AABB"),
            (f2, "ABAB"),
            (f3, "ABBA"),
        )
        scheme = best_name if best_share >= SCHEME_DOMINANCE else "MIXED_RHYMED"  # type: ignore[assignment]
    else:
        scheme = "MIXED_RHYMED"

    return RhymeProfile(
        scheme=scheme,
        n_lines=total_lines,
        n_pairs=total_pairs,
        rhymed_line_rate=rhymed_rate,
        lag_shares=lag_shares,
        local_partner_rate=local_rate,
        background_partner_rate=bg_rate,
    )
