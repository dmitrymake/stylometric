"""Проверка сырых русских текстов на стихотворную форму и покрытие формы в панели."""
from __future__ import annotations

from types import MappingProxyType

from .errors import VerseContractError, VerseScreenError
from .guard import FormGuardReport, GuardRule, assess_form_coverage, form_label
from .layout import (
    GUARD_SCHEMA,
    LAYOUT_THRESHOLDS,
    SCREEN_SCHEMA,
    VERSE_CONTRACT,
    LineRecord,
    SyllableProfile,
    count_syllables,
    line_records,
    normalize_newlines,
)
from .rhyme import (
    RHYME_THRESHOLDS,
    RhymeKey,
    RhymeProfile,
    RhymeScheme,
    keys_rhyme,
    rhyme_key,
    rhyme_profile,
)
from .scan import engine_identity, guard_paths, screen_paths
from .screen import FormSignature, TextKind, TextScreen, VerseSpan, screen_text

THRESHOLDS = MappingProxyType({**LAYOUT_THRESHOLDS, **RHYME_THRESHOLDS})

__all__ = [
    "FormGuardReport",
    "FormSignature",
    "GUARD_SCHEMA",
    "GuardRule",
    "LineRecord",
    "RhymeKey",
    "RhymeProfile",
    "RhymeScheme",
    "SCREEN_SCHEMA",
    "SyllableProfile",
    "THRESHOLDS",
    "TextKind",
    "TextScreen",
    "VERSE_CONTRACT",
    "VerseContractError",
    "VerseScreenError",
    "VerseSpan",
    "assess_form_coverage",
    "count_syllables",
    "engine_identity",
    "form_label",
    "guard_paths",
    "keys_rhyme",
    "line_records",
    "normalize_newlines",
    "rhyme_key",
    "rhyme_profile",
    "screen_paths",
    "screen_text",
]
