"""Тесты охранника покрытия стихотворной формы (R0u, R0, R1u, R2, R1, R1b)."""
from __future__ import annotations

import pytest

from stylo.jsonio import dumps_strict, loads_strict
from stylo.verse import (
    FormSignature,
    RhymeProfile,
    SyllableProfile,
    TextScreen,
    VerseContractError,
    VerseSpan,
    assess_form_coverage,
    form_label,
    screen_text,
)


def _prose_text() -> str:
    para = (
        "Вечером на пристани собралось немало приезжих, которые неспешно обсуждали "
        "погоду, уровень воды в реке и состояние старого деревянного моста. "
        "Смотритель проверил фонари у крыльца и записал время прибытия в журнал."
    )
    return "\n\n".join(para for _ in range(5))


def _aabb_text() -> str:
    block = "\n".join([
        "Синий ветер над поляной",
        "Светит месяц над туманой",
        "Тихо шепчет старый лес",
        "Тень спускается с небес",
    ])
    return "\n\n".join(block for _ in range(7))


def _abab_text() -> str:
    block = "\n".join([
        "Синий ветер над поляной",
        "Тихо шепчет старый лес",
        "Светит месяц над туманой",
        "Тень спускается с небес",
    ])
    return "\n\n".join(block for _ in range(7))


def _mixed_rhymed_text() -> str:
    aabb = "\n".join([
        "Синий ветер над поляной",
        "Светит месяц над туманой",
        "Тихо шепчет старый лес",
        "Тень спускается с небес",
    ])
    abab = "\n".join([
        "Белый парус за туманом",
        "Мягкий звон издалека",
        "Лёгкий пар над тем лиманом",
        "Стройный мост у родника",
    ])
    return "\n\n".join([aabb, abab] * 4)


def _unrhymed_verse_text() -> str:
    pool = [
        "Вечерний ветер гонит тучи",
        "Над тихим полем ходит холод",
        "Далёкий берег тонет в дымке",
        "Холодный дождик бьёт по крыше",
        "Суровый путник ищет тропку",
        "Зелёный кедр шумит в овраге",
        "Высокий камень держит воду",
        "Широкий парус ловит шквалы",
    ]
    return "\n".join(pool * 4)


def test_end_to_end_prose_and_mixed_and_mixed_rhymed_in_guard():
    prose = screen_text(_prose_text())
    aabb = screen_text(_aabb_text())
    abab = screen_text(_abab_text())
    mixed_rh = screen_text(_mixed_rhymed_text())
    unrhymed = screen_text(_unrhymed_verse_text())
    prosimetrum = screen_text(f"{_prose_text()}\n\n{_aabb_text()}\n\n{_prose_text()}")

    assert form_label(prose) == "prose"
    assert form_label(aabb) == "verse:AABB"
    assert form_label(abab) == "verse:ABAB"
    assert form_label(mixed_rh) == "verse:MIXED_RHYMED"
    assert form_label(unrhymed) == "verse:UNRHYMED"
    assert form_label(prosimetrum) == "mixed:AABB"

    # Проза против прозаической панели
    rep_ok = assess_form_coverage(prose, {"a": [prose], "b": [prose]}, hypothesis=["a", "a"])
    assert rep_ok.decision == "compatible"
    assert rep_ok.rules == ()
    assert rep_ok.hypothesis == ("a",)

    # Стих против прозаической панели → точный порядок [R0, R2, R1]
    rep_vp = assess_form_coverage(aabb, {"a": [prose], "b": [prose]})
    assert rep_vp.decision == "abstain"
    assert [r.code for r in rep_vp.rules] == [
        "R0_kind_not_covered",
        "R2_rhymed_unrhymed_mismatch",
        "R1_form_coupled_to_single_candidate",
    ]

    # MIXED_RHYMED против AABB панели → срабатывает R1, но НЕ R2
    rep_mr = assess_form_coverage(mixed_rh, {"a": [aabb], "b": [aabb]})
    assert [r.code for r in rep_mr.rules] == ["R1_form_coupled_to_single_candidate"]

    # UNRHYMED против рифмованной панели → [R2, R1]
    rep_unr = assess_form_coverage(unrhymed, {"a": [aabb], "b": [abab]})
    assert [r.code for r in rep_unr.rules] == [
        "R2_rhymed_unrhymed_mismatch",
        "R1_form_coupled_to_single_candidate",
    ]

    # mixed:AABB против панели из чистых verse:AABB → [R0, R1]
    rep_mx = assess_form_coverage(prosimetrum, {"a": [aabb], "b": [aabb]})
    assert [r.code for r in rep_mx.rules] == [
        "R0_kind_not_covered",
        "R1_form_coupled_to_single_candidate",
    ]


def test_undetermined_and_unresolved_free_verse_abstain_R0u():
    prose = screen_text(_prose_text())
    flat = screen_text(" ".join(_aabb_text().split()))
    rep_a0 = assess_form_coverage(flat, {"a": [prose], "b": [prose]})
    assert rep_a0.decision == "abstain"
    assert [r.code for r in rep_a0.rules] == ["R0u_target_kind_undetermined"]

    # Короткий стих с примечанием (A4) тоже переводит guard в abstain (fail-closed)
    note = " ".join(["примечание"] * 25)
    poem20 = "\n".join(["Вечерний ветер гонит тучи вдаль"] * 20)
    a4_screen = screen_text(f"{note}\n\n{poem20}")
    rep_a4 = assess_form_coverage(a4_screen, {"a": [prose], "b": [prose]})
    assert rep_a4.decision == "abstain"
    assert [r.code for r in rep_a4.rules] == ["R0u_target_kind_undetermined"]


def test_target_with_undetermined_scheme_abstains_only_R1u():
    """Защитная ветка R1u для вручную собранного TextScreen (R1b при этом не дублируется)."""
    aabb = screen_text(_aabb_text())
    manual_und = TextScreen(
        kind="verse",
        reasons=("E2_isosyllabic",),
        n_lines=20,
        n_words=80,
        verse_word_share=1.0,
        spans=(VerseSpan(1, 20, 20, 80, "isosyllabic", "UNDETERMINED"),),
        form=FormSignature(
            rhyme=RhymeProfile("UNDETERMINED", 20, 0, None, None, None, None),
            syllables=SyllableProfile(20, 8.0, 8.0, 8.0, 8.0),
            stanza_size_mode=4,
            mean_stanza_lines=4.0,
        ),
    )
    rep = assess_form_coverage(manual_und, {"a": [aabb], "b": [aabb]}, hypothesis=["a"])
    assert rep.decision == "abstain"
    assert [r.code for r in rep.rules] == ["R1u_target_form_undetermined"]


def test_min_candidates_and_R1b_for_prose_and_verse():
    prose = screen_text(_prose_text())
    aabb = screen_text(_aabb_text())
    abab = screen_text(_abab_text())

    # min_candidates=1 снимает R1 при 1 совпавшем кандидате
    rep_m1 = assess_form_coverage(aabb, {"a": [aabb], "b": [abab]}, min_candidates=1)
    assert rep_m1.decision == "compatible"

    # min_candidates=3 при 2 прозаиках → ровно R0
    rep_m3 = assess_form_coverage(prose, {"a": [prose], "b": [prose]}, min_candidates=3)
    assert [r.code for r in rep_m3.rules] == ["R0_kind_not_covered"]

    # R1b работает и для прозы, и для стиха
    rep_prose_r1b = assess_form_coverage(
        prose, {"a": [prose], "b": [prose], "c": [aabb]}, hypothesis=["a", "c"]
    )
    assert [r.code for r in rep_prose_r1b.rules] == ["R1b_hypothesis_candidate_missing_target_form"]

    rep_verse_r1b = assess_form_coverage(
        aabb, {"a": [aabb], "b": [aabb], "c": [abab]}, hypothesis=["a", "c"]
    )
    assert [r.code for r in rep_verse_r1b.rules] == ["R1b_hypothesis_candidate_missing_target_form"]

    # Покрытие формы в панели не проверяет жанр (если у кандидата есть AABB — compatible)
    rep_cov = assess_form_coverage(
        aabb, {"a": [aabb], "b": [abab, aabb]}, hypothesis=["a", "b"]
    )
    assert rep_cov.decision == "compatible"


def test_invalid_inputs_raise_contract_error_with_specific_messages():
    prose = screen_text(_prose_text())
    with pytest.raises(VerseContractError, match="non-empty mapping"):
        assess_form_coverage(prose, {})
    with pytest.raises(VerseContractError, match="non-empty trimmed string"):
        assess_form_coverage(prose, {"   ": [prose]})
    with pytest.raises(VerseContractError, match="has no works"):
        assess_form_coverage(prose, {"author_a": []})
    with pytest.raises(VerseContractError, match="absent from panel"):
        assess_form_coverage(prose, {"a": [prose], "b": [prose]}, hypothesis=["missing"])
    with pytest.raises(VerseContractError, match="integer >= 1"):
        assess_form_coverage(prose, {"a": [prose]}, min_candidates=0)
    with pytest.raises(VerseContractError, match="integer >= 1"):
        assess_form_coverage(prose, {"a": [prose]}, min_candidates=True)  # type: ignore[arg-type]
    with pytest.raises(VerseContractError, match="iterable of TextScreen"):
        assess_form_coverage(prose, {"a": 123})  # type: ignore[dict-item]
    with pytest.raises(VerseContractError, match="not a string"):
        assess_form_coverage(prose, {"a": [prose], "b": [prose]}, hypothesis="a")  # type: ignore[arg-type]
    with pytest.raises(VerseContractError, match="NFC normalization"):
        assess_form_coverage(prose, {"ёж": [prose], "е\u0308ж": [prose]})


def test_guard_dict_is_strict_json_and_carries_form_scope():
    aabb = screen_text(_aabb_text())
    abab = screen_text(_abab_text())
    rep = assess_form_coverage(aabb, {"b": [abab], "a": [aabb]}, hypothesis=["a", "b"])
    loaded = loads_strict(dumps_strict(rep.to_dict(), indent=2))
    assert loaded["decision"] == "abstain"
    assert loaded["label_definition"] == "kind:rhyme_scheme_proxy"
    assert "не определяет метр" in loaded["form_scope"]
    assert list(loaded["panel_labels"].keys()) == ["a", "b"]
