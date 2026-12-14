"""Тесты прокси-ключей рифмы без ударений и ДП-матчера строф."""
from __future__ import annotations

import pytest

from stylo.verse import VerseContractError, keys_rhyme, rhyme_key, rhyme_profile


def test_rhyme_key_masculine_feminine_monosyllable_yo_and_hard_sign():
    k_mono = rhyme_key("Шумит осенний лес")
    assert k_mono is not None
    assert k_mono.monosyllabic is True
    assert k_mono.masculine == "ес"
    assert k_mono.feminine is None

    k_poly = rhyme_key("Лежит широкая дорога")
    assert k_poly is not None
    assert k_poly.monosyllabic is False
    assert k_poly.masculine == "га"
    assert k_poly.feminine == "ога"

    assert keys_rhyme(rhyme_key("Тёмный лес"), rhyme_key("Странный бес")) == "exact"
    assert keys_rhyme(rhyme_key("Тёмный лес"), rhyme_key("Высоких небес")) == "approx"
    assert rhyme_key("Шумит берёза") == rhyme_key("Шумит береза")
    assert rhyme_key("Стоит мой домъ") == rhyme_key("Стоит мой дом")
    assert keys_rhyme(rhyme_key("Старый домъ"), rhyme_key("Тёмный томъ")) == "exact"
    assert rhyme_key("12345") is None
    assert rhyme_key("б в г д") is None


def test_rhyme_key_drops_trailing_enclitics_and_combining_marks():
    k1 = rhyme_key("Куда ведёт доро\u0301га же?")
    k2 = rhyme_key("У старого поро\u0301га ли")
    assert k1 is not None and k2 is not None
    assert k1.feminine == "ога" and k2.feminine == "ога"
    assert keys_rhyme(k1, k2) == "exact"

    k_grave = rhyme_key("Ветка тихо ш\u0450пчет")
    k_plain = rhyme_key("Ручеёк не ропчет")
    assert k_grave is not None and k_plain is not None
    assert k_grave.feminine == "епчет"
    assert keys_rhyme(k_grave, k_plain) == "approx"

    for encl in ("ж", "ль", "бы", "б"):
        k = rhyme_key(f"Пришёл на берег {encl}")
        assert k is not None and k.feminine == "ерег"
    assert rhyme_key("ли") is not None


def test_open_masculine_needs_matching_support():
    assert keys_rhyme(rhyme_key("Тяжёлая рука"), rhyme_key("Усталая нога")) is None
    assert keys_rhyme(rhyme_key("Весёлая сестра"), rhyme_key("Весенняя пора")) == "approx"


def test_feminine_tail_match():
    assert keys_rhyme(rhyme_key("Над тихою поляной"), rhyme_key("Под шапкою багряной")) == "exact"
    assert keys_rhyme(rhyme_key("Светило в тишине"), rhyme_key("Плывёт по волне")) == "approx"


def test_inflection_false_positive_is_documented():
    assert keys_rhyme(rhyme_key("У мастера доброго"), rhyme_key("У сторожа старого")) == "exact"


def test_matcher_recovers_aabb_abab_abba_with_phase_shift():
    orphan = ["Заглавная строка без пары"]

    aabb_block = [
        "Синий ветер над поляной",
        "Светит месяц над туманой",
        "Тихо шепчет старый лес",
        "Тень спускается с небес",
    ]
    aabb = rhyme_profile([orphan + aabb_block * 6])
    assert aabb.scheme == "AABB"
    assert aabb.lag_shares == (1.0, 0.0, 0.0)

    abab_block = [
        "Синий ветер над поляной",
        "Тихо шепчет старый лес",
        "Светит месяц над туманой",
        "Тень спускается с небес",
    ]
    abab = rhyme_profile([orphan + abab_block * 6])
    assert abab.scheme == "ABAB"
    assert abab.lag_shares == (0.0, 1.0, 0.0)

    abba_block = [
        "Синий ветер над поляной",
        "Тихо шепчет старый лес",
        "Тень спускается с небес",
        "Светит месяц над туманой",
    ]
    abba = rhyme_profile([orphan + abba_block * 6])
    assert abba.scheme == "ABBA"
    assert abba.lag_shares == (0.0, 0.0, 1.0)


def test_monorhyme_aaaa_is_not_forced_into_abab():
    """Монорим AAAA не получает бонус ABAB и детерминированно даёт AABB."""
    stanza = [
        "Белый берег у дороги",
        "Тихий вечер без тревоги",
        "Светлый камень у остроги",
        "Дальний отблеск у берлоги",
    ] * 7
    prof = rhyme_profile([stanza])
    assert prof.scheme == "AABB"
    assert prof.lag_shares == (1.0, 0.0, 0.0)
    assert prof.to_dict() == rhyme_profile([stanza]).to_dict()


def test_dp_isolated_pair2_pair3_and_mixed_rhymed_dominance_threshold():
    """Проверка веток pair2, pair3, схемы MIXED_RHYMED и границы SCHEME_DOMINANCE 0.55."""
    # pair3: [A, X, Y, A'] без внутренней пары
    stanza_p3 = [
        "Синий ветер над поляной",
        "Холодный дождик бьёт по крыше",
        "Высокий камень держит воду",
        "Светит месяц над туманой",
    ]
    prof_p3 = rhyme_profile([stanza_p3] * 6)
    assert prof_p3.n_pairs == 6
    assert prof_p3.lag_shares == (0.0, 0.0, 1.0)
    assert prof_p3.scheme == "ABBA"

    # pair2: [A, X, A']
    stanza_p2 = [
        "Синий ветер над поляной",
        "Холодный дождик бьёт по крыше",
        "Светит месяц над туманой",
    ]
    prof_p2 = rhyme_profile([stanza_p2] * 8)
    assert prof_p2.n_pairs == 8
    assert prof_p2.lag_shares == (0.0, 1.0, 0.0)
    assert prof_p2.scheme == "ABAB"

    # MIXED_RHYMED: 6 терцетов lag-1 + 6 терцетов lag-2 → (0.5, 0.5, 0.0)
    stanza_p1 = [
        "Синий ветер над поляной",
        "Светит месяц над туманой",
        "Холодный дождик бьёт по крыше",
    ]
    prof_mixed = rhyme_profile([stanza_p1] * 6 + [stanza_p2] * 6)
    assert prof_mixed.scheme == "MIXED_RHYMED"
    assert prof_mixed.lag_shares == (0.5, 0.5, 0.0)

    # Ровно 11/20 = 0.55 → AABB
    prof_55 = rhyme_profile([stanza_p1] * 11 + [stanza_p2] * 9)
    assert prof_55.scheme == "AABB"


def test_rhymed_rate_exact_threshold_35_vs_30_and_23_vs_24_lines():
    rhymed_pair = ["Синий ветер над поляной", "Светит месяц над туманой"]
    unrhymed_pair = ["Вечерний ветер гонит тучи", "Высокий камень держит воду"]
    # 7 рифмованных + 13 нерифмованных двустиший = 14/40 = 0.35 → AABB
    assert rhyme_profile([rhymed_pair] * 7 + [unrhymed_pair] * 13).scheme == "AABB"
    # 6 + 14 = 12/40 = 0.30 → UNRHYMED
    assert rhyme_profile([rhymed_pair] * 6 + [unrhymed_pair] * 14).scheme == "UNRHYMED"

    # 24 против 23 строк
    aabb4 = [
        "Синий ветер над поляной",
        "Светит месяц над туманой",
        "Тихо шепчет старый лес",
        "Тень спускается с небес",
    ]
    assert rhyme_profile([aabb4 * 6]).scheme == "AABB"
    assert rhyme_profile([(aabb4 * 6)[:23]]).scheme == "UNDETERMINED"


def test_unrhymed_block_background_rate_and_invalid_types():
    stanza = [
        "Вечерний ветер гонит тучи",
        "Над тихим полем ходит холод",
        "Далёкий берег тонет в дымке",
        "Холодный дождик бьёт по крыше",
        "Суровый путник ищет тропку",
        "Зелёный кедр шумит в овраге",
        "Высокий камень держит воду",
        "Широкий парус ловит шквалы",
    ] * 4
    prof = rhyme_profile([stanza])
    assert prof.scheme == "UNRHYMED"
    assert prof.rhymed_line_rate == 0.0

    refrain_stanza = [
        "Синий ветер над поляной",
        "Светит месяц над туманой",
        "Тихо шепчет старый лес",
        "Тень спускается с небес",
        "Снег ложится у дороги",
        "Звон стихает на пороге",
    ] * 5
    prof_ref = rhyme_profile([refrain_stanza])
    assert prof_ref.background_partner_rate is not None and prof_ref.background_partner_rate > 0.3
    assert prof_ref.scheme == "AABB"

    with pytest.raises(VerseContractError, match="not str/bytes"):
        rhyme_profile("строка")  # type: ignore[arg-type]
    with pytest.raises(VerseContractError, match="not str/bytes"):
        rhyme_profile(["строка"])  # type: ignore[list-item]
