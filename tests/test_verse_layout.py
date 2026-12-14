"""Тесты разбора строчной разметки, слогов, порогов и классификации стих/проза/смесь."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

from stylo.jsonio import dumps_strict, loads_strict
from stylo.verse import (
    THRESHOLDS,
    VerseContractError,
    count_syllables,
    line_records,
    normalize_newlines,
    screen_text,
)
from stylo.verse.layout import run_line_step, short_line_runs, stanzas, syllable_profile


def _synthetic_rhymed_poem(stanzas_n: int = 7) -> str:
    """Синтетический рифмованный текст без цитат (схема ABAB)."""
    template = [
        "Синий ветер кружит над рекою,",
        "Тихий свет ложится на поля,",
        "Дальний берег спит под тишиною,",
        "Тёмный лес шумит у ковыля.",
        "Белый парус тает за туманом,",
        "Мягкий звон плывёт издалека,",
        "Лёгкий пар клубится над лиманом,",
        "Стройный мост блестит у родника.",
    ]
    blocks = []
    for idx in range(stanzas_n):
        start = (idx % 2) * 4
        blocks.append("\n".join(template[start : start + 4]))
    return "\n\n".join(blocks)


def _synthetic_uneven_rhymed_poem(repeats: int = 7) -> str:
    """Рифмованный стих с большим разбросом слогов (IQR > 2), опирающийся только на E1."""
    block = [
        "Снег у дороги,",
        "Тихий вечер плывёт над широким заливом,",
        "Гаснут тревоги,",
        "Месяц тихо блестит над высоким обрывом.",
    ]
    return "\n".join(block * repeats)


def _synthetic_unrhymed_isosyllabic(n_lines: int = 28) -> str:
    """Синтетический нерифмованный изосиллабический стих (9 слогов в строке)."""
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
    return "\n".join(pool[i % len(pool)] for i in range(n_lines))


def _synthetic_prose_paragraphs(n_paragraphs: int = 6) -> str:
    """Синтетическая абзацная проза без цитат."""
    para = (
        "Вечером на станции собралось немало приезжих, которые неспешно обсуждали "
        "дорогу, погоду и состояние просёлочного тракта после осенних дождей. "
        "Смотритель проверил фонари у крыльца, записал номера подвод в толстую "
        "тетрадь и распорядился подать кипяток в общую комнату для ожидания. "
        "К полуночи ветер стих, и на дворе стало слышно только редкий скрип ворот."
    )
    return "\n\n".join(para for _ in range(n_paragraphs))


def test_normalize_newlines_and_format_chars():
    raw = (
        "Пер\u00adвая строка\u200b\r\nВторая\u202e строка\rТретья\u2028"
        "Четвёртая\u2029Пятая\u0085Шестая\fСедьмая\vВосьмая\ufeff"
    )
    once = normalize_newlines(raw)
    assert once == normalize_newlines(once)
    assert all(ch not in once for ch in ("\r", "\u0085", "\u2028", "\u2029", "\f", "\v"))
    recs = line_records(raw)
    assert len(recs) == 8
    assert recs[0].text == "Первая строка"
    assert recs[1].text == "Вторая строка"
    assert recs[7].text == "Восьмая"


def test_count_syllables_prereform_uppercase_hard_sign_and_grave_accent():
    assert count_syllables("лѣсъ") == 1
    assert count_syllables("СИНІЙ ДОМЪ") == 3
    assert count_syllables("ЇѢѴ") == 3
    assert line_records("Ѳома и ДОМЪ")[0].text == "Фома и ДОМ"
    recs = line_records("Тихий ветер ш\u0450пчет в роще\nЁлка в роще мой покой")
    assert recs[0].words == 5
    assert recs[0].syllables == 8
    assert recs[1].text == "Ёлка в роще мой покой"
    assert recs[1].syllables == 7


def test_short_line_runs_exact_syllable_and_length_boundaries():
    """Границы 3/2 и 17/18 слогов, а также RUN_MIN_LINES 3/4."""
    four_3syl = "\n".join(["ла ла ла"] * 4)
    assert len(short_line_runs(line_records(four_3syl))) == 1
    three_3syl = "\n".join(["ла ла ла"] * 3)
    assert short_line_runs(line_records(three_3syl)) == ()
    broken_2syl = "\n".join(["ла ла ла", "ла ла", "ла ла ла", "ла ла ла"])
    assert short_line_runs(line_records(broken_2syl)) == ()

    line_17 = " ".join(["ла"] * 17)
    line_18 = " ".join(["ла"] * 18)
    assert len(short_line_runs(line_records("\n".join([line_17] * 4)))) == 1
    assert short_line_runs(line_records("\n".join([line_17, line_18, line_17, line_17]))) == ()


def test_rhymed_quatrains_are_verse_with_exact_numbers_and_evidence():
    scr = screen_text(_synthetic_rhymed_poem(stanzas_n=7))
    assert scr.kind == "verse"
    assert scr.reasons == ("E1_rhyme", "E2_isosyllabic")
    assert scr.n_lines == 28
    assert scr.n_words == 137
    assert scr.verse_word_share == 1.0
    assert len(scr.spans) == 1
    assert scr.spans[0].first_line == 1
    assert scr.spans[0].last_line == 34
    assert scr.spans[0].evidence == "rhyme+isosyllabic"
    assert scr.spans[0].scheme == "ABAB"
    assert scr.form is not None
    assert scr.form.label == "ABAB"
    assert scr.form.stress_source == "none"
    assert scr.form.stanza_size_mode == 4
    assert scr.form.mean_stanza_lines == 4.0


def test_uneven_rhymed_poem_uses_only_E1_evidence():
    scr = screen_text(_synthetic_uneven_rhymed_poem(repeats=7))
    assert scr.kind == "verse"
    assert scr.reasons == ("E1_rhyme",)
    assert scr.spans[0].evidence == "rhyme"
    assert scr.form is not None and scr.form.label == "ABAB"


def test_double_spaced_verse_preserves_rhyme_even_with_adjacent_header_or_missing_blank():
    """Модальный шаг серии сохраняет рифму при заголовке/эпиграфе или одной пропущенной пустой строке."""
    lines = [ln for ln in _synthetic_rhymed_poem(stanzas_n=7).splitlines() if ln.strip()]
    double_spaced = "\n\n".join(lines)
    scr = screen_text(double_spaced)
    assert scr.kind == "verse"
    assert scr.form is not None and scr.form.label == "ABAB"
    assert scr.form.rhyme.rhymed_line_rate is not None and scr.form.rhyme.rhymed_line_rate >= 0.8

    # Пропуск одной пустой строки (один разрыв == 1, остальные == 2) не разрушает шаг 2
    one_missing = lines[0] + "\n" + "\n\n".join(lines[1:])
    recs = line_records(one_missing)
    assert run_line_step(recs) == 2
    scr_missing = screen_text(one_missing)
    assert scr_missing.kind == "verse"
    assert scr_missing.form is not None and scr_missing.form.label == "ABAB"

    # Неровный рифмованный стих через пустую строку с заголовком+подписью сверху
    uneven = _synthetic_uneven_rhymed_poem(repeats=7).splitlines()
    with_header = "Заголовок стиха\nПодпись автора\n\n" + "\n\n".join(uneven)
    scr_uneven = screen_text(with_header)
    assert scr_uneven.kind == "verse"
    assert scr_uneven.form is not None and scr_uneven.form.label == "ABAB"


def test_double_spaced_prose_dialogue_remains_prose():
    lines = [
        "Вечером старый мастер",
        "тихо открыл свою лавку,",
        "положил на стол чертёж",
        "и проверил инструменты,",
        "потому что завтра утром",
        "нужно закончить работу",
        "для городского собрания",
        "и передать готовую раму",
    ] * 4
    scr = screen_text("\n\n".join(lines))
    assert scr.kind == "prose"
    assert scr.reasons == ("W1_unclassified_short_runs",)
    assert scr.form is None


def test_section_dividers_dashes_stars_and_cyrillic_roman():
    blocks = _synthetic_rhymed_poem(stanzas_n=12).split("\n\n")
    with_dashes = "\n\n— I —\n\n".join(
        "\n\n".join(blocks[i : i + 3]) for i in range(0, len(blocks), 3)
    )
    scr1 = screen_text(with_dashes)
    assert scr1.kind == "verse" and scr1.form is not None and scr1.form.label == "ABAB"

    # Кириллические римские разделители І, ІІ, Х, ХІІ и звёздочки * * *
    dividers = ["І", "Х", "ХІІ"]
    parts = ["\n\n".join(blocks[i : i + 3]) for i in range(0, len(blocks), 3)]
    with_cyr = parts[0]
    for div, part in zip(dividers, parts[1:]):
        with_cyr += f"\n\n{div}\n\n{part}"
    scr2 = screen_text(with_cyr)
    assert scr2.kind == "verse" and scr2.form is not None and scr2.form.label == "ABAB"

    stars = "\n\n* * *\n\n".join(_synthetic_rhymed_poem(stanzas_n=7).split("\n\n"))
    scr3 = screen_text(stars)
    assert scr3.kind == "verse"
    assert len(scr3.spans) == 1
    assert scr3.form is not None and scr3.form.stanza_size_mode == 4


def test_unrhymed_isosyllabic_and_iqr_exact_boundaries():
    scr = screen_text(_synthetic_unrhymed_isosyllabic(n_lines=28))
    assert scr.kind == "verse"
    assert scr.reasons == ("E2_isosyllabic",)
    assert scr.spans[0].evidence == "isosyllabic"
    assert scr.form is not None and scr.form.label == "UNRHYMED"

    # Точный метод exclusive для квартилей (inclusive дал бы 3.5)
    sp_ex = syllable_profile(list(range(1, 9)))
    assert sp_ex is not None and sp_ex.iqr == 4.5

    # Граница IQR 2 против 3 (все строки без рифмы, с заглавной)
    words_no_rhyme = [
        "Ветер", "Холод", "Камень", "Берег", "Поле", "Небо", "Тучи", "Дождик",
        "Парус", "Тропка", "Лодка", "Крыша", "Утро", "Вечер", "Солнце", "Месяц",
        "Город", "Рынок", "Мостик", "Речка", "Горы", "Степи", "Травы", "Листья",
    ]
    def _make_syl_line(prefix: str, target_syl: int, idx: int) -> str:
        # Односложные уникальные концы без рифмы
        ends = ["дом", "сад", "луч", "шум", "дым", "шаг", "вид", "вал",
                "бор", "мел", "сыр", "пыл", "рот", "нос", "бок", "ток",
                "зуб", "дуб", "суд", "пруд", "круг", "плуг", "гвоздь", "трость"]
        cur = count_syllables(prefix) + count_syllables(ends[idx])
        filler = ["то"] * max(0, target_syl - cur)
        return " ".join([prefix, *filler, ends[idx]])

    iqr2_lines = (
        [_make_syl_line(words_no_rhyme[i], 8, i) for i in range(8)]
        + [_make_syl_line(words_no_rhyme[i], 9, i) for i in range(8, 16)]
        + [_make_syl_line(words_no_rhyme[i], 10, i) for i in range(16, 24)]
    )
    scr_iqr2 = screen_text("\n".join(iqr2_lines))
    assert scr_iqr2.kind == "verse"
    assert scr_iqr2.reasons == ("E2_isosyllabic",)

    # При IQR = 3 и отсутствии прозаических признаков (переносов/тире) → fail-closed A4
    iqr3_lines = (
        [_make_syl_line(words_no_rhyme[i], 7, i) for i in range(8)]
        + [_make_syl_line(words_no_rhyme[i], 9, i) for i in range(8, 16)]
        + [_make_syl_line(words_no_rhyme[i], 11, i) for i in range(16, 24)]
    )
    scr_iqr3 = screen_text("\n".join(iqr3_lines))
    assert scr_iqr3.kind == "undetermined"
    assert scr_iqr3.reasons == ("A4_unresolved_line_structure",)


def test_capital_continuation_boundaries_and_median_5_boundary():
    """Границы open_pairs 7/8, доли заглавных 4/8 против 3/8 и медианы 4/5 слогов."""
    base = [
        "Вечерний ветер гонит тучи",
        "Над тихим полем ходит холод",
        "Далёкий берег тонет в дымке",
        "Холодный дождик бьёт по крыше",
        "Суровый путник ищет тропку",
        "Зелёный кедр шумит в овраге",
        "Высокий камень держит воду",
        "Широкий парус ловит шквалы",
    ] * 3  # 24 строки

    # 8 открытых пар, 4 с заглавной (0.50) → verse; 3 с заглавной (0.375) → prose
    def _build_cap(n_open: int, n_upper: int) -> str:
        out = []
        for idx, line in enumerate(base):
            txt = line if idx == 0 else (line if idx <= n_upper else line[0].lower() + line[1:])
            if idx < n_open:
                out.append(txt)  # открытый конец
            else:
                out.append(txt + ".")  # закрытый конец
        return "\n".join(out)

    assert screen_text(_build_cap(8, 4)).kind == "verse"
    assert screen_text(_build_cap(8, 3)).kind == "prose"
    # 7 открытых пар (< 8), 0 заглавных → ветка «мало пар» даёт verse
    assert screen_text(_build_cap(7, 0)).kind == "verse"
    assert screen_text(_build_cap(8, 0)).kind == "prose"

    # Граница медианы 4 слога против 5 слогов (с прозаическими строчными продолжениями не смешиваем)
    ends = ["дом", "сад", "луч", "шум", "дым", "шаг", "вид", "вал"] * 3
    syl4 = [f"Тихий наш {e}." for e in ends]
    syl5 = [f"Тихий ясный {e}." for e in ends]
    # 4 слога: E2 не срабатывает, но короткие строки без прозы → A4 (fail-closed)
    assert screen_text("\n".join(syl4)).kind == "undetermined"
    assert screen_text("\n".join(syl5)).kind == "verse"


def test_unresolved_free_verse_and_short_poem_with_note_fail_closed_A4():
    """Fail-closed: свободный стих (IQR>2, без рифмы) и короткий стих с длинным примечанием → A4."""
    note = " ".join(["примечание"] * 25)  # 1 длинная строка, 25 слов
    poem20 = "\n".join(["Вечерний ветер гонит тучи вдаль"] * 20)  # 20 строк, 100 слов (80% < 85%)
    scr = screen_text(f"{note}\n\n{poem20}")
    assert scr.kind == "undetermined"
    assert scr.reasons == ("A4_unresolved_line_structure",)
    assert scr.verse_word_share is None


def test_paragraph_prose_hard_wrapped_narrow_wrapped_and_dialogue_W1_W2():
    scr_p = screen_text(_synthetic_prose_paragraphs(n_paragraphs=6))
    assert scr_p.kind == "prose"
    assert scr_p.reasons == ()
    assert scr_p.form is None and scr_p.spans == ()

    hard_lines = [
        "Вечером на почтовой станции собралось немало усталых проезжих,",
        "которые спокойно обсуждали осеннюю распутицу и состояние моста.",
        "Смотритель зажёг масляную лампу у входной двери и проверил все",
        "подорожные листы, аккуратно переписав фамилии в журнал прихода.",
        "В соседней комнате тихо потрескивали берёзовые поленья в печи,",
        "а за окном моросил мелкий дождь, барабаня по железному карнизу.",
        "Кучер распряг лошадей, отвёл их под навес и принес охапку сена,",
        "после чего вернулся к крыльцу с большим медным чайником в руках.",
    ] * 5
    scr_hw = screen_text("\n".join(hard_lines))
    assert scr_hw.kind == "prose" and scr_hw.reasons == ()

    narrow_lines = [
        "Вечером старый мастер",
        "тихо открыл свою лавку,",
        "положил на стол чертёж",
        "и проверил инструменты,",
        "потому что завтра утром",
        "нужно закончить работу",
        "для городского собрания",
        "и передать готовую раму",
    ] * 4
    scr_nw = screen_text("\n".join(narrow_lines))
    assert scr_nw.kind == "prose"
    assert scr_nw.reasons == ("W1_unclassified_short_runs",)

    # Разносложный диалог с тире (IQR > 2, >= 24 строк) сохраняет статус прозы (положительный признак диалога)
    dash_dialogue = "\n".join([
        "— Ты уже там?",
        "— Нет, на дальней пристани сегодня почти никого нет.",
        "— Пойдём домой?",
        "— Подожди немного, скоро выйдет капитан судна.",
        "— Холодно?",
        "— Значит, успеем зайти в сторожку до обеда.",
    ] * 5)
    assert screen_text(dash_dialogue).kind == "prose"

    # Небольшая стиховая вставка (< 5% слов) → prose + ровно W2
    long_prose = _synthetic_prose_paragraphs(n_paragraphs=60)
    poem = _synthetic_rhymed_poem(stanzas_n=7)
    scr_w2 = screen_text(f"{long_prose}\n\n{poem}\n\n{long_prose}")
    assert scr_w2.kind == "prose"
    assert scr_w2.reasons == ("W2_minor_verse_spans",)
    assert len(scr_w2.spans) == 1 and scr_w2.spans[0].scheme == "ABAB"


def test_exact_word_cyrillic_line_and_share_thresholds():
    """Точные границы 39/40 слов, 23/24 строки, 240/400 vs 240/401 кириллицы, 0.85 и 0.05."""
    # 39 против 40 слов (строки > 17 слогов)
    w13 = " ".join(["переговоры"] * 13)
    w14 = " ".join(["переговоры"] * 14)
    assert screen_text(f"{w13}\n{w13}\n{w13}").reasons == ("A1_too_short",)
    scr40 = screen_text(f"{w13}\n{w13}\n{w14}")
    assert scr40.kind == "prose" and scr40.reasons == ()

    # 240/400 = 0.60 кириллицы → prose; 240/401 → A2
    line_60 = " ".join(["переговоры"] * 6 + ["discussion"] * 4)
    assert screen_text("\n".join([line_60] * 4)).kind == "prose"
    assert screen_text("\n".join([line_60] * 3 + [line_60 + "a"])).reasons == ("A2_non_cyrillic",)

    # 23 против 24 строк
    lines24 = [ln for ln in _synthetic_rhymed_poem(stanzas_n=6).splitlines() if ln.strip()]
    assert len(lines24) == 24
    assert screen_text("\n".join(lines24)).kind == "verse"
    assert screen_text("\n".join(lines24[:23])).reasons == ("A3_too_few_lines_for_form",)

    # Граница verse/mixed 0.85 (272 стиховых слова + 48 прозаических = 0.85 vs + 49)
    aabb4 = [
        "Синий ветер над поляной",
        "Светит месяц над туманой",
        "Тихо шепчет старый лес",
        "Тень спускается с небес",
    ]
    verse_272 = "\n".join(aabb4 * 17)  # 68 строк × 4 слова = 272 слова
    prose_48 = " ".join(["переговоры"] * 48)
    prose_49 = " ".join(["переговоры"] * 49)
    assert screen_text(f"{verse_272}\n\n{prose_48}").kind == "verse"
    assert screen_text(f"{verse_272}\n\n{prose_49}").kind == "mixed"

    # Граница mixed/prose 0.05 (112 стиховых слов + 2128 прозаических = 0.05 vs + 2129)
    verse_112 = "\n".join(aabb4 * 7)  # 28 строк × 4 слова = 112 слов
    prose_2128 = "\n".join([" ".join(["переговоры"] * 76)] * 28)
    prose_2129 = prose_2128 + " переговоры"
    assert screen_text(f"{verse_112}\n\n{prose_2128}").kind == "mixed"
    scr_below = screen_text(f"{verse_112}\n\n{prose_2129}")
    assert scr_below.kind == "prose" and scr_below.reasons == ("W2_minor_verse_spans",)


def test_a0_boundary_2_vs_3_lines_and_short_single_line():
    w25 = " ".join(["переговоры"] * 25)
    assert screen_text(f"{w25}\n\n{w25}").reasons == ("A0_no_line_structure",)
    assert screen_text(f"{w25}\n\n{w25}\n\n{w25}").kind == "prose"

    poem_flat = " ".join(_synthetic_rhymed_poem(stanzas_n=7).split())
    assert 40 <= len(poem_flat.split()) < 200
    assert screen_text(poem_flat).reasons == ("A0_no_line_structure",)


def test_prose_with_embedded_poems_is_mixed_with_per_span_schemes():
    prose_before = "\n".join([
        "Глава первая о летней поездке к дальнему заливу и старой мельнице "
        "за длинным еловым бором, где обычно останавливались рыбаки и лодочники.",
        "",
        "Путники расположились у костра, разобрали припасы и вскоре нашли в "
        "старой дорожной тетради несколько листков со стихами неизвестного "
        "сочинителя, аккуратно переписанных чёрными чернилами много лет назад.",
        "",
    ])
    poem_rhymed = _synthetic_rhymed_poem(stanzas_n=7)
    prose_mid = "\n\n" + _synthetic_prose_paragraphs(n_paragraphs=4) + "\n\n"
    poem_unrhymed = _synthetic_unrhymed_isosyllabic(n_lines=28)
    prose_after = "\n\n" + _synthetic_prose_paragraphs(n_paragraphs=4)
    scr = screen_text(f"{prose_before}\n{poem_rhymed}{prose_mid}{poem_unrhymed}{prose_after}")
    assert scr.kind == "mixed"
    assert len(scr.spans) == 2
    assert scr.spans[0].first_line == 5
    assert scr.spans[0].n_lines == 28
    assert scr.spans[0].evidence == "rhyme+isosyllabic"
    assert scr.spans[0].scheme == "ABAB"
    assert scr.spans[1].evidence == "isosyllabic"
    assert scr.spans[1].scheme == "UNRHYMED"


def test_screen_rejects_non_str_and_exposes_immutable_thresholds():
    with pytest.raises(VerseContractError, match="must be str"):
        screen_text(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        THRESHOLDS["min_words"] = 10  # type: ignore[index]


def test_screen_dict_never_contains_input_text_and_is_cross_process_deterministic():
    marker_poem = _synthetic_rhymed_poem(stanzas_n=7).replace("парус", "КВАЗАР")
    payload = dumps_strict(screen_text(marker_poem).to_dict(), indent=2)
    assert "квазар" not in payload.lower()
    assert "ветер" not in payload.lower()
    assert loads_strict(payload)["kind"] == "verse"

    repo_src = pathlib.Path(__file__).resolve().parents[1] / "src"
    outputs = []
    for seed in ("1", "42", "99991"):
        env = dict(os.environ, PYTHONPATH=str(repo_src), PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from stylo.jsonio import dumps_strict; "
                    "from stylo.verse import screen_text; "
                    f"print(dumps_strict(screen_text({marker_poem!r}).to_dict()))"
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        outputs.append(proc.stdout)
    assert outputs[0] == outputs[1] == outputs[2]
