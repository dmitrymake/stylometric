"""Тесты CLI-подкоманд `stylo verse screen` и `stylo verse guard`."""
from __future__ import annotations

import hashlib
import logging
import os
import pathlib

import pytest

from stylo.cli import main
from stylo.jsonio import loads_strict
from stylo.verse.errors import VerseContractError, VerseScreenError
from stylo.verse.scan import read_text_strict


def _poem_aabb(suffix: str = "") -> str:
    block = "\n".join([
        f"Синий ветер над поляной{suffix}",
        f"Светит месяц над туманой{suffix}",
        f"Тихо шепчет старый лес{suffix}",
        f"Тень спускается с небес{suffix}",
    ])
    return "\n\n".join(block for _ in range(7))


def _poem_abab() -> str:
    block = "\n".join([
        "Синий ветер над поляной",
        "Тихо шепчет старый лес",
        "Светит месяц над туманой",
        "Тень спускается с небес",
    ])
    return "\n\n".join(block for _ in range(7))


def _prose_text() -> str:
    para = (
        "Утром на пристани собралось немало людей, которые спокойно обсуждали "
        "погоду, уровень воды в реке и расписание пароходов до нижнего города. "
        "Капитан осмотрел канаты, записал время отправления в судовую тетрадь и "
        "распорядился убрать трап перед самым свистком."
    )
    return "\n\n".join(para for _ in range(5))


def test_screen_cli_schema_hashes_uppercase_txt_dedup_and_no_text_leak(
    tmp_path: pathlib.Path,
    capsys,
):
    root = tmp_path / "raw"
    (root / "author_a").mkdir(parents=True)
    w1 = root / "author_a" / "w1.TXT"
    w1_text = _prose_text().replace("пароходов", "КВАЗАРПРОЗА")
    w1.write_text(w1_text, encoding="utf-8")
    (root / "author_a" / "notes.md").write_text("ignored", encoding="utf-8")
    single = tmp_path / "poem.txt"
    poem_text = _poem_aabb().replace("поляной", "КВАЗАРСТИХ")
    single.write_text(poem_text, encoding="utf-8")

    # Повторный каталог и файл не удваивают ни files, ни ignored_non_txt
    rc = main(["verse", "screen", str(root), str(root), str(single), str(single)])
    assert rc == 0
    stdout_raw = capsys.readouterr().out
    assert "квазар" not in stdout_raw.lower()
    data = loads_strict(stdout_raw)
    assert set(data.keys()) == {
        "schema_version",
        "claim_status",
        "limitations",
        "engine",
        "files",
        "summary",
    }
    assert data["schema_version"] == "stylo.verse.screen-report.v1"
    assert data["claim_status"] == "engineering"
    assert len(data["limitations"]) >= 2
    assert data["engine"]["contract"] == "stylo.verse/v1"
    assert len(data["engine"]["source_sha256"]) == 64
    assert data["summary"] == {
        "n_files": 2,
        "kinds": {"prose": 1, "verse": 1},
        "ignored_non_txt": 1,
    }
    by_path = {row["path"]: row for row in data["files"]}
    assert by_path[w1.as_posix()]["sha256"] == hashlib.sha256(w1.read_bytes()).hexdigest()
    assert by_path[single.as_posix()]["sha256"] == hashlib.sha256(single.read_bytes()).hexdigest()


def test_screen_fail_on_positive_and_negative_and_out_on_failure(
    tmp_path: pathlib.Path,
    capsys,
):
    prose_file = tmp_path / "prose.txt"
    prose_file.write_text(_prose_text(), encoding="utf-8")
    assert main(["verse", "screen", str(prose_file), "--fail-on", "verse", "--fail-on", "mixed"]) == 0
    capsys.readouterr()

    poem_file = tmp_path / "poem.txt"
    poem_file.write_text(_poem_aabb(), encoding="utf-8")
    out_fail = tmp_path / "fail_report.json"
    with pytest.raises(VerseScreenError, match="verse"):
        main(["verse", "screen", str(poem_file), "--fail-on", "verse", "--out", str(out_fail)])
    stdout_text = capsys.readouterr().out
    assert loads_strict(stdout_text) == loads_strict(out_fail.read_text(encoding="utf-8"))

    mixed_file = tmp_path / "mixed.txt"
    mixed_file.write_text(f"{_prose_text()}\n\n{_poem_aabb()}\n\n{_prose_text()}", encoding="utf-8")
    with pytest.raises(VerseScreenError, match="mixed"):
        main(["verse", "screen", str(mixed_file), "--fail-on", "mixed"])
    assert loads_strict(capsys.readouterr().out)["summary"]["kinds"] == {"mixed": 1}

    flat_file = tmp_path / "flat.txt"
    flat_file.write_text(" ".join(_poem_aabb().split()), encoding="utf-8")
    with pytest.raises(VerseScreenError, match="undetermined"):
        main(["verse", "screen", str(flat_file), "--fail-on", "undetermined"])
    assert loads_strict(capsys.readouterr().out)["summary"]["kinds"] == {"undetermined": 1}


def test_screen_logs_a0_warning_and_rejects_bad_inputs_and_unsafe_out(
    tmp_path: pathlib.Path,
    caplog,
    capsys,
):
    flat_file = tmp_path / "flat.txt"
    flat_file.write_text(" ".join(_poem_aabb().split()), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="stylo.cli"):
        assert main(["verse", "screen", str(flat_file)]) == 0
    capsys.readouterr()
    assert any("A0_no_line_structure" in rec.message for rec in caplog.records)

    # --out в .txt или внутрь входного каталога отклоняется до записи
    with pytest.raises(VerseContractError, match=r"\.txt"):
        main(["verse", "screen", str(flat_file), "--out", str(tmp_path / "report.txt")])
    in_dir = tmp_path / "corpus"
    in_dir.mkdir()
    (in_dir / "doc.txt").write_text(_prose_text(), encoding="utf-8")
    with pytest.raises(VerseContractError, match="inside input path"):
        main(["verse", "screen", str(in_dir), "--out", str(in_dir / "report.json")])

    # Пустой путь, не-UTF-8, пустой файл, пустой каталог, симлинки, max_bytes
    with pytest.raises(VerseContractError, match="must not be empty"):
        main(["verse", "screen", ""])
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(VerseContractError, match="no .txt"):
        main(["verse", "screen", str(empty_dir)])
    real = tmp_path / "real.txt"
    real.write_text(_prose_text(), encoding="utf-8")
    link = tmp_path / "link.txt"
    os.symlink(real, link)
    with pytest.raises(VerseContractError, match="symlink"):
        main(["verse", "screen", str(link)])
    nested_dir = tmp_path / "dir_with_link"
    nested_dir.mkdir()
    os.symlink(real, nested_dir / "nested_link.txt")
    with pytest.raises(VerseContractError, match="symlink"):
        main(["verse", "screen", str(nested_dir)])
    bad_utf8 = tmp_path / "bad.txt"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(VerseContractError, match="not valid UTF-8"):
        main(["verse", "screen", str(bad_utf8)])
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(VerseContractError, match="empty"):
        main(["verse", "screen", str(empty)])
    with pytest.raises(VerseContractError, match="max_bytes"):
        read_text_strict(real, max_bytes=16)


def test_screen_out_equals_stdout_and_guard_excludes_near_duplicates(
    tmp_path: pathlib.Path,
    capsys,
):
    poem_file = tmp_path / "poem.txt"
    poem_file.write_text(_poem_aabb(), encoding="utf-8")
    out_file = tmp_path / "report.json"
    assert main(["verse", "screen", str(poem_file), "--out", str(out_file)]) == 0
    stdout_text = capsys.readouterr().out
    assert loads_strict(stdout_text) == loads_strict(out_file.read_text(encoding="utf-8"))

    # Панель содержит CRLF+BOM копию цели у poet_a и жёсткую ссылку у poet_b → обе исключаются!
    panel = tmp_path / "panel"
    (panel / "poet_a").mkdir(parents=True)
    (panel / "poet_b").mkdir(parents=True)
    crlf_bom = "\ufeff" + _poem_aabb().replace("\n", "\r\n")
    (panel / "poet_a" / "crlf_copy.txt").write_text(crlf_bom, encoding="utf-8")
    (panel / "poet_a" / "other.txt").write_text(_poem_aabb("!"), encoding="utf-8")
    os.link(poem_file, panel / "poet_b" / "hardlink.txt")
    (panel / "poet_b" / "other.txt").write_text(_poem_aabb("."), encoding="utf-8")

    out_guard = tmp_path / "guard.json"
    rc = main([
        "verse",
        "guard",
        "--target",
        str(poem_file),
        "--panel-root",
        str(panel),
        "--fail-on-abstain",
        "--out",
        str(out_guard),
    ])
    assert rc == 0
    raw_out = capsys.readouterr().out
    assert "поляной" not in raw_out.lower()
    data = loads_strict(raw_out)
    assert data == loads_strict(out_guard.read_text(encoding="utf-8"))
    assert data["schema_version"] == "stylo.verse.guard-report.v1"
    assert data["claim_status"] == "engineering"
    assert data["decision"] == "compatible"
    assert data["target_excluded_from_panel"] is True
    matches = {row["author"]: row["match"] for row in data["excluded_works"]}
    assert matches == {"poet_a": "normalized_sha256", "poet_b": "inode"}


def test_guard_cli_abstain_with_and_without_flag_and_min_candidates(
    tmp_path: pathlib.Path,
    capsys,
):
    panel = tmp_path / "panel"
    (panel / "poet_a").mkdir(parents=True)
    (panel / "poet_b").mkdir(parents=True)
    (panel / "poet_a" / "w1.txt").write_text(_poem_aabb("."), encoding="utf-8")
    (panel / "poet_b" / "w1.txt").write_text(_poem_abab(), encoding="utf-8")
    target = tmp_path / "target.txt"
    target.write_text(_poem_aabb(), encoding="utf-8")

    # Без --fail-on-abstain возвращается 0 при decision == abstain
    rc = main(["verse", "guard", "--target", str(target), "--panel-root", str(panel)])
    assert rc == 0
    data_no_fail = loads_strict(capsys.readouterr().out)
    assert data_no_fail["decision"] == "abstain"
    assert [r["code"] for r in data_no_fail["rules"]] == ["R1_form_coupled_to_single_candidate"]

    # С --min-candidates 1 → compatible
    rc_m1 = main([
        "verse",
        "guard",
        "--target",
        str(target),
        "--panel-root",
        str(panel),
        "--min-candidates",
        "1",
        "--fail-on-abstain",
    ])
    assert rc_m1 == 0
    assert loads_strict(capsys.readouterr().out)["decision"] == "compatible"

    # С --fail-on-abstain и --hypothesis → [R1, R1b] и VerseScreenError
    with pytest.raises(VerseScreenError, match="abstain"):
        main([
            "verse",
            "guard",
            "--target",
            str(target),
            "--panel-root",
            str(panel),
            "--hypothesis",
            "poet_a",
            "--hypothesis",
            "poet_b",
            "--fail-on-abstain",
        ])
    data = loads_strict(capsys.readouterr().out)
    assert [r["code"] for r in data["rules"]] == [
        "R1_form_coupled_to_single_candidate",
        "R1b_hypothesis_candidate_missing_target_form",
    ]


def test_guard_rejects_invalid_panel_layout_and_writes_nothing_without_out(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    target = tmp_path / "target.txt"
    target.write_text(_poem_aabb(), encoding="utf-8")

    bad_root = tmp_path / "bad_root"
    (bad_root / "poet_a").mkdir(parents=True)
    (bad_root / "poet_a" / "w1.txt").write_text(_poem_aabb("!"), encoding="utf-8")
    (bad_root / "stray.txt").write_text("stray", encoding="utf-8")
    with pytest.raises(VerseContractError, match="only author directories"):
        main(["verse", "guard", "--target", str(target), "--panel-root", str(bad_root)])

    bad_nested = tmp_path / "bad_nested"
    (bad_nested / "poet_a" / "nested").mkdir(parents=True)
    (bad_nested / "poet_a" / "w1.txt").write_text(_poem_aabb("!"), encoding="utf-8")
    with pytest.raises(VerseContractError, match="nested panel directories"):
        main(["verse", "guard", "--target", str(target), "--panel-root", str(bad_nested)])

    bad_payload = tmp_path / "bad_payload"
    (bad_payload / "poet_a").mkdir(parents=True)
    (bad_payload / "poet_a" / "notes.md").write_text("x", encoding="utf-8")
    with pytest.raises(VerseContractError, match="unexpected panel payload"):
        main(["verse", "guard", "--target", str(target), "--panel-root", str(bad_payload)])

    single_work = tmp_path / "single_work"
    (single_work / "poet_a").mkdir(parents=True)
    (single_work / "poet_b").mkdir(parents=True)
    (single_work / "poet_a" / "same.txt").write_text(_poem_aabb(), encoding="utf-8")
    (single_work / "poet_b" / "other.txt").write_text(_poem_aabb("!"), encoding="utf-8")
    with pytest.raises(VerseContractError, match="no remaining works"):
        main(["verse", "guard", "--target", str(target), "--panel-root", str(single_work)])

    # Проверка «ничего не пишет без --out» по всему tmp_path и в cwd
    clean_panel = tmp_path / "clean_panel"
    (clean_panel / "poet_a").mkdir(parents=True)
    (clean_panel / "poet_b").mkdir(parents=True)
    (clean_panel / "poet_a" / "w1.txt").write_text(_prose_text() + "\n\nПервое письмо.", encoding="utf-8")
    (clean_panel / "poet_b" / "w1.txt").write_text(_prose_text() + "\n\nВторое письмо.", encoding="utf-8")
    sample = tmp_path / "sample.txt"
    sample.write_text(_prose_text(), encoding="utf-8")
    work_dir = tmp_path / "cwd"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)

    before_all = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert main(["verse", "screen", str(sample)]) == 0
    assert main(["verse", "guard", "--target", str(sample), "--panel-root", str(clean_panel)]) == 0
    capsys.readouterr()
    after_all = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert before_all == after_all
