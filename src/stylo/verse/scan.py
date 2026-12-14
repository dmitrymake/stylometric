"""Файловый и каталожный обход для проверки стиха и охранника формы.

Все файлы читаются строго через ``stylo._io.read_regular`` (отклоняются
символические ссылки в конечном компоненте пути и спецфайлы, размер файла
ограничен ``MAX_INPUT_BYTES``). Отчёты содержат только пути, SHA-256, метки и
числа; исходный текст в них не включается. Отчёты по приватным корпусам
предназначены для локального хранения в ``local/``.
"""
from __future__ import annotations

import collections
import hashlib
import os
import pathlib
import sys
import unicodedata
from typing import Sequence

from .._io import is_link, read_regular
from ..claims import ClaimStatus
from .errors import VerseContractError
from .guard import GUARD_FORM_SCOPE, assess_form_coverage
from .layout import GUARD_SCHEMA, SCREEN_SCHEMA, VERSE_CONTRACT, line_records
from .screen import TextScreen, screen_text

MAX_INPUT_BYTES = 64 * 1024 * 1024

SCREEN_LIMITATIONS = (
    "Скрининг выполняется без словаря ударений: метр, стопность и чередование клаузул не определяются.",
    "Прокси-схема рифмовки опирается на графическое совпадение окончаний и чувствительна к неточной рифме и повторяющимся флексиям.",
    "Отчёт относится к уровню engineering и не является свидетельством авторства.",
)

GUARD_LIMITATIONS = (
    GUARD_FORM_SCOPE,
    "Отчёт охранника относится к уровню engineering и проверяет только покрытие прокси-формы в панели, а не жанровую инвариантность или авторство.",
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _normalized_content_sha256(text: str) -> str:
    lines = [rec.text for rec in line_records(text) if not rec.blank]
    return _sha256_bytes("\n".join(lines).encode("utf-8"))


def _validate_path_utf8(path: pathlib.Path) -> str:
    posix = path.as_posix()
    try:
        posix.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise VerseContractError(
            f"path contains non-UTF-8 filename bytes: {os.fsencode(path)!r}"
        ) from exc
    return posix


def _require_path_arg(raw: object) -> pathlib.Path:
    if not isinstance(raw, (str, pathlib.Path)):
        raise VerseContractError(f"path must be str or Path, got {type(raw).__name__}")
    text_path = str(raw)
    if not text_path or not text_path.strip():
        raise VerseContractError("input path must not be empty")
    path = pathlib.Path(raw)
    _validate_path_utf8(path)
    return path


def _safe_is_link(path: pathlib.Path) -> bool:
    try:
        return is_link(path)
    except OSError as exc:
        raise VerseContractError(f"cannot stat path {path}: {exc}") from exc


def _file_identity(path: pathlib.Path) -> tuple[int, int]:
    try:
        st = path.lstat()
    except OSError as exc:
        raise VerseContractError(f"cannot stat path {path}: {exc}") from exc
    return (st.st_dev, st.st_ino)


def read_text_strict(
    path: str | pathlib.Path,
    *,
    max_bytes: int = MAX_INPUT_BYTES,
) -> tuple[bytes, str]:
    """Читает один обычный не-ссылочный UTF-8 файл (до ``max_bytes``) и отклоняет пустой ввод."""
    target = _require_path_arg(path)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise VerseContractError(f"max_bytes must be a positive integer, got {max_bytes!r}")
    if _safe_is_link(target):
        raise VerseContractError(f"symlinked input file rejected: {target}")
    try:
        st = target.lstat()
    except OSError as exc:
        raise VerseContractError(f"cannot stat input file {target}: {exc}") from exc
    if st.st_size > max_bytes:
        raise VerseContractError(
            f"input file exceeds max_bytes ({st.st_size} > {max_bytes}): {target}"
        )
    try:
        payload = read_regular(target, label="verse input")
    except (OSError, ValueError) as exc:
        raise VerseContractError(f"cannot read regular input file {target}: {exc}") from exc
    if len(payload) > max_bytes:
        raise VerseContractError(
            f"input payload exceeds max_bytes ({len(payload)} > {max_bytes}): {target}"
        )
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerseContractError(f"input file is not valid UTF-8: {target}: {exc}") from exc
    if not text.strip():
        raise VerseContractError(f"input file is empty: {target}")
    return payload, text


def iter_text_files(
    paths: Sequence[str | pathlib.Path],
) -> tuple[tuple[pathlib.Path, ...], int]:
    """Собирает *.txt по списку файлов/каталогов в детерминированном порядке.

    Символические ссылки отклоняются, повторные указания на тот же файл или
    каталог дедуплицируются по ``(st_dev, st_ino)``. Возвращает кортеж путей и
    число уникальных пропущенных не-``.txt`` файлов внутри каталогов.
    """
    if isinstance(paths, (str, bytes, pathlib.Path)) or not paths:
        raise VerseContractError("at least one input path is required")
    collected: list[pathlib.Path] = []
    seen_files: set[tuple[int, int]] = set()
    seen_dirs: set[tuple[int, int]] = set()
    seen_ignored: set[tuple[int, int]] = set()

    def _add_file(fp: pathlib.Path) -> None:
        ident = _file_identity(fp)
        if ident not in seen_files:
            seen_files.add(ident)
            collected.append(fp)

    for raw in paths:
        entry = _require_path_arg(raw)
        if _safe_is_link(entry):
            raise VerseContractError(f"symlinked input path rejected: {entry}")
        try:
            exists = entry.exists()
            is_file = entry.is_file()
            is_dir = entry.is_dir()
        except OSError as exc:
            raise VerseContractError(f"cannot access input path {entry}: {exc}") from exc
        if not exists:
            raise VerseContractError(f"input path does not exist: {entry}")
        if is_file:
            _add_file(entry)
            continue
        if not is_dir:
            raise VerseContractError(f"input path is neither file nor directory: {entry}")

        stack = [entry]
        while stack:
            current = stack.pop()
            dir_ident = _file_identity(current)
            if dir_ident in seen_dirs:
                continue
            seen_dirs.add(dir_ident)
            try:
                children = sorted(current.iterdir(), key=lambda p: p.name)
            except OSError as exc:
                raise VerseContractError(f"cannot list directory {current}: {exc}") from exc
            subdirs: list[pathlib.Path] = []
            for child in children:
                _validate_path_utf8(child)
                if _safe_is_link(child):
                    raise VerseContractError(f"symlinked entry rejected: {child}")
                try:
                    c_dir = child.is_dir()
                    c_file = child.is_file()
                except OSError as exc:
                    raise VerseContractError(f"cannot inspect entry {child}: {exc}") from exc
                if c_dir:
                    subdirs.append(child)
                elif c_file:
                    if child.suffix.lower() == ".txt":
                        _add_file(child)
                    else:
                        seen_ignored.add(_file_identity(child))
                else:
                    raise VerseContractError(f"unsupported special file rejected: {child}")
            stack.extend(reversed(subdirs))

    if not collected:
        raise VerseContractError("no .txt input files found")
    return tuple(collected), len(seen_ignored)


def engine_identity() -> dict:
    """Возвращает идентификатор контракта, SHA-256 модулей и версии Python/Unicode."""
    pkg_dir = pathlib.Path(__file__).resolve().parent
    files = sorted(p for p in pkg_dir.glob("*.py") if p.is_file())
    if not files:
        raise VerseContractError("cannot attest empty stylo.verse package")
    if any(_safe_is_link(p) for p in files):
        raise VerseContractError("symlinked .py in stylo.verse package rejected")
    digest = hashlib.sha256()
    for fp in files:
        digest.update(f"{fp.name}\x00".encode("utf-8"))
        digest.update(_sha256_bytes(fp.read_bytes()).encode("ascii"))
        digest.update(b"\n")
    return {
        "contract": VERSE_CONTRACT,
        "source_sha256": digest.hexdigest(),
        "python_version": ".".join(str(part) for part in sys.version_info[:3]),
        "unicode_version": unicodedata.unidata_version,
    }


def _collect_panel_root(
    panel_root: pathlib.Path,
) -> dict[str, list[pathlib.Path]]:
    """Строго обходит панель вида ``<panel_root>/<author>/*.txt``."""
    if _safe_is_link(panel_root):
        raise VerseContractError(f"symlinked panel root rejected: {panel_root}")
    try:
        is_dir = panel_root.is_dir()
    except OSError as exc:
        raise VerseContractError(f"cannot access panel root {panel_root}: {exc}") from exc
    if not is_dir:
        raise VerseContractError(
            f"panel root must be a regular non-symlink directory: {panel_root}"
        )
    by_author: dict[str, list[pathlib.Path]] = {}
    try:
        author_entries = sorted(panel_root.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        raise VerseContractError(f"cannot list panel root {panel_root}: {exc}") from exc

    for author_dir in author_entries:
        _validate_path_utf8(author_dir)
        if _safe_is_link(author_dir):
            raise VerseContractError(f"symlinked panel entry rejected: {author_dir}")
        try:
            a_is_dir = author_dir.is_dir()
        except OSError as exc:
            raise VerseContractError(f"cannot inspect panel entry {author_dir}: {exc}") from exc
        if not a_is_dir:
            raise VerseContractError(
                f"panel root may contain only author directories: {author_dir}"
            )
        author_key = unicodedata.normalize("NFC", author_dir.name)
        if author_key in by_author:
            raise VerseContractError(
                f"duplicate author directory after NFC normalization: {author_key!r}"
            )
        works: list[pathlib.Path] = []
        try:
            candidates = sorted(author_dir.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            raise VerseContractError(f"cannot list author directory {author_dir}: {exc}") from exc
        for candidate in candidates:
            _validate_path_utf8(candidate)
            if _safe_is_link(candidate):
                raise VerseContractError(f"symlinked panel input rejected: {candidate}")
            try:
                c_dir = candidate.is_dir()
                c_file = candidate.is_file()
            except OSError as exc:
                raise VerseContractError(f"cannot inspect panel input {candidate}: {exc}") from exc
            if c_dir:
                raise VerseContractError(
                    "nested panel directories are unsupported; expected "
                    f"author/*.txt: {candidate}"
                )
            if not c_file or candidate.suffix.lower() != ".txt":
                raise VerseContractError(
                    f"unexpected panel payload outside author/*.txt: {candidate}"
                )
            works.append(candidate)
        if not works:
            raise VerseContractError(f"panel author {author_key!r} has no .txt works")
        by_author[author_key] = works
    if not by_author:
        raise VerseContractError(f"panel root contains no author directories: {panel_root}")
    return by_author


def screen_paths(
    paths: Sequence[str | pathlib.Path],
    *,
    max_bytes: int = MAX_INPUT_BYTES,
) -> dict:
    """Выполняет проверку на стих по списку файлов или каталогов и возвращает отчёт."""
    files, ignored_non_txt = iter_text_files(paths)
    rows: list[dict] = []
    kind_counts: collections.Counter[str] = collections.Counter()
    for fp in files:
        payload, text = read_text_strict(fp, max_bytes=max_bytes)
        result = screen_text(text)
        kind_counts[result.kind] += 1
        rows.append({
            "path": fp.as_posix(),
            "sha256": _sha256_bytes(payload),
            "screen": result.to_dict(),
        })
    return {
        "schema_version": SCREEN_SCHEMA,
        "claim_status": ClaimStatus.ENGINEERING.value,
        "limitations": list(SCREEN_LIMITATIONS),
        "engine": engine_identity(),
        "files": rows,
        "summary": {
            "n_files": len(rows),
            "kinds": dict(sorted(kind_counts.items())),
            "ignored_non_txt": ignored_non_txt,
        },
    }


def guard_paths(
    target: str | pathlib.Path,
    panel_root: str | pathlib.Path,
    *,
    hypothesis: Sequence[str] = (),
    min_candidates: int = 2,
    max_bytes: int = MAX_INPUT_BYTES,
) -> dict:
    """Проверяет покрытие формы файла цели по каталогу панели ``<root>/<author>/*.txt``.

    Файл цели, жёсткая ссылка на него, побайтная копия или нормализованная копия
    (отличающаяся CRLF/LF, BOM, пробелами, знаками ударения или дореформенными
    буквами) внутри панели автоматически исключаются и перечисляются в
    ``excluded_works``.
    """
    if isinstance(min_candidates, bool) or not isinstance(min_candidates, int) or min_candidates < 1:
        raise VerseContractError(
            f"min_candidates must be an integer >= 1, got {min_candidates!r}"
        )
    if isinstance(hypothesis, (str, bytes)):
        raise VerseContractError("hypothesis must be a sequence of author keys, not a string")

    target_path = _require_path_arg(target)
    panel_dir = _require_path_arg(panel_root)
    target_payload, target_text = read_text_strict(target_path, max_bytes=max_bytes)
    target_sha256 = _sha256_bytes(target_payload)
    target_norm_sha256 = _normalized_content_sha256(target_text)
    target_ident = _file_identity(target_path)
    target_resolved = target_path.resolve()
    target_screen = screen_text(target_text)

    raw_panel = _collect_panel_root(panel_dir)
    panel_screens: dict[str, list[TextScreen]] = {}
    excluded_works: list[dict] = []

    for author, work_paths in raw_panel.items():
        author_screens: list[TextScreen] = []
        for wp in work_paths:
            match_reason: str | None = None
            if wp.resolve() == target_resolved:
                match_reason = "path"
            elif _file_identity(wp) == target_ident:
                match_reason = "inode"
            else:
                payload, text = read_text_strict(wp, max_bytes=max_bytes)
                if _sha256_bytes(payload) == target_sha256:
                    match_reason = "sha256"
                elif _normalized_content_sha256(text) == target_norm_sha256:
                    match_reason = "normalized_sha256"
                else:
                    author_screens.append(screen_text(text))
            if match_reason is not None:
                excluded_works.append({
                    "author": author,
                    "path": wp.as_posix(),
                    "match": match_reason,
                })
        if not author_screens:
            raise VerseContractError(
                f"panel author {author!r} has no remaining works after excluding target"
            )
        panel_screens[author] = author_screens

    report = assess_form_coverage(
        target_screen,
        panel_screens,
        hypothesis=hypothesis,
        min_candidates=min_candidates,
    )
    return {
        "schema_version": GUARD_SCHEMA,
        "claim_status": ClaimStatus.ENGINEERING.value,
        "limitations": list(GUARD_LIMITATIONS),
        "engine": engine_identity(),
        "decision": report.decision,
        "rules": [rule.to_dict() for rule in report.rules],
        "label_definition": "kind:rhyme_scheme_proxy",
        "target": {
            "path": target_path.as_posix(),
            "sha256": target_sha256,
            "label": report.target_label,
            "screen": target_screen.to_dict(),
        },
        "target_excluded_from_panel": bool(excluded_works),
        "excluded_works": excluded_works,
        "panel": {
            author: {
                "n_works": len(panel_screens[author]),
                "labels": dict(sorted(report.panel_labels[author].items())),
                "a0_no_line_structure_count": sum(
                    1 for scr in panel_screens[author] if "A0_no_line_structure" in scr.reasons
                ),
            }
            for author in sorted(panel_screens)
        },
        "hypothesis": list(report.hypothesis),
        "min_candidates": report.min_candidates,
    }
