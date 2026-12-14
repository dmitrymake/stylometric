"""Тесты изоляции импортов и инвариантов графа зависимостей `stylo.verse`."""
from __future__ import annotations

import ast
import importlib
import os
import pathlib
import pkgutil
import subprocess
import sys

import stylo.verse as verse_pkg
from stylo.verse.layout import _PREREFORM_TABLE


def test_import_stylo_verse_is_strictly_stdlib_only():
    """Подпроцесс `python -S`: импорт `stylo.verse` тянет только stdlib и собственные подмодули."""
    repo_src = pathlib.Path(verse_pkg.__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_src)
    code = (
        "import json, sys, stylo.verse; "
        "allowed = set(sys.stdlib_module_names) | {'stylo', '__main__', '_frozen_importlib', '_frozen_importlib_external', 'builtins'}; "
        "extra = sorted({m.split('.')[0] for m in sys.modules} - allowed); "
        "print(json.dumps(extra))"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.stdout.strip() == "[]"
    # Не импортирует stylo.pipeline.*
    proc2 = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import json, sys, stylo.verse; print(json.dumps([m for m in sys.modules if m.startswith('stylo.pipeline')]))",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc2.stdout.strip() == "[]"


def test_every_verse_module_imports_without_extras():
    names = [
        mod.name
        for mod in pkgutil.walk_packages(verse_pkg.__path__, prefix=f"{verse_pkg.__name__}.")
    ]
    assert len(names) == 6
    for name in names:
        module = importlib.import_module(name)
        assert getattr(module, "__name__", None) == name


def test_no_core_bound_module_imports_stylo_verse():
    """Ни один привязанный вычислительный модуль вне cli/report/release/verse не импортирует verse."""
    stylo_root = pathlib.Path(verse_pkg.__file__).resolve().parents[1]
    offenders: list[str] = []
    for fp in sorted(stylo_root.rglob("*.py")):
        rel = fp.relative_to(stylo_root)
        if rel.as_posix() == "cli.py" or rel.parts[0] in {"verse", "report", "release"}:
            continue
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "verse" in alias.name.split("."):
                        offenders.append(rel.as_posix())
            elif isinstance(node, ast.ImportFrom):
                mod_parts = (node.module or "").split(".")
                if "verse" in mod_parts or any(a.name == "verse" for a in node.names):
                    offenders.append(rel.as_posix())
    assert offenders == []


def test_prereform_table_matches_prose_cleaner():
    """Таблица дореформенной орфографии в layout.py совпадает с таблицей в pipeline/clean.py."""
    clean_path = pathlib.Path(verse_pkg.__file__).resolve().parents[1] / "pipeline" / "clean.py"
    tree = ast.parse(clean_path.read_text(encoding="utf-8"), filename=str(clean_path))
    clean_map: dict[str, str] | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "_PREREFORM":
                    call = node.value
                    assert isinstance(call, ast.Call) and len(call.args) == 1
                    clean_map = ast.literal_eval(call.args[0])
    assert clean_map is not None
    assert str.maketrans(clean_map) == _PREREFORM_TABLE
