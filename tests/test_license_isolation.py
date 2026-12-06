"""RFC 0100 NEG-0100-01 license isolation gate: zero GPL/copyleft mesh libraries in synapse."""

from __future__ import annotations

import ast
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BANNED_MODULES = frozenset(
    {
        "pymeshlab",
        "meshlab",
        "vcglib",
        "cgal",
        "pymesh",
        "gpl",
    }
)
_BANNED_REQ_PATTERN = re.compile(r"\b(pymeshlab|meshlab|vcglib|cgal|pymesh)\b", re.IGNORECASE)


def test_pyproject_and_requirements_exclude_banned_gpl_libs() -> None:
    manifest_files = [
        _REPO_ROOT / "pyproject.toml",
        *_REPO_ROOT.glob("requirements*.txt"),
    ]
    checked = 0
    for path in manifest_files:
        if not path.is_file():
            continue
        checked += 1
        text = path.read_text(encoding="utf-8")
        matches = _BANNED_REQ_PATTERN.findall(text)
        assert not matches, f"NEG-0100-01 license violation in {path.name}: {matches}"
    assert checked >= 1, "Expected at least pyproject.toml to be scanned"


def test_python_sources_do_not_import_banned_gpl_mesh_libs() -> None:
    src_root = _REPO_ROOT / "python"
    assert src_root.is_dir()
    violations: list[str] = []
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0].lower()
                    if top in _BANNED_MODULES:
                        violations.append(
                            f"{py_file.relative_to(_REPO_ROOT)}:{node.lineno} import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0].lower()
                if top in _BANNED_MODULES:
                    violations.append(
                        f"{py_file.relative_to(_REPO_ROOT)}:{node.lineno} from {node.module}"
                    )
    assert not violations, f"NEG-0100-01 banned GPL imports found: {violations}"
