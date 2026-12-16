"""ARCH-06 / PLAN-0271 (PR-271-07) Python Native-Only & PyPI lockstep boundary tests for synapse.

Enforces:
  - NEG-271-03: Zero forbidden pure-Python 3D/rendering/physics engine replacements
    (`pyrender`, `moderngl`, `vispy`, `pygame`, `panda3d`, `ursina`, `pybullet`,
    `pymunk`, `pythreejs`) in `pyproject.toml`, and private PyPI mirror
    `pypi.dervgen.com` configured under `[tool.uv]`.
  - NEG-271-01: Zero `file://` or relative local path overrides in `pyproject.toml`,
    and `aether-py` lockstep constraint aligned with `schemas/ecosystem_versions.v1.json`.

Pure Python 3.12 stdlib (`R-PY-02`).
"""

from __future__ import annotations

import re
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PURE_PYTHON_PACKAGES = frozenset(
    {
        "pyrender",
        "moderngl",
        "vispy",
        "pygame",
        "panda3d",
        "ursina",
        "pybullet",
        "pymunk",
        "pythreejs",
    }
)

_PEP503_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_LOCAL_SPEC_RE = re.compile(r"(?:file://|@\s*(?:\.\.?/|/))", re.IGNORECASE)
_AETHER_PY_VER_RE = re.compile(r"aether[-_]py(?:\[[^\]]+\])?\s*[=<>~!]+\s*(\d+)\.(\d+)\.(\d+)")


def _normalize_pep503(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _collect_dependency_specs(data: dict[str, object]) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []
    build_sys = data.get("build-system")
    if isinstance(build_sys, dict):
        requires = build_sys.get("requires")
        if isinstance(requires, list):
            for spec in requires:
                if isinstance(spec, str):
                    specs.append(("build-system.requires", spec))

    project = data.get("project")
    if isinstance(project, dict):
        deps = project.get("dependencies")
        if isinstance(deps, list):
            for spec in deps:
                if isinstance(spec, str):
                    specs.append(("project.dependencies", spec))

        opt_deps = project.get("optional-dependencies")
        if isinstance(opt_deps, dict):
            for group, group_specs in opt_deps.items():
                if isinstance(group_specs, list):
                    for spec in group_specs:
                        if isinstance(spec, str):
                            specs.append((f"project.optional-dependencies.{group}", spec))

    dep_groups = data.get("dependency-groups")
    if isinstance(dep_groups, dict):
        for group, group_specs in dep_groups.items():
            if isinstance(group_specs, list):
                for spec in group_specs:
                    if isinstance(spec, str):
                        specs.append((f"dependency-groups.{group}", spec))

    return specs


def _check_uv_sources(data: dict[str, object], pyproject_path: Path) -> list[str]:
    violations: list[str] = []
    tool = data.get("tool")
    if not isinstance(tool, dict):
        return violations
    uv = tool.get("uv")
    if not isinstance(uv, dict):
        return violations
    sources = uv.get("sources")
    if not isinstance(sources, dict):
        return violations

    for pkg_name, entry in sorted(sources.items()):
        entries = entry if isinstance(entry, list) else [entry]
        for item in entries:
            if not isinstance(item, dict):
                continue
            raw_path = item.get("path")
            if isinstance(raw_path, str):
                violations.append(
                    f"[NEG-271-01][FORBIDDEN_LOCAL_OVERRIDE] {pyproject_path.name} "
                    f"[tool.uv.sources.{pkg_name}] declares local path override '{raw_path}'"
                )
            raw_url = item.get("url")
            if isinstance(raw_url, str) and raw_url.lower().startswith("file://"):
                violations.append(
                    f"[NEG-271-01][FORBIDDEN_LOCAL_OVERRIDE] {pyproject_path.name} "
                    f"[tool.uv.sources.{pkg_name}] declares file:// override '{raw_url}'"
                )
    return violations


def check_pyproject_native_boundary(
    pyproject_path: Path, *, require_dervgen_pypi_mirror: bool = True
) -> list[str]:
    """Validate pyproject.toml against Python Native-Only and local-override bans."""
    if not pyproject_path.is_file():
        return [f"[NEG-271-03] Missing pyproject.toml at {pyproject_path}"]

    raw_text = pyproject_path.read_text(encoding="utf-8")
    try:
        data = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        return [f"[NEG-271-03] Invalid TOML in {pyproject_path}: {exc}"]

    violations: list[str] = []

    for section, spec in _collect_dependency_specs(data):
        if _LOCAL_SPEC_RE.search(spec):
            violations.append(
                f"[NEG-271-01][FORBIDDEN_LOCAL_OVERRIDE] {pyproject_path.name} ({section}) "
                f"declares local path or file:// override '{spec}'"
            )
        match = _PEP503_NAME_RE.match(spec)
        if match is None:
            continue
        pkg = _normalize_pep503(match.group(1))
        if pkg in FORBIDDEN_PURE_PYTHON_PACKAGES:
            violations.append(
                f"[NEG-271-03][PYTHON_NATIVE_ALLOWLIST_VIOLATION] {pyproject_path.name} "
                f"({section}) declares forbidden pure-Python engine replacement '{pkg}'"
            )

    violations.extend(_check_uv_sources(data, pyproject_path))

    for lineno, line in enumerate(raw_text.splitlines(), start=1):
        code_part = line.split("#", 1)[0]
        if "file://" in code_part.lower():
            msg = (
                f"[NEG-271-01][FORBIDDEN_LOCAL_OVERRIDE] {pyproject_path.name}:{lineno} "
                "contains forbidden file:// URI override"
            )
            if not any("FORBIDDEN_LOCAL_OVERRIDE" in v and "file://" in v for v in violations):
                violations.append(msg)

    if require_dervgen_pypi_mirror and "pypi.dervgen.com" not in raw_text:
        violations.append(
            f"[NEG-271-03][PYTHON_NATIVE_ALLOWLIST_VIOLATION] {pyproject_path.name} "
            "is missing private PyPI mirror 'pypi.dervgen.com'"
        )

    return violations


def check_aether_py_min_version(
    pyproject_path: Path, min_version: tuple[int, int, int] = (0, 29, 0)
) -> list[str]:
    """Verify aether-py constraint is aligned with >= min_version."""
    if not pyproject_path.is_file():
        return [f"[NEG-271-01] Missing pyproject.toml at {pyproject_path}"]
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    found = False
    violations: list[str] = []
    for section, spec in _collect_dependency_specs(data):
        match = _AETHER_PY_VER_RE.search(spec)
        if match is None:
            continue
        found = True
        parsed = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if parsed < min_version:
            violations.append(
                f"[NEG-271-01][FOUR_LANG_LOCKSTEP_DRIFT] {pyproject_path.name} ({section}) "
                f"pins aether-py to {parsed} below {min_version}"
            )
    if not found:
        violations.append(
            f"[NEG-271-01][FOUR_LANG_LOCKSTEP_DRIFT] {pyproject_path.name} "
            "does not declare an aether-py version constraint"
        )
    return violations


class TestSynapsePythonNativeBoundary(unittest.TestCase):
    """Enforces PLAN-0271 ARCH-06 Python Native-Only and lockstep boundaries on synapse."""

    def test_root_pyproject_has_zero_forbidden_packages_and_local_overrides(self) -> None:
        violations = check_pyproject_native_boundary(
            REPO_ROOT / "pyproject.toml", require_dervgen_pypi_mirror=True
        )
        assert violations == [], f"Unexpected root pyproject violations: {violations}"

    def test_serving_pyproject_has_zero_forbidden_packages_and_local_overrides(self) -> None:
        serving_pyproject = REPO_ROOT / "python" / "pyproject.toml"
        if serving_pyproject.is_file():
            violations = check_pyproject_native_boundary(
                serving_pyproject, require_dervgen_pypi_mirror=False
            )
            assert violations == [], f"Unexpected serving pyproject violations: {violations}"

    def test_aether_py_lockstep_constraint(self) -> None:
        violations = check_aether_py_min_version(REPO_ROOT / "pyproject.toml", (0, 29, 0))
        assert violations == [], f"Unexpected aether-py lockstep violations: {violations}"

    def test_negative_forbidden_pure_python_packages_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pyproj = Path(tmp) / "pyproject.toml"
            pyproj.write_text(
                "\n".join(
                    [
                        "[project]",
                        'name = "synapse"',
                        'version = "9.0.2"',
                        'dependencies = ["pyrender>=0.1.45", "moderngl>=5.10.0"]',
                        "",
                        "[project.optional-dependencies]",
                        'bad = ["vispy>=0.14", "pygame>=2.5", "panda3d>=1.10", '
                        '"ursina>=7.0", "pybullet>=3.2", "pymunk>=6.0", "pythreejs>=2.4"]',
                        "",
                        "[tool.uv]",
                        'extra-index-url = ["https://pypi.dervgen.com/simple/"]',
                    ]
                ),
                encoding="utf-8",
            )
            violations = check_pyproject_native_boundary(pyproj)
            for pkg in sorted(FORBIDDEN_PURE_PYTHON_PACKAGES):
                assert any(
                    "PYTHON_NATIVE_ALLOWLIST_VIOLATION" in v and f"'{pkg}'" in v for v in violations
                ), f"Expected forbidden package '{pkg}' to be rejected; got: {violations}"

    def test_negative_local_path_and_file_uri_overrides_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pyproj = Path(tmp) / "pyproject.toml"
            pyproj.write_text(
                "\n".join(
                    [
                        "[project]",
                        'name = "synapse"',
                        'version = "9.0.2"',
                        'dependencies = ["aether-py @ file:///tmp/aether"]',
                        "",
                        "[tool.uv]",
                        'extra-index-url = ["https://pypi.dervgen.com/simple/"]',
                        "",
                        "[tool.uv.sources]",
                        'dervgen-wgp = { path = "../wgp" }',
                    ]
                ),
                encoding="utf-8",
            )
            violations = check_pyproject_native_boundary(pyproj)
            assert any("FORBIDDEN_LOCAL_OVERRIDE" in v and "file://" in v for v in violations), (
                f"Expected file:// override violation; got: {violations}"
            )
            assert any("FORBIDDEN_LOCAL_OVERRIDE" in v and "../wgp" in v for v in violations), (
                f"Expected relative local path override violation; got: {violations}"
            )

    def test_negative_missing_pypi_mirror_and_stale_aether_py_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pyproj = Path(tmp) / "pyproject.toml"
            pyproj.write_text(
                "\n".join(
                    [
                        "[project]",
                        'name = "synapse"',
                        'version = "9.0.2"',
                        'dependencies = ["aether-py>=0.23.1"]',
                    ]
                ),
                encoding="utf-8",
            )
            mirror_v = check_pyproject_native_boundary(pyproj, require_dervgen_pypi_mirror=True)
            assert any(
                "PYTHON_NATIVE_ALLOWLIST_VIOLATION" in v and "pypi.dervgen.com" in v
                for v in mirror_v
            )
            ver_v = check_aether_py_min_version(pyproj, (0, 29, 0))
            assert any("FOUR_LANG_LOCKSTEP_DRIFT" in v for v in ver_v)


if __name__ == "__main__":
    unittest.main()
