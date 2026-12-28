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

import ast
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

RETIRED_RFC0168_PYPI_PACKAGES = frozenset(
    {
        "dervgen-wgp",
        "fulgur",
        "caelum-core",
    }
)

RETIRED_RFC0168_EXTRAS = frozenset(
    {
        "wgp",
        "fulgur",
    }
)

SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv", "build", "dist"})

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


def _has_private_pypi_mirror(data: dict[str, object], host: str = "pypi.dervgen.com") -> bool:
    host_l = host.lower()
    tool = data.get("tool")
    if not isinstance(tool, dict):
        return False
    uv = tool.get("uv")
    if isinstance(uv, dict):
        for key in ("index-url", "default-index"):
            val = uv.get(key)
            if isinstance(val, str) and host_l in val.lower():
                return True
        extra = uv.get("extra-index-url")
        if isinstance(extra, list) and any(
            isinstance(u, str) and host_l in u.lower() for u in extra
        ):
            return True
        indexes = uv.get("index")
        if isinstance(indexes, list):
            for idx in indexes:
                if (
                    isinstance(idx, dict)
                    and isinstance(idx.get("url"), str)
                    and host_l in idx["url"].lower()
                ):
                    return True
    return False


def _extract_imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    importlib_aliases = {"importlib"}
    import_module_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0].lower()
                roots.add(top)
                if alias.name == "importlib":
                    importlib_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0].lower()
            roots.add(top)
            if node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        import_module_aliases.add(alias.asname or alias.name)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_dyn = (
            isinstance(func, ast.Name)
            and (func.id == "__import__" or func.id in import_module_aliases)
        ) or (
            isinstance(func, ast.Attribute)
            and func.attr == "import_module"
            and isinstance(func.value, ast.Name)
            and func.value.id in importlib_aliases
        )
        if (
            is_dyn
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            roots.add(node.args[0].value.split(".", 1)[0].lower())
    return roots


def check_python_source_imports(
    repo_root: Path, dirs: tuple[str, ...] = ("python", "scripts", "tools")
) -> tuple[list[str], int]:
    """Scan Python source trees for forbidden pure-Python 3D/render/physics imports."""
    violations: list[str] = []
    checked = 0
    for dname in dirs:
        sub = repo_root / dname
        if not sub.is_dir():
            continue
        for py_file in sorted(sub.rglob("*.py")):
            if any(part in SKIP_DIRS for part in py_file.relative_to(repo_root).parts):
                continue
            checked += 1
            rel = py_file.relative_to(repo_root).as_posix()
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            except SyntaxError as exc:
                violations.append(
                    f"[NEG-271-03][PYTHON_NATIVE_PARSE_ERROR] Failed to parse {rel}: {exc}"
                )
                continue
            for pkg in sorted(_extract_imported_roots(tree) & FORBIDDEN_PURE_PYTHON_PACKAGES):
                violations.append(
                    f"[NEG-271-03][PYTHON_NATIVE_ALLOWLIST_VIOLATION] {rel} imports "
                    f"forbidden pure-Python engine replacement '{pkg}'"
                )
    return violations, checked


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

    if require_dervgen_pypi_mirror and not _has_private_pypi_mirror(data, "pypi.dervgen.com"):
        violations.append(
            f"[NEG-271-03][PYTHON_NATIVE_ALLOWLIST_VIOLATION] {pyproject_path.name} "
            "is missing configured private PyPI mirror 'pypi.dervgen.com' in [tool.uv]"
        )

    return violations


def check_no_retired_rfc0168_pypi_extras(pyproject_path: Path) -> list[str]:
    """Ensure retired RFC 0168 PyPI wrappers (dervgen-wgp, fulgur, caelum-core) are absent."""
    if not pyproject_path.is_file():
        return [f"[RFC-0168] Missing pyproject.toml at {pyproject_path}"]
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    violations: list[str] = []

    project = data.get("project")
    if isinstance(project, dict):
        opt_deps = project.get("optional-dependencies")
        if isinstance(opt_deps, dict):
            for group in sorted(opt_deps):
                if _normalize_pep503(group) in RETIRED_RFC0168_EXTRAS:
                    violations.append(
                        f"[RFC-0168][RETIRED_PYPI_EXTRA] {pyproject_path.name} "
                        f"declares retired optional-dependencies group '{group}'"
                    )

    for section, spec in _collect_dependency_specs(data):
        match = _PEP503_NAME_RE.match(spec)
        if match is None:
            continue
        pkg = _normalize_pep503(match.group(1))
        if pkg in RETIRED_RFC0168_PYPI_PACKAGES:
            violations.append(
                f"[RFC-0168][RETIRED_PYPI_WRAPPER] {pyproject_path.name} ({section}) "
                f"declares retired PyPI wrapper '{pkg}' ('{spec}')"
            )
        if pkg == "synapse" and "[" in spec and "]" in spec:
            extras_raw = spec.split("[", 1)[1].split("]", 1)[0]
            for extra_item in extras_raw.split(","):
                norm_extra = _normalize_pep503(extra_item.strip())
                if norm_extra in RETIRED_RFC0168_EXTRAS:
                    violations.append(
                        f"[RFC-0168][RETIRED_PYPI_EXTRA] {pyproject_path.name} ({section}) "
                        f"references retired extra '{norm_extra}' in '{spec}'"
                    )

    tool = data.get("tool")
    if isinstance(tool, dict):
        uv = tool.get("uv")
        if isinstance(uv, dict) and isinstance(uv.get("sources"), dict):
            for pkg_name in sorted(uv["sources"]):
                if _normalize_pep503(pkg_name) in RETIRED_RFC0168_PYPI_PACKAGES:
                    violations.append(
                        f"[RFC-0168][RETIRED_PYPI_WRAPPER] {pyproject_path.name} "
                        f"[tool.uv.sources] retains retired PyPI wrapper '{pkg_name}'"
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

    def test_aether_py_lockstep_and_retired_rfc0168_pypi_extras_absent(self) -> None:
        root_pyproject = REPO_ROOT / "pyproject.toml"
        violations = check_aether_py_min_version(root_pyproject, (0, 57, 1))
        assert violations == [], f"Unexpected root aether-py lockstep violations: {violations}"
        serving_pyproject = REPO_ROOT / "python" / "pyproject.toml"
        assert serving_pyproject.is_file(), "Expected python/pyproject.toml to exist"
        serving_v = check_aether_py_min_version(serving_pyproject, (0, 57, 1))
        assert serving_v == [], f"Unexpected serving aether-py lockstep violations: {serving_v}"
        assert check_no_retired_rfc0168_pypi_extras(root_pyproject) == []
        assert check_no_retired_rfc0168_pypi_extras(serving_pyproject) == []

    def test_source_trees_have_zero_forbidden_pure_python_imports(self) -> None:
        violations, checked = check_python_source_imports(REPO_ROOT)
        assert checked >= 100, f"Expected >= 100 Python files scanned, got {checked}"
        assert violations == [], f"Unexpected forbidden pure-Python imports: {violations}"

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

    def test_negative_commented_mirror_retired_rfc0168_extras_and_ast_imports_rejected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pyproj = root / "pyproject.toml"
            pyproj.write_text(
                "\n".join(
                    [
                        "# https://pypi.dervgen.com/simple/ (comment must not satisfy mirror check)",
                        "[project]",
                        'name = "synapse"',
                        'version = "9.2.2"',
                        "[project.optional-dependencies]",
                        'wgp = ["dervgen-wgp>=0.10.1"]',
                        'fulgur = ["fulgur>=1.53.1"]',
                        'full = ["synapse[geo,wgp,fulgur,dev]"]',
                        "[tool.uv.sources]",
                        'dervgen-wgp = { index = "dervgen" }',
                        'fulgur = { index = "dervgen" }',
                    ]
                ),
                encoding="utf-8",
            )
            mirror_v = check_pyproject_native_boundary(pyproj, require_dervgen_pypi_mirror=True)
            assert any("pypi.dervgen.com" in v for v in mirror_v), mirror_v
            retired_v = check_no_retired_rfc0168_pypi_extras(pyproj)
            assert any("RETIRED_PYPI_EXTRA" in v and "'wgp'" in v for v in retired_v), retired_v
            assert any("RETIRED_PYPI_EXTRA" in v and "'fulgur'" in v for v in retired_v), retired_v
            assert any(
                "RETIRED_PYPI_WRAPPER" in v and "'dervgen-wgp'" in v for v in retired_v
            ), retired_v
            assert any(
                "RETIRED_PYPI_WRAPPER" in v and "'fulgur'" in v for v in retired_v
            ), retired_v

            (root / "python").mkdir(parents=True)
            (root / "python" / "bad_engine.py").write_text(
                'from importlib import import_module as im\nimport pyrender\nx = im("moderngl")\n',
                encoding="utf-8",
            )
            src_v, checked = check_python_source_imports(root, dirs=("python",))
            assert checked == 1
            assert any("'pyrender'" in v for v in src_v), src_v
            assert any("'moderngl'" in v for v in src_v), src_v


if __name__ == "__main__":
    unittest.main()
