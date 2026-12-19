"""Tests for PR-M92-06: wire_guard, import_dag_guard, sync_ruff_ssot & doc governance."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name: str) -> Any:
    path = REPO_ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"v8_guard_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wire_guard_style_parser_rejects_substring_tint_in_int_and_default_drift(
    tmp_path: Path,
) -> None:
    """wire_guard must not match 'tint' inside 'int', and must catch default/major version drift."""
    wg = _load_tool("wire_guard")

    # 1. Missing 'tint' field with an unrelated 'int' type MUST FAIL (no 'tint' in 'int' bypass!)
    fields_without_tint = [f for f in wg._STYLE_PROFILE_V2_EXPECTED_FIELDS if f != "tint"]
    hdr_no_tint = tmp_path / "no_tint.h"
    body = "\n".join(f"  int {name}{{0}};" for name in fields_without_tint)
    hdr_no_tint.write_text(f"struct StyleDescriptor {{\n{body}\n}};\n", encoding="utf-8")
    errs_no_tint = wg._check_style_profile(require_style=True, style_header=hdr_no_tint)
    assert any("tint" in e for e in errs_no_tint)

    # 2. Numeric default drift (color_temp_kelvin=5000.0f vs Python 6500.0) MUST FAIL
    hdr_drift = tmp_path / "drift.h"
    body_drift = "\n".join(
        "  float color_temp_kelvin{5000.0f};" if name == "color_temp_kelvin" else f"  float {name};"
        for name in wg._STYLE_PROFILE_V2_EXPECTED_FIELDS
    )
    hdr_drift.write_text(f"struct StyleDescriptor {{\n{body_drift}\n}};\n", encoding="utf-8")
    errs_drift = wg._check_style_profile(require_style=True, style_header=hdr_drift)
    assert any("default drift" in e and "color_temp_kelvin" in e for e in errs_drift)

    # 3. Major schema version drift (3.0.0 vs 2.x) MUST FAIL
    hdr_ver = tmp_path / "bad_ver.h"
    body_ok = "\n".join(f"  float {name};" for name in wg._STYLE_PROFILE_V2_EXPECTED_FIELDS)
    hdr_ver.write_text(
        'inline constexpr std::string_view kCurrentSchemaVersion = "3.0.0";\n'
        f"struct StyleDescriptor {{\n{body_ok}\n}};\n",
        encoding="utf-8",
    )
    errs_ver = wg._check_style_profile(require_style=True, style_header=hdr_ver)
    assert any("schema version mismatch" in e for e in errs_ver)


def test_wire_guard_covers_all_canonical_schemas_and_syn_rfc_0073_0076() -> None:
    """wire_guard registers all 10 canonical schemas (retired v1/v2.0 removed) and SYN-RFC-0073..0076."""
    wg = _load_tool("wire_guard")
    assert len(wg._SCHEMA_FILES) == 10
    assert "asset_recon_spec.v1.schema.json" in wg._SCHEMA_FILES
    assert "reverse_outline.v1.schema.json" in wg._SCHEMA_FILES
    assert "terrain_ir.v1.schema.json" in wg._SCHEMA_FILES
    assert "style_profile.v2.1.0.schema.json" in wg._SCHEMA_FILES
    assert "style_profile.v2.0.0.schema.json" not in wg._SCHEMA_FILES
    assert "inspection.v2.1.0.schema.json" in wg._SCHEMA_FILES
    assert "inspection.v2.0.schema.json" not in wg._SCHEMA_FILES
    assert "inspection.v1.0.schema.json" not in wg._SCHEMA_FILES
    assert wg._check_json_schemas() == []
    assert wg._check_syn_rfc_0073_0076_contracts() == []


def test_import_dag_guard_fails_on_unicode_error_and_scans_serving(tmp_path: Path) -> None:
    """import_dag_guard must not silently skip non-UTF-8 files and must scan dervgen_serving."""
    dag = _load_tool("import_dag_guard")

    syn_dir = tmp_path / "python" / "synapse" / "errors"
    syn_dir.mkdir(parents=True)
    (syn_dir / "__init__.py").write_bytes(b"\xff\xfeinvalid utf8")

    serving_dir = tmp_path / "python" / "dervgen_serving"
    serving_dir.mkdir(parents=True)
    (serving_dir / "bad_srv.py").write_text(
        "import synapse.nonexistent_pkg_xyz\n", encoding="utf-8"
    )

    _, _, _, errors = dag.validate(tmp_path)
    assert any("UnicodeDecodeError" in e for e in errors)
    assert any("dervgen_serving/bad_srv.py" in e and "unregistered" in e for e in errors)


def test_sync_ruff_ssot_detects_disallowed_lint_ignore(tmp_path: Path) -> None:
    """sync_ruff_ssot must fail when local pyproject.toml ignores an SSOT-selected rule."""
    ssot_tool = _load_tool("sync_ruff_ssot")

    ssot_file = tmp_path / "ruff.toml"
    ssot_file.write_text(
        'target-version = "py312"\nline-length = 100\n\n[lint]\nselect = ["E", "F", "S"]\n',
        encoding="utf-8",
    )
    pyproj = tmp_path / "pyproject.toml"
    pyproj.write_text(
        '[tool.ruff]\ntarget-version = "py312"\nline-length = 100\n\n'
        '[tool.ruff.lint]\nselect = ["E", "F", "S"]\nignore = ["S101"]\n',
        encoding="utf-8",
    )
    ok, msgs, found = ssot_tool.check_ruff_ssot_parity(pyproj, ssot_path=ssot_file)
    assert found is True
    assert ok is False
    assert any("S101" in m for m in msgs)


def test_all_syn_rfcs_have_okf_rfc_status_and_changelog_single_unreleased() -> None:
    """All SYN-RFC-*.md docs carry valid rfc_status and CHANGELOG.md has one [Unreleased] heading."""
    for rfc_path in sorted((REPO_ROOT / "docs").glob("SYN-RFC-*.md")):
        txt = rfc_path.read_text(encoding="utf-8")
        fm = txt.split("---")[1] if txt.startswith("---") else ""
        if "type: Guide" in fm:
            continue
        assert "rfc_status:" in fm, f"{rfc_path.name} missing OKF rfc_status in frontmatter"

    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert changelog.count("## [Unreleased]") == 1
