# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Contract sync tests for docs/WIRE_CONTRACTS.md & SYN-RFC metadata (PLAN-M97-M101 PR-M100-01)."""

from __future__ import annotations

import re
from pathlib import Path

from synapse.errors import ExitCode
from synapse.style.descriptor import StyleDescriptor

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_wire_contracts_md_exit_codes_match_enum_1_to_1() -> None:
    """Every ExitCode member name and integer value must appear in docs/WIRE_CONTRACTS.md."""
    text = (_REPO_ROOT / "docs" / "WIRE_CONTRACTS.md").read_text(encoding="utf-8")
    for member in ExitCode:
        pattern = rf"\|\s*`{int(member)}`\s*\|\s*`{member.name}`\s*\|"
        assert re.search(pattern, text), (
            f"docs/WIRE_CONTRACTS.md missing or drifted ExitCode row for {member.name}={int(member)}"
        )


def test_wire_contracts_md_lists_all_json_schemas_and_style_defaults() -> None:
    """docs/WIRE_CONTRACTS.md must enumerate every schemas/*.schema.json and match StyleDescriptor."""
    text = (_REPO_ROOT / "docs" / "WIRE_CONTRACTS.md").read_text(encoding="utf-8")
    schemas = sorted((_REPO_ROOT / "schemas").glob("*.schema.json"))
    assert len(schemas) >= 10
    for sf in schemas:
        stem = sf.name.removesuffix(".schema.json")
        assert f"`{stem}`" in text, f"Schema '{stem}' missing from docs/WIRE_CONTRACTS.md"

    default_style = StyleDescriptor()
    assert f'`"{default_style.schema_version}"`' in text
    assert f"`{default_style.ambient_ratio}`" in text
    # WorldNormal default is [0, 0, 1]
    assert re.search(r"\|\s*`WorldNormal\.Z`.*\|\s*1\.0\s*\|", text)


def test_all_syn_rfcs_have_valid_implemented_or_active_rfc_status() -> None:
    """Every docs/SYN-RFC-*.md of type: RFC must declare canonical rfc_status (no stale Draft)."""
    for rfc_file in sorted((_REPO_ROOT / "docs").glob("SYN-RFC-*.md")):
        head = "\n".join(rfc_file.read_text(encoding="utf-8").splitlines()[:15])
        if "type: RFC" not in head:
            continue
        assert "rfc_status: Implemented" in head, (
            f"{rfc_file.name} has non-canonical rfc_status in frontmatter:\n{head}"
        )
