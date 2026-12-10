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


def test_neg_m100_03_docs_root_hygiene_and_slim_implementation_plan() -> None:
    """NEG-M100-03: Verify IMPLEMENTATION_PLAN.md < 15 KB and zero archived/retired clutter in docs/ root."""
    docs_dir = _REPO_ROOT / "docs"
    impl_plan = docs_dir / "IMPLEMENTATION_PLAN.md"
    assert impl_plan.is_file()
    assert impl_plan.stat().st_size < 15_360, (
        f"IMPLEMENTATION_PLAN.md must be < 15,360 bytes, got {impl_plan.stat().st_size}"
    )

    assert not (docs_dir / "ARCHITECTURE.md").exists(), (
        "Deprecated docs/ARCHITECTURE.md stub must remain deleted (root ARCHITECTURE.md is SSOT)"
    )

    archived_expected = {
        "DESIGN_DATA_INSPECTOR.md": docs_dir / "archive" / "DESIGN_DATA_INSPECTOR.md",
        "DESIGN_SYSTEM_ENHANCEMENT.md": docs_dir / "archive" / "DESIGN_SYSTEM_ENHANCEMENT.md",
        "AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md": (
            docs_dir / "archive" / "audits" / "AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md"
        ),
        "REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md": (
            docs_dir / "archive" / "audits" / "REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md"
        ),
        "REVIEW-PR415-GNM-HEAD-INTEGRATION.md": (
            docs_dir / "archive" / "audits" / "REVIEW-PR415-GNM-HEAD-INTEGRATION.md"
        ),
        "REVIEW-PR416-HY-MOTION-INTEGRATION.md": (
            docs_dir / "archive" / "audits" / "REVIEW-PR416-HY-MOTION-INTEGRATION.md"
        ),
        "REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md": (
            docs_dir / "archive" / "audits" / "REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md"
        ),
        "PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md": (
            docs_dir / "archive" / "plans" / "PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md"
        ),
        "PLAN-WGP-CALIB-VERIFICATION-SUITE.md": (
            docs_dir / "archive" / "plans" / "PLAN-WGP-CALIB-VERIFICATION-SUITE.md"
        ),
    }
    for root_name, archive_path in archived_expected.items():
        assert not (docs_dir / root_name).exists(), f"{root_name} must not linger in docs/ root"
        assert archive_path.is_file(), f"Archived doc missing at {archive_path}"

    retirement_text = (docs_dir / "archive" / "RETIREMENT-DATA-INSPECTOR.md").read_text(
        encoding="utf-8"
    )
    assert "type: Decision" in retirement_text


def test_neg_m100_03_docs_index_matches_frontmatter_and_files() -> None:
    """NEG-M100-03: Every row in docs/index.md resolves to an existing file with matching status."""
    docs_dir = _REPO_ROOT / "docs"
    index_text = (docs_dir / "index.md").read_text(encoding="utf-8")
    row_re = re.compile(r"^\|\s*\[[^\]]+\]\(([^)]+)\)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|", re.M)
    rows = row_re.findall(index_text)
    assert len(rows) >= 100
    for href, _doc_type, idx_status in rows:
        target = (docs_dir / href).resolve()
        assert target.is_file(), f"Broken link in docs/index.md: {href}"
        txt = target.read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---\n", txt, flags=re.DOTALL)
        assert m, f"Missing YAML frontmatter in {href}"
        sm = re.search(r"^status:\s*(\S+)", m.group(1), flags=re.MULTILINE)
        assert sm, f"Missing status in frontmatter of {href}"
        assert sm.group(1).strip().strip("\"'") == idx_status.strip(), (
            f"Status drift for {href}: index={idx_status.strip()!r} vs frontmatter={sm.group(1)!r}"
        )
