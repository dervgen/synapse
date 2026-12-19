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
    assert len(schemas) == 10
    for sf in schemas:
        stem = sf.name.removesuffix(".schema.json")
        assert f"`{stem}`" in text, f"Schema '{stem}' missing from docs/WIRE_CONTRACTS.md"

    default_style = StyleDescriptor()
    assert f'`"{default_style.schema_version}"`' in text
    assert f"`{default_style.ambient_ratio}`" in text
    # WorldNormal default is [0, 0, 1]
    assert re.search(r"\|\s*`WorldNormal\.Z`.*\|\s*1\.0\s*\|", text)


def test_neg_m107_01_root_ssot_docs_counts_match_live_code() -> None:
    """NEG-M107-01: ARCHITECTURE.md / WIRE_CONTRACTS.md / AGENTS.md counts match live repo."""
    import sys

    tools_dir = str(_REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from dervgen_serving.adapters import build_default_adapters
    from import_dag_guard import TIER_MAP
    from synapse.pipeline.bundle_worker import get_registered_stages

    stage_count = len(get_registered_stages())
    service_count = len(build_default_adapters())
    schema_count = len(list((_REPO_ROOT / "schemas").glob("*.schema.json")))
    just_recipes = len(
        re.findall(
            r"^[a-z][a-z0-9_-]*.*:",
            (_REPO_ROOT / "justfile").read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
    )

    arch_txt = (_REPO_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
    agents_txt = (_REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    readme_txt = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")

    assert f"{stage_count} 个" in arch_txt or f"{stage_count} 项" in arch_txt
    assert f"{schema_count} 份 JSON Schema" in agents_txt
    assert f"{service_count} 项 Serving 服务" in agents_txt
    assert f"{stage_count} 个 Stage" in agents_txt
    assert f"{just_recipes} 条 `just` 配方" in agents_txt
    assert f"{schema_count} 份 JSON Schema" in readme_txt
    assert len(TIER_MAP) >= 31


_VALID_RFC_STATUSES = frozenset({"Accepted", "Implementing", "Implemented", "Superseded"})


def _check_rfc_frontmatter_and_body_consistency(text: str, name: str) -> list[str]:
    """Return consistency errors between YAML rfc_id/rfc_status and body status line."""
    errs: list[str] = []
    m = re.match(r"^---\n(.*?)\n---\n", text, flags=re.DOTALL)
    if not m:
        return [f"{name}: missing YAML frontmatter"]
    fm = m.group(1)
    if "type: RFC" not in fm:
        return []
    if not re.search(r"^rfc_id:\s*\S+", fm, flags=re.MULTILINE):
        errs.append(f"{name}: missing rfc_id in frontmatter")
    rs = re.search(r"^rfc_status:\s*(\S+)", fm, flags=re.MULTILINE)
    if not rs:
        errs.append(f"{name}: missing rfc_status in frontmatter")
        return errs
    yaml_status = rs.group(1).strip().strip("\"'")
    if yaml_status not in _VALID_RFC_STATUSES:
        errs.append(f"{name}: invalid rfc_status={yaml_status!r}")
        return errs
    body_head = text[m.end() : m.end() + 1400]
    bs = re.search(r"(?:状态|Status)\*\*?\s*[:：]\s*`?([A-Za-z]+)", body_head, flags=re.IGNORECASE)
    if bs and bs.group(1) in _VALID_RFC_STATUSES and bs.group(1) != yaml_status:
        errs.append(f"{name}: rfc_status mismatch (yaml={yaml_status!r} vs body={bs.group(1)!r})")
    return errs


def test_all_syn_rfcs_have_valid_implemented_or_active_rfc_status() -> None:
    """Every docs/SYN-RFC-*.md of type: RFC must declare rfc_id and matching YAML/body status."""
    errors: list[str] = []
    for rfc_file in sorted((_REPO_ROOT / "docs").glob("SYN-RFC-*.md")):
        errors.extend(
            _check_rfc_frontmatter_and_body_consistency(
                rfc_file.read_text(encoding="utf-8"), rfc_file.name
            )
        )
    assert errors == [], "\n".join(errors)


def test_neg_m107_02_rfc_status_mismatch_detected() -> None:
    """NEG-M107-02: Synthetic RFC with YAML Implemented vs body Implementing must fail."""
    bad = (
        '---\ntype: RFC\nrfc_id: "SYN-RFC-9999"\nrfc_status: Implemented\n---\n'
        "# Demo\n\n- **状态**: `Implementing` (partial)\n"
    )
    errs = _check_rfc_frontmatter_and_body_consistency(bad, "SYN-RFC-9999.md")
    assert any("mismatch" in e for e in errs)


def test_neg_m107_03_rfc_size_budget_reverse_index_and_tools_okf() -> None:
    """NEG-M107-03: SYN-RFC <= 30,720 bytes & <= 500 lines, docs/*.md indexed, tools README OKF."""
    docs_dir = _REPO_ROOT / "docs"
    for rfc_file in sorted(docs_dir.glob("SYN-RFC-*.md")):
        txt = rfc_file.read_text(encoding="utf-8")
        if "type: RFC" not in "\n".join(txt.splitlines()[:15]):
            continue
        assert len(txt.encode("utf-8")) <= 30_720, (
            f"{rfc_file.name} exceeds 30 KB budget: {len(txt.encode('utf-8'))} bytes"
        )
        assert len(txt.splitlines()) <= 500, (
            f"{rfc_file.name} exceeds 500 lines budget: {len(txt.splitlines())} lines"
        )

    index_txt = (docs_dir / "index.md").read_text(encoding="utf-8")
    unindexed = [
        p.name
        for p in sorted(docs_dir.glob("*.md"))
        if p.name != "index.md" and p.name not in index_txt
    ]
    assert unindexed == [], f"Unindexed top-level docs/*.md files: {unindexed}"

    forge_readme = (_REPO_ROOT / "tools" / "forge_assets" / "README.md").read_text(encoding="utf-8")
    assert forge_readme.startswith("---\n") and "type: Reference" in forge_readme[:400]


def test_neg_m107_04_skills_paths_exist_and_no_stale_refs() -> None:
    """NEG-M107-04: Skill script/workenv paths exist; zero stale :8087 / v2.0.0 / morph/health."""
    skills_root = _REPO_ROOT / ".agents" / "skills"
    script_re = re.compile(r"\b(scripts/[A-Za-z0-9_.-]+\.py)\b")
    workenv_re = re.compile(r"\b(workenv/google-colab/[A-Za-z0-9_.-]+\.(?:sh|json|md|ipynb))\b")
    missing: list[str] = []
    banned = (
        "asset-forge BFF :8087",
        "style_profile.v2.0.0",
        "/api/v1/morph/health",
        "setup_colab.sh",
    )
    stale_hits: list[str] = []
    for skill_md in sorted(skills_root.glob("*/SKILL.md")):
        txt = skill_md.read_text(encoding="utf-8")
        rel = skill_md.relative_to(_REPO_ROOT).as_posix()
        for pat in (script_re, workenv_re):
            for match in pat.findall(txt):
                if not (_REPO_ROOT / match).is_file():
                    missing.append(f"{rel} -> {match}")
        for term in banned:
            if term in txt:
                stale_hits.append(f"{rel}: {term}")

    guide = _REPO_ROOT / "docs" / "SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md"
    guide_txt = guide.read_text(encoding="utf-8")
    for term in banned:
        if term in guide_txt:
            stale_hits.append(f"docs/{guide.name}: {term}")

    assert missing == [], f"Missing files referenced by skills: {missing}"
    assert stale_hits == [], f"Stale references remain: {stale_hits}"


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


def test_neg_m100_04_skills_colab_benchmarks_and_zero_stale_refs() -> None:
    """NEG-M100-04: Slim Colab skill, 100% benchmark READMEs, new Skills, snake_case tags, zero stale refs."""
    colab_skill = _REPO_ROOT / ".agents" / "skills" / "google-colab-environment" / "SKILL.md"
    assert colab_skill.is_file()
    assert colab_skill.stat().st_size < 3_072, (
        f"google-colab-environment/SKILL.md must be a <3 KB thin pointer, got {colab_skill.stat().st_size} B"
    )

    for skill_name in (
        "synapse-serving",
        "synapse-blueprint-wgp-geo",
        "synapse-mocap-hymotion",
    ):
        assert (_REPO_ROOT / ".agents" / "skills" / skill_name / "SKILL.md").is_file(), (
            f"Missing required domain skill: {skill_name}"
        )

    for bench_dir in sorted((_REPO_ROOT / "benchmarks").iterdir()):
        if bench_dir.is_dir():
            assert (bench_dir / "README.md").is_file(), (
                f"Benchmark directory missing README.md: {bench_dir.name}"
            )

    forbidden_patterns = (
        "caelum.camera.fgpp_exporter",
        "tools/data-inspector/native",
        "h:/dervgen/",
        "H:/dervgen/",
        "yanglei",
    )
    scan_roots = [
        _REPO_ROOT / "README.md",
        _REPO_ROOT / "ARCHITECTURE.md",
        _REPO_ROOT / "AGENTS.md",
        _REPO_ROOT / "workenv",
        _REPO_ROOT / ".agents",
        _REPO_ROOT / "benchmarks",
        _REPO_ROOT / "docs",
    ]
    for root in scan_roots:
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        for fp in files:
            if not fp.is_file() or fp.suffix not in {".md", ".sh", ".ipynb"}:
                continue
            if "archive" in fp.parts:
                continue
            txt = fp.read_text(encoding="utf-8")
            for pat in forbidden_patterns:
                assert pat not in txt, f"Forbidden stale reference {pat!r} found in {fp}"
            if fp.suffix == ".md" and fp.parts[-2:] != ("SKILL.md",):
                m = re.match(r"^---\n(.*?)\n---\n", txt, flags=re.DOTALL)
                if m:
                    tm = re.search(
                        r"^tags:\s*\n?\s*\[([^\]]*)\]",
                        m.group(1),
                        flags=re.MULTILINE | re.DOTALL,
                    )
                    if tm:
                        for raw_tag in tm.group(1).split(","):
                            tag = raw_tag.strip().strip("\"'")
                            if tag:
                                assert re.fullmatch(r"[a-z0-9_]+", tag), (
                                    f"Non-snake_case tag {tag!r} in {fp}"
                                )
