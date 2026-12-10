# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Modular cross-repo contract checks imported by ``scripts/verify_cross_repo_contracts.py``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, get_args


def check_rfc0077_blueprint_three_repo(
    siblings_root: Path,
) -> tuple[str, list[str], list[str], dict[str, Any]]:
    """Verify SYN-RFC-0077 wire parity across synapse, aether (C++20), and forgekit (TS)."""
    aether_h = (
        siblings_root
        / "aether"
        / "asset_ir"
        / "include"
        / "aether"
        / "asset_ir"
        / "blueprint_assembly_ir.h"
    )
    forgekit_ts = (
        siblings_root / "forgekit" / "packages" / "asset-ir" / "src" / "blueprint-assembly-ir.ts"
    )
    files = [str(aether_h), str(forgekit_ts)]
    if not aether_h.is_file() or not forgekit_ts.is_file():
        return ("skipped", files, [], {})

    from synapse.recon.blueprint.schema import (
        AssemblyPartRef,
        BlueprintGrowthEngine,
        InterfaceSocketSpec,
        TopologyGuideBundleV1,
    )

    cpp_text = aether_h.read_text(encoding="utf-8")
    ts_text = forgekit_ts.read_text(encoding="utf-8")
    errors: list[str] = []

    py_guides_ver = TopologyGuideBundleV1(part_id="probe").schema_version
    if f'kBlueprintGuidesSchemaVersion = "{py_guides_ver}"' not in cpp_text:
        errors.append(f"aether blueprint_assembly_ir.h guides schema != {py_guides_ver!r}")
    if f"schemaVersion: '{py_guides_ver}'" not in ts_text:
        errors.append(f"forgekit blueprint-assembly-ir.ts guides schema != {py_guides_ver!r}")

    py_engines = set(get_args(BlueprintGrowthEngine))
    ts_engine_m = re.search(
        r"export type BlueprintGrowthEngine\s*=\s*([^;]+);", ts_text, flags=re.DOTALL
    )
    ts_engines = set(re.findall(r"'([^']+)'", ts_engine_m.group(1))) if ts_engine_m else set()
    if py_engines != ts_engines:
        errors.append(
            f"BlueprintGrowthEngine drift: synapse={sorted(py_engines)} vs forgekit={sorted(ts_engines)}"
        )
    if "kMirrorClone = 4" not in cpp_text or len(py_engines) != 5:
        errors.append(
            f"BlueprintGrowthEngine 5-member parity broken: synapse count={len(py_engines)}"
        )

    sock_default = InterfaceSocketSpec(socket_name="socket_neck").ring_vertex_count
    if f"ring_vertex_count = {sock_default}u" not in cpp_text:
        errors.append(f"ring_vertex_count default drift: synapse={sock_default} vs aether header")

    part_cat_default = AssemblyPartRef(part_id="p", manifest_relpath="p.json").domain_category
    if f'domain_category = "{part_cat_default}"' not in cpp_text:
        errors.append(
            f"domain_category default drift: synapse={part_cat_default!r} vs aether header"
        )

    if "kDuplicateConnectorId" not in cpp_text:
        errors.append("aether blueprint_assembly_ir.h missing kDuplicateConnectorId")

    return (
        "failed" if errors else "passed",
        files,
        errors,
        {
            "guides_schema_version": py_guides_ver,
            "growth_engines": sorted(py_engines),
            "ring_vertex_count_default": sock_default,
            "domain_category_default": part_cat_default,
        },
    )


def check_tecton_command_ir(
    siblings_root: Path,
) -> tuple[str, list[str], list[str], dict[str, Any]]:
    """Verify tecton CommandIR TypeScript fields align with ``to_tecton_command_group_ir()``."""
    ts_file = siblings_root / "tecton" / "packages" / "types" / "src" / "command-ir.ts"
    if not ts_file.is_file():
        return ("skipped", [str(ts_file)], [], {})

    from synapse.bridge.hitl import CommandIRRecord, to_tecton_command_group_ir

    ts_txt = ts_file.read_text(encoding="utf-8")
    errors: list[str] = []

    m_iface = re.search(r"export interface CommandIR<[^>]*>\s*\{(.*?)\n\}", ts_txt, re.DOTALL)
    if not m_iface:
        errors.append("tecton command-ir.ts missing 'export interface CommandIR'")
        iface_body = ""
    else:
        iface_body = m_iface.group(1)

    required_ts_fields = (
        "id",
        "workspaceId",
        "domain",
        "type",
        "targetId",
        "clientSeq",
        "timestamp",
        "operator",
        "forward",
        "inverse",
        "intentGroupId",
    )
    for fld in required_ts_fields:
        if not re.search(rf"\b{re.escape(fld)}\??\s*:", iface_body):
            errors.append(f"tecton CommandIR missing field {fld!r}")

    sample = to_tecton_command_group_ir(
        CommandIRRecord(
            intent_group_id="grp-test",
            intent="verify contract",
            actions=[{"type": "stage.move", "target_id": "ent-1", "forward": {}, "inverse": {}}],
        ),
        workspace_id="ws-1",
    )
    commands = sample.get("children", [])
    if not isinstance(commands, list) or not commands:
        errors.append("to_tecton_command_group_ir() produced empty children list")
    else:
        cmd0 = commands[0]
        for key in (
            "id",
            "workspaceId",
            "domain",
            "type",
            "targetId",
            "operator",
            "forward",
            "inverse",
            "intentGroupId",
        ):
            if key not in cmd0:
                errors.append(f"Synapse to_tecton_command_group_ir() child missing key {key!r}")

    return (
        "failed" if errors else "passed",
        [str(ts_file)],
        errors,
        {"checked_ts_fields": len(required_ts_fields)},
    )
