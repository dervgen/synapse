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


def check_rfc0078_wgp_four_repo(
    siblings_root: Path,
) -> tuple[str, list[str], list[str], dict[str, Any]]:
    """Verify SYN-RFC-0078 parity across wgp, aether, forgekit, and asset-forge."""
    wgp_verifier = siblings_root / "wgp" / "python" / "wgp" / "geo_verifier.py"
    wgp_schema = siblings_root / "wgp" / "schema" / "wgp_geo_blueprint.schema.json"
    aether_oracle = siblings_root / "aether" / "tools" / "wgp_profile_sweep_oracle.cc"
    forgekit_gw = (
        siblings_root
        / "forgekit"
        / "server"
        / "forgekit-gateway"
        / "internal"
        / "gateway"
        / "blueprint_handler.go"
    )
    af_client = siblings_root / "asset-forge" / "src" / "core" / "blueprintGatewayClient.ts"
    files = [str(p) for p in (wgp_verifier, wgp_schema, aether_oracle, forgekit_gw, af_client)]
    if not all(
        p.is_file() for p in (wgp_verifier, wgp_schema, aether_oracle, forgekit_gw, af_client)
    ):
        return ("skipped", files, [], {})

    from synapse.recon.wgp_geo import (
        GeoPart,
        PrimOp,
        WgpGeoBlueprint,
        compile_wgp_geo_blueprint,
    )

    errors: list[str] = []
    # 1. wgp schema & verifier checks
    wgp_v_txt = wgp_verifier.read_text(encoding="utf-8")
    for rule_id in ("NEG-WG01", "NEG-WG02", "NEG-WG03", "NEG-WG04"):
        if rule_id not in wgp_v_txt:
            errors.append(f"wgp geo_verifier.py missing {rule_id}")

    # 2. aether profile_sweep oracle
    aether_txt = aether_oracle.read_text(encoding="utf-8")
    if "profile_rz" not in aether_txt or "euler_chi" not in aether_txt:
        errors.append("aether wgp_profile_sweep_oracle.cc missing profile_rz / euler_chi contract")

    # 3. forgekit-gateway wgp-compile / wgp-verify / wgp-decompose request fields
    gw_txt = forgekit_gw.read_text(encoding="utf-8")
    for token in ("blueprint_path", "output_dir", "strict_determinism", "views_dir", "max_rounds"):
        if f'json:"{token}' not in gw_txt:
            errors.append(f"forgekit blueprint_handler.go missing JSON field {token!r}")

    # 4. asset-forge blueprintGatewayClient.ts response field parity vs live Synapse summary dicts
    af_txt = af_client.read_text(encoding="utf-8")
    probe_bp = WgpGeoBlueprint(
        blueprint_id="xrepo_probe",
        category="calibration.prop",
        metric_bbox_m=(0.1, 0.1, 0.1),
        parts=[GeoPart(part_id="box0", operator=PrimOp(kind="box", size_m=(0.05, 0.05, 0.05)))],
    )
    compiled = compile_wgp_geo_blueprint(probe_bp, prefer_native_worker=False)
    compile_summary = compiled.to_summary_dict()
    compile_summary["status"] = "ok"
    compile_summary["manifest_path"] = "compile_summary.json"

    def _extract_ts_keys(interface_name: str) -> set[str]:
        m = re.search(
            rf"export interface {interface_name}\s*\{{(.*?)\n\}}",
            af_txt,
            flags=re.DOTALL,
        )
        if not m:
            return set()
        return set(re.findall(r"readonly\s+([a-zA-Z0-9_]+)\??\s*:", m.group(1)))

    compile_ts_keys = _extract_ts_keys("WgpCompileResponse")
    missing_compile = sorted(compile_ts_keys - set(compile_summary.keys()))
    if not compile_ts_keys:
        errors.append("asset-forge blueprintGatewayClient.ts missing WgpCompileResponse")
    elif missing_compile:
        errors.append(f"Synapse WgpCompileResponse missing asset-forge keys: {missing_compile}")

    verify_ts_keys = _extract_ts_keys("WgpVerifyResponse")
    verify_sample_keys = {
        "status",
        "blueprint_id",
        "valid",
        "violations",
        "part_count",
        "resolved_params",
    }
    missing_verify = sorted(verify_ts_keys - verify_sample_keys)
    if not verify_ts_keys:
        errors.append("asset-forge blueprintGatewayClient.ts missing WgpVerifyResponse")
    elif missing_verify:
        errors.append(f"Synapse WgpVerifyResponse missing asset-forge keys: {missing_verify}")

    decompose_ts_keys = _extract_ts_keys("WgpDecomposeResponse")
    decompose_sample_keys = {
        "status",
        "blueprint_id",
        "best_iou",
        "rounds_run",
        "wgp_path",
        "glb_path",
        "review_dashboard_path",
    }
    missing_decompose = sorted(decompose_ts_keys - decompose_sample_keys)
    if not decompose_ts_keys:
        errors.append("asset-forge blueprintGatewayClient.ts missing WgpDecomposeResponse")
    elif missing_decompose:
        errors.append(f"Synapse WgpDecomposeResponse missing asset-forge keys: {missing_decompose}")

    return (
        "failed" if errors else "passed",
        files,
        errors,
        {
            "compile_ts_keys": sorted(compile_ts_keys),
            "verify_ts_keys": sorted(verify_ts_keys),
            "decompose_ts_keys": sorted(decompose_ts_keys),
        },
    )
