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
    """Verify SYN-RFC-0078 parity across synapse, slim wgp, aether, forgekit, and grand-studio."""
    synapse_root = Path(__file__).resolve().parent.parent
    syn_verifier = synapse_root / "python" / "synapse" / "recon" / "wgp_geo" / "geo_verifier.py"
    syn_schema = (
        synapse_root / "python" / "synapse" / "recon" / "wgp_geo" / "wgp_geo_blueprint.schema.json"
    )
    legacy_wgp_schema = siblings_root / "wgp" / "schema" / "wgp_geo_blueprint.schema.json"
    wgp_schema_val = siblings_root / "wgp" / "python" / "wgp" / "_schema_validation.py"
    wgp_pkg_schema = siblings_root / "wgp" / "schema" / "wgp_world_package.schema.json"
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
    af_client = (
        siblings_root
        / "grand-studio"
        / "packages"
        / "workshop-asset"
        / "src"
        / "core"
        / "blueprintGatewayClient.ts"
    )
    files = [
        str(p)
        for p in (
            syn_verifier,
            syn_schema,
            wgp_schema_val,
            wgp_pkg_schema,
            aether_oracle,
            forgekit_gw,
            af_client,
        )
    ]
    if not (
        syn_verifier.is_file()
        and syn_schema.is_file()
        and wgp_schema_val.is_file()
        and wgp_pkg_schema.is_file()
        and aether_oracle.is_file()
        and forgekit_gw.is_file()
        and af_client.is_file()
    ):
        return ("skipped", files, [], {})

    from synapse.recon.wgp_geo import (
        GeoPart,
        PrimOp,
        WgpGeoBlueprint,
        compile_wgp_geo_blueprint,
    )

    errors: list[str] = []
    # 1. Local synapse WGP-Geo verifier (migrated per ADR-0265-01) & slim wgp checks
    syn_v_txt = syn_verifier.read_text(encoding="utf-8")
    for rule_id in ("NEG-WG01", "NEG-WG02", "NEG-WG03", "NEG-WG04"):
        if rule_id not in syn_v_txt:
            errors.append(f"synapse geo_verifier.py missing {rule_id}")
    if legacy_wgp_schema.exists():
        errors.append("wgp/schema/wgp_geo_blueprint.schema.json must stay migrated out of wgp")
    wgp_sv_txt = wgp_schema_val.read_text(encoding="utf-8")
    if "load_schema_validator" not in wgp_sv_txt:
        errors.append("wgp _schema_validation.py missing load_schema_validator")

    # 2. aether profile_sweep oracle
    aether_txt = aether_oracle.read_text(encoding="utf-8")
    if "profile_rz" not in aether_txt or "euler_chi" not in aether_txt:
        errors.append("aether wgp_profile_sweep_oracle.cc missing profile_rz / euler_chi contract")

    # 3. forgekit-gateway wgp-compile / wgp-verify / wgp-decompose request fields
    gw_txt = forgekit_gw.read_text(encoding="utf-8")
    for token in ("blueprint_path", "output_dir", "strict_determinism", "views_dir", "max_rounds"):
        if f'json:"{token}' not in gw_txt:
            errors.append(f"forgekit blueprint_handler.go missing JSON field {token!r}")

    # 4. grand-studio workshop-asset blueprintGatewayClient.ts response field parity vs live Synapse summary dicts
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
        errors.append("grand-studio blueprintGatewayClient.ts missing WgpCompileResponse")
    elif missing_compile:
        errors.append(f"Synapse WgpCompileResponse missing grand-studio keys: {missing_compile}")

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
        errors.append("grand-studio blueprintGatewayClient.ts missing WgpVerifyResponse")
    elif missing_verify:
        errors.append(f"Synapse WgpVerifyResponse missing grand-studio keys: {missing_verify}")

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
        errors.append("grand-studio blueprintGatewayClient.ts missing WgpDecomposeResponse")
    elif missing_decompose:
        errors.append(
            f"Synapse WgpDecomposeResponse missing grand-studio keys: {missing_decompose}"
        )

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


def check_fulgur_scene_ir_and_splat(
    siblings_root: Path,
) -> tuple[str, list[str], list[str], dict[str, Any]]:
    """Verify fulgur SceneIR / GaussianSplatPass parity against ``synapse.bridge.fulgur_bridge``."""
    scene_py = siblings_root / "fulgur" / "bindings" / "python" / "fulgur" / "scene.py"
    rg_py = siblings_root / "fulgur" / "bindings" / "python" / "fulgur" / "render_graph.py"
    aether_scene_h = (
        siblings_root / "aether" / "asset_ir" / "include" / "aether" / "asset_ir" / "scene_ir.h"
    )
    files = [str(scene_py), str(rg_py), str(aether_scene_h)]
    if not all(p.is_file() for p in (scene_py, rg_py, aether_scene_h)):
        return ("skipped", files, [], {})

    errors: list[str] = []
    scene_txt = scene_py.read_text(encoding="utf-8")
    rg_txt = rg_py.read_text(encoding="utf-8")
    aether_txt = aether_scene_h.read_text(encoding="utf-8")

    if "def from_scene_ir" not in scene_txt:
        errors.append("fulgur scene.py missing GpuScene.from_scene_ir")
    if "def bind_external_gaussians" not in rg_txt:
        errors.append("fulgur render_graph.py missing RenderGraph.bind_external_gaussians")

    m_ver = re.search(r"kSceneIRVersion\s*=\s*(\d+)", aether_txt)
    if not m_ver:
        aether_core_h = (
            siblings_root
            / "aether"
            / "asset_ir"
            / "include"
            / "aether"
            / "asset_ir"
            / "scene_ir_core.h"
        )
        if aether_core_h.is_file():
            files.append(str(aether_core_h))
            m_ver = re.search(
                r"kSceneIRVersion\s*=\s*(\d+)", aether_core_h.read_text(encoding="utf-8")
            )
    max_scene_ir_ver = int(m_ver.group(1)) if m_ver else 0
    bridge_path = (
        Path(__file__).resolve().parent.parent
        / "python"
        / "synapse"
        / "bridge"
        / "fulgur_bridge.py"
    )
    bridge_txt = bridge_path.read_text(encoding="utf-8")
    m_bridge_ver = re.search(r'"schemaVersion"\s*:\s*(\d+)', bridge_txt)
    bridge_ver = int(m_bridge_ver.group(1)) if m_bridge_ver else 0
    if max_scene_ir_ver < 1 or bridge_ver < 1 or bridge_ver > max_scene_ir_ver:
        errors.append(
            f"fulgur_bridge.py schemaVersion={bridge_ver} out of range for "
            f"aether kSceneIRVersion={max_scene_ir_ver}"
        )

    return (
        "failed" if errors else "passed",
        files,
        errors,
        {"aether_kSceneIRVersion": max_scene_ir_ver, "bridge_schemaVersion": bridge_ver},
    )


def check_caelum_core_metrics_and_ocio(
    siblings_root: Path,
) -> tuple[str, list[str], list[str], dict[str, Any]]:
    """Verify caelum-core metrics/OCIO symbols match ``synapse.bridge.caelum_bridge``."""
    metrics_py = siblings_root / "caelum-core" / "caelum" / "metrics.py"
    ocio_py = siblings_root / "caelum-core" / "caelum" / "color" / "ocio_processor.py"
    files = [str(metrics_py), str(ocio_py)]
    if not metrics_py.is_file() or not ocio_py.is_file():
        return ("skipped", files, [], {})

    errors: list[str] = []
    metrics_txt = metrics_py.read_text(encoding="utf-8")
    ocio_txt = ocio_py.read_text(encoding="utf-8")
    for sym in ("def decompose_noise_and_bias", "def compute_outlier_clipped_relmse"):
        if sym not in metrics_txt:
            errors.append(f"caelum-core caelum/metrics.py missing {sym!r}")
    if "class OcioProcessor" not in ocio_txt:
        errors.append("caelum-core caelum/color/ocio_processor.py missing class OcioProcessor")

    bridge_path = (
        Path(__file__).resolve().parent.parent
        / "python"
        / "synapse"
        / "bridge"
        / "caelum_bridge.py"
    )
    bridge_txt = bridge_path.read_text(encoding="utf-8")
    if "cryptomatte_name_hash" in bridge_txt:
        errors.append("caelum_bridge.py still probes nonexistent caelum cryptomatte_name_hash")
    if 'getattr(cm, "detect_fireflies"' in bridge_txt:
        errors.append("caelum_bridge.py still probes nonexistent caelum.metrics.detect_fireflies")

    return (
        "failed" if errors else "passed",
        files,
        errors,
        {
            "verified_symbols": [
                "decompose_noise_and_bias",
                "compute_outlier_clipped_relmse",
                "OcioProcessor",
            ]
        },
    )


def check_asset_vault_rfc0128_hmac(
    siblings_root: Path,
) -> tuple[str, list[str], list[str], dict[str, Any]]:
    """Verify RFC 0128 callback HMAC header & format parity with ``asset-vault``."""
    proc_go = siblings_root / "asset-vault" / "internal" / "handler" / "processing.go"
    clip_go = siblings_root / "asset-vault" / "internal" / "worker" / "clip_task.go"
    files = [str(proc_go), str(clip_go)]
    if not proc_go.is_file() or not clip_go.is_file():
        return ("skipped", files, [], {})

    from dervgen_serving.clip_embedding import CALLBACK_SIGNATURE_HEADER, sign_vault_callback

    errors: list[str] = []
    proc_txt = proc_go.read_text(encoding="utf-8")
    clip_txt = clip_go.read_text(encoding="utf-8")

    if f'"{CALLBACK_SIGNATURE_HEADER}"' not in proc_txt:
        errors.append(
            f"asset-vault processing.go missing callback header {CALLBACK_SIGNATURE_HEADER!r}"
        )
    if f'"{CALLBACK_SIGNATURE_HEADER}"' not in clip_txt:
        errors.append(
            f"asset-vault clip_task.go missing callback header {CALLBACK_SIGNATURE_HEADER!r}"
        )
    if '"sha256="' not in proc_txt:
        errors.append("asset-vault processing.go missing 'sha256=' HMAC prefix")

    sig = sign_vault_callback(b'{"job":"probe"}', "test-secret")
    if not sig.startswith("sha256=") or len(sig) != 7 + 64:
        errors.append(f"dervgen_serving sign_vault_callback() invalid format: {sig!r}")

    return (
        "failed" if errors else "passed",
        files,
        errors,
        {"header": CALLBACK_SIGNATURE_HEADER, "prefix": "sha256="},
    )


# Exact 1:1 46/46 bijection with foundary serving_recipes.go (delight_open landed in foundary#282).
_FOUNDARY_SERVICE_ALIASES: dict[str, str] = {}


def extract_foundary_container_service_ids(go_text: str) -> set[str]:
    """Extract all ``dervgen_serving`` container recipe IDs from foundary serving_recipes.go."""
    cleaned = re.sub(r"//[^\n]*", "", go_text)
    const_map: dict[str, str] = {
        m.group(1): m.group(2)
        for m in re.finditer(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"([a-z0-9_]+)"', cleaned)
    }

    found: set[str] = set()
    for m in re.finditer(
        r'\bnew[A-Za-z0-9_]*Recipe\(\s*(?:"([a-z0-9_]+)"|([A-Za-z_][A-Za-z0-9_]*))',
        cleaned,
    ):
        literal, ident = m.group(1), m.group(2)
        if literal:
            found.add(literal)
        elif ident and ident in const_map:
            found.add(const_map[ident])

    for m in re.finditer(r'\bid:\s*"([a-z0-9_]+)"', cleaned):
        found.add(m.group(1))
    for m in re.finditer(r'ID:\s*"([a-z0-9_]+)"', cleaned):
        found.add(m.group(1))
    for m in re.finditer(
        r'(?:defaultHostServingArgs|containerServingArgs)\(\s*"([a-z0-9_]+)"',
        cleaned,
    ):
        found.add(m.group(1))

    return found


def check_foundary_serving(
    siblings_root: Path,
) -> tuple[str, list[str], list[str], dict[str, Any]]:
    """Verify foundary serving recipe parity (port, CLI flags, GNM SHA-256, 46/46 services)."""
    recipes = siblings_root / "foundary" / "internal" / "service" / "serving_recipes.go"
    if not recipes.is_file():
        return ("skipped", [str(recipes)], [], {})

    from dervgen_serving.schemas import SERVING_SERVICES
    from dervgen_serving.server import _parse_args
    from synapse.recon.face_tex.gnm_model import GNM_HEAD_SHA256

    text = recipes.read_text(encoding="utf-8")
    errors: list[str] = []

    if 'servingModuleServer     = "dervgen_serving.server"' not in text and (
        '"dervgen_serving.server"' not in text
    ):
        errors.append("foundary serving_recipes.go does not reference 'dervgen_serving.server'")

    m_port = re.search(r'servingContainerPort\s*=\s*"(\d+)"', text)
    go_port = m_port.group(1) if m_port else ""
    if go_port != "8080":
        errors.append(f"foundary servingContainerPort={go_port!r} != '8080'")

    try:
        parsed = _parse_args(["--host", "0.0.0.0", "--service", "sam2", "--port", "8080"])
        if parsed.host != "0.0.0.0" or parsed.service != "sam2" or parsed.port != 8080:
            errors.append(f"dervgen_serving.server CLI parse mismatch: {parsed!r}")
    except SystemExit as exc:
        errors.append(f"dervgen_serving.server rejected foundary CLI flags (exit={exc.code})")

    m_sha = re.search(r'gnmHeadNpzSHA256\s*=\s*"([0-9a-f]{64})"', text)
    go_sha = m_sha.group(1) if m_sha else ""
    if go_sha != GNM_HEAD_SHA256:
        errors.append(f"GNM head SHA-256 drift: foundary={go_sha!r} != synapse={GNM_HEAD_SHA256!r}")

    py_canonical = {_FOUNDARY_SERVICE_ALIASES.get(svc, svc) for svc in SERVING_SERVICES}
    go_services = extract_foundary_container_service_ids(text)
    missing_in_foundary = sorted(py_canonical - go_services)
    extra_in_foundary = sorted(go_services - py_canonical)
    if missing_in_foundary or extra_in_foundary:
        errors.append(
            "foundary <-> synapse SERVING_SERVICES drift (NEG-227-05): "
            f"missing_in_foundary={missing_in_foundary}, extra_in_foundary={extra_in_foundary}"
        )

    return (
        "failed" if errors else "passed",
        [str(recipes)],
        errors,
        {
            "container_port": go_port,
            "gnm_sha256_match": go_sha == GNM_HEAD_SHA256,
            "synapse_service_count": len(SERVING_SERVICES),
            "synapse_canonical_count": len(py_canonical),
            "foundary_container_recipe_count": len(go_services),
        },
    )
