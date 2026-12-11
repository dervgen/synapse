#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Executable cross-repo contract verifier for Synapse v8 (PR-M96-02 / GAP-GUARD-01).

Verifies live wire/schema contracts between ``synapse`` and sibling repositories:
  1. ``aether`` FGPP (15 EXR scalar channels, 34 B/px, Cryptomatte.ID UINT32 non-filtered)
  2. ``aether`` StyleProfile (schema_version == "2.1.0", ACEScg colorspace)
  3. ``foundary`` serving recipes (``dervgen_serving.server`` module, CLI flags, port 8080, GNM SHA-256)
  4. ``render-farm`` JobBundle ClosureType enum & ``SynapseWorkerExecutor`` registration
  5. ``asset-vault`` visual embedding model names (``clip-vit-base-patch32``, ``dinov2-vitb14``)
  6. ``tecton`` ``CommandIR`` TypeScript fields aligned with ``to_tecton_command_group_ir()``

Exit codes (deterministic Synapse CLI contract):
  - ``0``: All checked sibling contracts passed (missing siblings skipped unless ``--require-siblings``)
  - ``10``: One or more cross-repo contract drift violations detected
  - ``20``: One or more required sibling repositories/files are missing (``--require-siblings``)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))


@dataclass(frozen=True)
class ContractCheckResult:
    """Outcome of one cross-repo contract check."""

    check_id: str
    repo: str
    status: str  # "passed" | "failed" | "skipped"
    files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "repo": self.repo,
            "status": self.status,
            "files": self.files,
            "errors": self.errors,
            "details": self.details,
        }


def _check_aether_fgpp(siblings_root: Path) -> ContractCheckResult:
    header = siblings_root / "aether" / "fgpp" / "include" / "aether" / "fgpp" / "fgpp_types.h"
    if not header.is_file():
        return ContractCheckResult("aether_fgpp", "aether", "skipped", [str(header)])

    from synapse.fgpp.schema import FGPP_BYTES_PER_PIXEL, FGPP_CHANNEL_SPECS, FGPP_NUM_CHANNELS

    text = header.read_text(encoding="utf-8")
    errors: list[str] = []

    py_channels = {name for name, _, _ in FGPP_CHANNEL_SPECS}
    cpp_channels = set(
        re.findall(r'\{\s*"([A-Za-z0-9_]+\.[A-Za-z0-9_]+)"\s*,\s*ChannelNames::', text)
    )
    if len(py_channels) != FGPP_NUM_CHANNELS:
        errors.append(
            f"Synapse FGPP_CHANNEL_SPECS count {len(py_channels)} != FGPP_NUM_CHANNELS ({FGPP_NUM_CHANNELS})"
        )
    if cpp_channels != py_channels:
        missing_in_cpp = sorted(py_channels - cpp_channels)
        extra_in_cpp = sorted(cpp_channels - py_channels)
        errors.append(
            f"FGPP 15ch drift: missing_in_aether={missing_in_cpp}, extra_in_aether={extra_in_cpp}"
        )
    if (
        '{"Cryptomatte.ID", ChannelNames::kCryptomatteId, 0u, PixelType::kUint32, false}'
        not in text
    ):
        errors.append(
            "aether fgpp_types.h missing non-filtered UINT32 Cryptomatte.ID specification"
        )
    if FGPP_BYTES_PER_PIXEL != 34:
        errors.append(f"Synapse FGPP_BYTES_PER_PIXEL={FGPP_BYTES_PER_PIXEL} != 34")

    return ContractCheckResult(
        check_id="aether_fgpp",
        repo="aether",
        status="failed" if errors else "passed",
        files=[str(header)],
        errors=errors,
        details={"channel_count": len(cpp_channels), "bytes_per_pixel": FGPP_BYTES_PER_PIXEL},
    )


def _check_aether_style(siblings_root: Path) -> ContractCheckResult:
    header = siblings_root / "aether" / "style" / "include" / "aether" / "style" / "style_types.h"
    if not header.is_file():
        return ContractCheckResult("aether_style", "aether", "skipped", [str(header)])

    from synapse.style.descriptor import StyleDescriptor
    from synapse.style.profile_mapper import to_aether_style_profile_v21

    text = header.read_text(encoding="utf-8")
    errors: list[str] = []

    m_ver = re.search(r'kCurrentSchemaVersion\s*=\s*"([^"]+)"', text)
    cpp_ver = m_ver.group(1) if m_ver else ""
    m_cs = re.search(r'kCanonicalWorkingColorspace\s*=\s*"([^"]+)"', text)
    cpp_cs = m_cs.group(1) if m_cs else ""

    profile = to_aether_style_profile_v21(StyleDescriptor())
    py_ver = str(profile.get("schema_version", ""))

    if cpp_ver != "2.1.0":
        errors.append(f"aether style_types.h kCurrentSchemaVersion={cpp_ver!r} != '2.1.0'")
    if py_ver != cpp_ver:
        errors.append(
            f"synapse StyleProfile schema_version={py_ver!r} != aether kCurrentSchemaVersion={cpp_ver!r}"
        )
    if cpp_cs != "ACEScg":
        errors.append(f"aether kCanonicalWorkingColorspace={cpp_cs!r} != 'ACEScg'")

    return ContractCheckResult(
        check_id="aether_style",
        repo="aether",
        status="failed" if errors else "passed",
        files=[str(header)],
        errors=errors,
        details={"aether_version": cpp_ver, "synapse_version": py_ver, "colorspace": cpp_cs},
    )


# Canonical serving-name alias documented in dervgen_serving._studio._worker_specs:
# `delight_open` is an alias for `open_delight` (both map to foundary's `open_delight` recipe).
_FOUNDARY_SERVICE_ALIASES: dict[str, str] = {
    "delight_open": "open_delight",
}


def _extract_foundary_container_service_ids(go_text: str) -> set[str]:
    """Extract all `dervgen_serving` container recipe IDs from foundary serving_recipes.go."""
    cleaned = re.sub(r"//[^\n]*", "", go_text)
    const_map: dict[str, str] = {
        m.group(1): m.group(2)
        for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\"([a-z0-9_]+)\"", cleaned)
    }

    found: set[str] = set()
    # 1. Helper calls: new*Recipe("service_id", ...) or new*Recipe(constIdent, ...)
    for m in re.finditer(
        r"\bnew[A-Za-z0-9_]*Recipe\(\s*(?:\"([a-z0-9_]+)\"|([A-Za-z_][A-Za-z0-9_]*))",
        cleaned,
    ):
        literal, ident = m.group(1), m.group(2)
        if literal:
            found.add(literal)
        elif ident and ident in const_map:
            found.add(const_map[ident])

    # 2. RFC 0099 studioRecipeSpec{ id: "service_id", ... }
    for m in re.finditer(r'\bid:\s*"([a-z0-9_]+)"', cleaned):
        found.add(m.group(1))

    # 3. Direct ServingRecipe struct literals with snake_case container IDs or host serving args
    for m in re.finditer(r'ID:\s*"([a-z0-9_]+)"', cleaned):
        found.add(m.group(1))
    for m in re.finditer(
        r'(?:defaultHostServingArgs|containerServingArgs)\(\s*"([a-z0-9_]+)"',
        cleaned,
    ):
        found.add(m.group(1))

    return found


def _check_foundary_serving(siblings_root: Path) -> ContractCheckResult:
    recipes = siblings_root / "foundary" / "internal" / "service" / "serving_recipes.go"
    if not recipes.is_file():
        return ContractCheckResult("foundary_serving", "foundary", "skipped", [str(recipes)])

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

    # Verify CLI invocation flags used by foundary parse cleanly in dervgen_serving.server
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

    # PLAN-0227 PR-227-06 / G227-04 / NEG-227-05:
    # Enforce bidirectional equality between synapse SERVING_SERVICES (43 entries) and
    # foundary container serving recipes in serving_recipes.go.
    py_canonical = {_FOUNDARY_SERVICE_ALIASES.get(svc, svc) for svc in SERVING_SERVICES}
    go_services = _extract_foundary_container_service_ids(text)
    missing_in_foundary = sorted(py_canonical - go_services)
    extra_in_foundary = sorted(go_services - py_canonical)
    if missing_in_foundary or extra_in_foundary:
        errors.append(
            "foundary <-> synapse SERVING_SERVICES drift (NEG-227-05): "
            f"missing_in_foundary={missing_in_foundary}, extra_in_foundary={extra_in_foundary}"
        )

    return ContractCheckResult(
        check_id="foundary_serving",
        repo="foundary",
        status="failed" if errors else "passed",
        files=[str(recipes)],
        errors=errors,
        details={
            "container_port": go_port,
            "gnm_sha256_match": go_sha == GNM_HEAD_SHA256,
            "synapse_service_count": len(SERVING_SERVICES),
            "synapse_canonical_count": len(py_canonical),
            "foundary_container_recipe_count": len(go_services),
        },
    )


def _check_render_farm(siblings_root: Path) -> ContractCheckResult:
    rf_root = siblings_root / "render-farm"
    models_go = rf_root / "internal" / "domain" / "models.go"
    dag_go = rf_root / "internal" / "domain" / "dag.go"
    registry_go = rf_root / "internal" / "worker" / "executor" / "default_registry.go"
    req_files = [models_go, dag_go, registry_go]
    if not all(p.is_file() for p in req_files):
        return ContractCheckResult(
            "render_farm_closure", "render-farm", "skipped", [str(p) for p in req_files]
        )

    from synapse.pipeline.manifest import ClosureType

    models_txt = models_go.read_text(encoding="utf-8")
    registry_txt = registry_go.read_text(encoding="utf-8")
    errors: list[str] = []

    go_closures = set(re.findall(r'Closure\w+\s+ClosureType\s*=\s*"([^"]+)"', models_txt))
    py_closures = {ct.value for ct in ClosureType}
    missing_in_rf = sorted(py_closures - go_closures)
    if missing_in_rf:
        errors.append(f"render-farm models.go missing Synapse ClosureTypes: {missing_in_rf}")

    if 'TaskTypeSynapseWorker         TaskType = "synapse_worker"' not in models_txt and (
        'TaskType = "synapse_worker"' not in models_txt
    ):
        errors.append("render-farm models.go missing TaskType 'synapse_worker'")

    if "&SynapseWorkerExecutor{" not in registry_txt:
        errors.append("render-farm default_registry.go does not register SynapseWorkerExecutor")

    return ContractCheckResult(
        check_id="render_farm_closure",
        repo="render-farm",
        status="failed" if errors else "passed",
        files=[str(p) for p in req_files],
        errors=errors,
        details={
            "synapse_closures": len(py_closures),
            "render_farm_closures": len(go_closures),
        },
    )


def _check_asset_vault(siblings_root: Path) -> ContractCheckResult:
    av_root = siblings_root / "asset-vault"
    proc_go = av_root / "internal" / "handler" / "processing.go"
    vs_go = av_root / "internal" / "handler" / "visual_search.go"
    if not (proc_go.is_file() and vs_go.is_file()):
        return ContractCheckResult(
            "asset_vault_embeddings",
            "asset-vault",
            "skipped",
            [str(proc_go), str(vs_go)],
        )

    proc_txt = proc_go.read_text(encoding="utf-8")
    vs_txt = vs_go.read_text(encoding="utf-8")
    combined = proc_txt + "\n" + vs_txt
    errors: list[str] = []

    for required_model in ("clip-vit-base-patch32", "dinov2-vitb14"):
        if required_model not in combined:
            errors.append(
                f"asset-vault handlers missing canonical embedding model {required_model!r}"
            )

    return ContractCheckResult(
        check_id="asset_vault_embeddings",
        repo="asset-vault",
        status="failed" if errors else "passed",
        files=[str(proc_go), str(vs_go)],
        errors=errors,
        details={"verified_models": ["clip-vit-base-patch32", "dinov2-vitb14"]},
    )


def _check_tecton_command_ir(siblings_root: Path) -> ContractCheckResult:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from tools._cross_repo_ext_checks import check_tecton_command_ir

    status, files, errors, details = check_tecton_command_ir(siblings_root)
    return ContractCheckResult("tecton_command_ir", "tecton", status, files, errors, details)


def _run_ext_check(
    check_id: str, repo: str, fn_name: str, siblings_root: Path
) -> ContractCheckResult:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    import tools._cross_repo_ext_checks as ext

    status, files, errors, details = getattr(ext, fn_name)(siblings_root)
    return ContractCheckResult(check_id, repo, status, files, errors, details)


def _default_siblings_root() -> Path:
    parent = _REPO_ROOT.parent
    return (
        parent.parent
        if parent.name == "worktrees" and (parent.parent / "aether").is_dir()
        else parent
    )


def run_verification(
    *,
    siblings_root: Path | None = None,
    require_siblings: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Run all cross-repo contract verifiers and return ``(exit_code, report)``."""
    root = siblings_root.resolve() if siblings_root is not None else _default_siblings_root()
    checks = [
        _check_aether_fgpp(root),
        _check_aether_style(root),
        _check_foundary_serving(root),
        _check_render_farm(root),
        _check_asset_vault(root),
        _check_tecton_command_ir(root),
        _run_ext_check(
            "rfc0077_blueprint_3repo", "aether+forgekit", "check_rfc0077_blueprint_three_repo", root
        ),
        _run_ext_check(
            "rfc0078_wgp_4repo",
            "wgp+aether+forgekit+asset-forge",
            "check_rfc0078_wgp_four_repo",
            root,
        ),
        _run_ext_check(
            "fulgur_scene_ir_splat", "fulgur+aether", "check_fulgur_scene_ir_and_splat", root
        ),
        _run_ext_check(
            "caelum_core_metrics_ocio", "caelum-core", "check_caelum_core_metrics_and_ocio", root
        ),
        _run_ext_check(
            "asset_vault_rfc0128_hmac", "asset-vault", "check_asset_vault_rfc0128_hmac", root
        ),
    ]

    failed = [c for c in checks if c.status == "failed"]
    skipped = [c for c in checks if c.status == "skipped"]
    passed = [c for c in checks if c.status == "passed"]

    exit_code = 0
    if failed:
        exit_code = 10
    elif require_siblings and skipped:
        exit_code = 20

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "siblings_root": str(root),
        "require_siblings": require_siblings,
        "status": "ok"
        if exit_code == 0
        else ("missing_siblings" if exit_code == 20 else "drift_detected"),
        "exit_code": exit_code,
        "summary": {
            "total": len(checks),
            "passed": len(passed),
            "failed": len(failed),
            "skipped": len(skipped),
        },
        "checks": [c.to_dict() for c in checks],
    }
    if exit_code == 10:
        report["agent_fix_hint"] = (
            "Cross-repo contract drift detected; inspect 'checks[].errors' and align synapse with sibling SSOTs."
        )
    elif exit_code == 20:
        report["agent_fix_hint"] = (
            "One or more sibling repositories are missing under siblings_root; "
            "pass --siblings-root <dir> or omit --require-siblings in single-repo CI."
        )
    return exit_code, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="verify_cross_repo_contracts",
        description="Verify live wire/schema contracts between synapse and sibling DervGen repos.",
    )
    parser.add_argument(
        "--siblings-root",
        type=Path,
        default=None,
        help="Parent directory containing sibling repos (default: parent of synapse repo).",
    )
    parser.add_argument(
        "--require-siblings",
        action="store_true",
        default=False,
        help="Fail with ExitCode 20 if any sibling repo file is missing.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit pure JSON report to stdout.",
    )
    args = parser.parse_args(argv)
    code, report = run_verification(
        siblings_root=args.siblings_root,
        require_siblings=args.require_siblings,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[verify_cross_repo_contracts] status={report['status']} "
            f"passed={report['summary']['passed']}/{report['summary']['total']} "
            f"failed={report['summary']['failed']} skipped={report['summary']['skipped']}"
        )
        for chk in report["checks"]:
            print(f"  - {chk['check_id']} ({chk['repo']}): {chk['status']}")
            for err in chk["errors"]:
                print(f"      ERROR: {err}")
    return code


if __name__ == "__main__":
    sys.exit(main())
