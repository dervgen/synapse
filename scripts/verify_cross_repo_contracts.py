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


def _check_foundary_serving(siblings_root: Path) -> ContractCheckResult:
    recipes = siblings_root / "foundary" / "internal" / "service" / "serving_recipes.go"
    if not recipes.is_file():
        return ContractCheckResult("foundary_serving", "foundary", "skipped", [str(recipes)])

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

    return ContractCheckResult(
        check_id="foundary_serving",
        repo="foundary",
        status="failed" if errors else "passed",
        files=[str(recipes)],
        errors=errors,
        details={"container_port": go_port, "gnm_sha256_match": go_sha == GNM_HEAD_SHA256},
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
    ts_file = siblings_root / "tecton" / "packages" / "types" / "src" / "command-ir.ts"
    if not ts_file.is_file():
        return ContractCheckResult("tecton_command_ir", "tecton", "skipped", [str(ts_file)])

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

    return ContractCheckResult(
        check_id="tecton_command_ir",
        repo="tecton",
        status="failed" if errors else "passed",
        files=[str(ts_file)],
        errors=errors,
        details={"checked_ts_fields": len(required_ts_fields)},
    )


def run_verification(
    *,
    siblings_root: Path | None = None,
    require_siblings: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Run all 6 cross-repo contract verifiers and return ``(exit_code, report)``."""
    root = siblings_root.resolve() if siblings_root is not None else _REPO_ROOT.parent
    checks = [
        _check_aether_fgpp(root),
        _check_aether_style(root),
        _check_foundary_serving(root),
        _check_render_farm(root),
        _check_asset_vault(root),
        _check_tecton_command_ir(root),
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
