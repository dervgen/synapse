"""Prepare RFC 0063 Benchmark Assets for Local Dev, CI, and Google Colab.

Implements the multi-store data staging specification aligned with:
- ``all-overview/architecture/resources.md`` (Local NAS / DERVGEN_OPEN_DATA / Google Drive SSOT)
- ``all-overview/rfcs/0062-lightweight-asset-distribution-and-dual-track-fallback.md`` (L-Asset)
- ``workenv/google-colab/benchmarks.json`` (RFC 0063 Benchmark Dataset Registry)

Supported Sources:
1. Local Workstation Fast-Path: Stages canonical scans, Objaverse GLBs, Poly Haven
   PBR objects, and Mixamo character animations from ``DERVGEN_OPEN_DATA`` or ``--source-root``.
2. Cloud / Colab / Linux Fallback: Downloads standardized starter suite from Hugging Face
   and GitHub raw repositories with SHA-256 integrity validation.
3. Procedural Synthetic Smoke Mode: If local/remote data is absent and ``--allow-synthetic-smoke``
   is explicitly requested, generates canonical calibration geometry for smoke tests.

Safety Contract:
- Resolves relative paths strictly against ``--target-dir`` to prevent ``ValueError`` on
  external / Colab mounts (/content/datasets/...).
- Writes output manifest to ``<target-dir>/staged_manifest.json`` by default, preventing
  accidental overwrite of repository-controlled ``data/manifests/benchmark_assets_manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from synapse.bench._staging.local_staging import (
    DEFAULT_BENCHMARK_DIR,
    DEFAULT_LOCAL_OPEN_DATA,
    TIER_ALIASES,
    stage_e2e_recon_rig_bench,
    stage_from_local_open_data,
    stage_vbench_prompts,
)
from synapse.bench._staging.orchestrator import (
    stage_external_scenarios,
)
from synapse.bench._staging.remote_staging import (
    stage_from_remote_huggingface,
    stage_procedural_synthetic,
)
from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare RFC 0063 Benchmark Datasets for Synapse (RFC 0062 Compliant)"
    )
    parser.add_argument(
        "--tier",
        choices=[
            "starter",
            "starter_dev",
            "standard",
            "standard_eval",
            "full",
            "full_industrial",
            "e2e",
            "e2e_recon_rig",
        ],
        default="starter_dev",
        help="Scale tier: starter_dev, standard_eval, full_industrial, or e2e_recon_rig (PLAN-0141)",
    )
    parser.add_argument(
        "--tier-git-only",
        action="store_true",
        help="Filter E2E-ReconRig-Bench datasets to Tier-Git permissive SPDX licenses only",
    )
    parser.add_argument(
        "--training-blocklist",
        type=Path,
        default=None,
        help="Optional JSON/text file of training-set SHA-256 digests for anti-contamination check",
    )
    parser.add_argument(
        "--target-dir",
        "--output-dir",
        dest="target_dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Target output directory (defaults to data/benchmarks)",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="Path to authoritative open_data root (overrides DERVGEN_OPEN_DATA)",
    )
    parser.add_argument(
        "--mirror-url",
        type=str,
        default=None,
        help="Optional mirror base URL for external scenario asset staging (e.g. http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="Output path for integrity manifest (defaults to <target-dir>/staged_manifest.json)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-staging even if files exist with matching size",
    )
    parser.add_argument(
        "--dataset",
        choices=["gso", "abo", "omniobject3d", "thingi10k", "all"],
        default=None,
        help="Stage or verify external scenario dataset collection (gso, abo, omniobject3d, thingi10k, all)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify staged external scenario assets against pinned SHA-256 digests (read-only; exit 20 on tamper/missing)",
    )
    parser.add_argument(
        "--require-pinned-sha256",
        action="store_true",
        help="Fail closed (exit 20) if an external asset lacks a pinned 64-hex SHA-256 digest",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Emit offline external dataset manifest from built-in scenario catalogue without downloads",
    )
    parser.add_argument(
        "--offline-fallback",
        action="store_true",
        help="Resolve external dataset scenarios cleanly using offline procedural fallbacks",
    )
    parser.add_argument(
        "--allow-synthetic-smoke",
        action="store_true",
        help="Allow procedural smoke models when local/remote assets are absent",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results in machine-readable JSON format",
    )
    args = parser.parse_args()

    tier_canonical = TIER_ALIASES.get(args.tier, "starter_dev")
    target_dir = args.target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    # PLAN-0141 E2E-ReconRig-Bench dedicated staging path
    if tier_canonical == "e2e_recon_rig":
        blocklist: set[str] | None = None
        if args.training_blocklist is not None and args.training_blocklist.is_file():
            raw_bl = args.training_blocklist.read_text(encoding="utf-8").strip()
            if raw_bl.startswith("[") or raw_bl.startswith("{"):
                parsed = json.loads(raw_bl)
                blocklist = set(parsed if isinstance(parsed, list) else parsed.get("sha256s", []))
            else:
                blocklist = {ln.strip() for ln in raw_bl.splitlines() if ln.strip()}
        try:
            e2e_manifest = stage_e2e_recon_rig_bench(
                target_dir,
                source_root=args.source_root.resolve() if args.source_root else None,
                tier_git_only=bool(args.tier_git_only),
                training_blocklist_sha256s=blocklist,
                allow_synthetic_smoke=bool(args.allow_synthetic_smoke),
            )
        except (AssetNotFoundError, ValueError) as exc:
            code = getattr(exc, "exit_code", 20 if isinstance(exc, AssetNotFoundError) else 10)
            if args.json:
                sys.stdout.write(
                    (
                        str(
                            json.dumps(
                                {"status": "error", "exit_code": int(code), "error": str(exc)}
                            )
                        )
                    )
                    + "\n"
                )
            else:
                sys.stderr.write((f"Error: {exc}") + "\n")
            return int(code)
        if args.json:
            sys.stdout.write((str(json.dumps({"status": "ok", **e2e_manifest}, indent=2))) + "\n")
        else:
            sys.stdout.write(
                (
                    f"[prepare_benchmark_assets] Staged {e2e_manifest['total_assets']} E2E-ReconRig-Bench assets."
                )
                + "\n"
            )
        return 0

    # Fast deterministic path for external dataset manifest inspection or offline fallback
    if getattr(args, "manifest_only", False) or getattr(args, "offline_fallback", False):
        from synapse.bench.registry import AssetRegistry
        from synapse.bench.scenario import EXTERNAL_ASSET_SOURCES, list_scenarios

        dataset_filter = args.dataset or "all"
        ext_scenarios = [
            s
            for s in list_scenarios()
            if s.asset.source in EXTERNAL_ASSET_SOURCES
            and (dataset_filter == "all" or s.asset.source.value == dataset_filter)
        ]
        registry = AssetRegistry()
        ext_records: list[dict[str, Any]] = []
        for s in ext_scenarios:
            rec: dict[str, Any] = {
                "scenario_id": s.id,
                "source": s.asset.source.value,
                "asset_id": s.asset.id,
                "url": s.asset.url,
                "mirror_urls": list(s.asset.mirror_urls),
                "sha256": s.asset.sha256,
                "license": s.asset.license,
                "dataset_category": s.asset.dataset_category,
                "fallback_procedural": s.asset.fallback_procedural,
                "up_axis": s.asset.up_axis,
            }
            if getattr(args, "offline_fallback", False):
                resolved_path, meta = registry.resolve_with_metadata(s.asset)
                rec["resolved_path"] = str(resolved_path)
                rec["fallback_used"] = bool(meta.get("fallback_used", False))
            ext_records.append(rec)

        manifest_path = (
            args.manifest_out.resolve()
            if args.manifest_out
            else target_dir / "external_datasets_manifest.json"
        )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": "1.0.0",
            "rfc": "RFC-0063",
            "dataset_filter": dataset_filter,
            "mode": "offline_fallback"
            if getattr(args, "offline_fallback", False)
            else "manifest_only",
            "count": len(ext_records),
            "scenarios": ext_records,
        }
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if args.json:
            sys.stdout.write(
                (
                    str(
                        json.dumps(
                            {"status": "ok", "manifest": str(manifest_path), **payload}, indent=2
                        )
                    )
                )
                + "\n"
            )
        else:
            sys.stdout.write(
                (
                    f"[prepare_benchmark_assets] Wrote {len(ext_records)} external scenarios to {manifest_path}"
                )
                + "\n"
            )
        return 0

    # Real deterministic staging & verification path for 10 Synapse-Bench external scenarios
    if args.dataset is not None or args.verify or args.mirror_url:
        dataset_filter = args.dataset or "all"
        try:
            if args.verify and not args.mirror_url and not args.source_root:
                ext_result = stage_external_scenarios(
                    dataset_filter,
                    target_dir,
                    verify_only=True,
                    manifest_out=args.manifest_out,
                    require_pinned_sha256=bool(args.require_pinned_sha256),
                    verbose=not args.json,
                )
            else:
                ext_result = stage_external_scenarios(
                    dataset_filter,
                    target_dir,
                    mirror_base_url=args.mirror_url,
                    source_root=args.source_root.resolve() if args.source_root else None,
                    verify_only=False,
                    force=bool(args.force),
                    manifest_out=args.manifest_out,
                    require_pinned_sha256=bool(args.require_pinned_sha256),
                    verbose=not args.json,
                )
                if args.verify:
                    ext_result = stage_external_scenarios(
                        dataset_filter,
                        target_dir,
                        verify_only=True,
                        manifest_out=args.manifest_out,
                        require_pinned_sha256=bool(args.require_pinned_sha256),
                        verbose=not args.json,
                    )
        except (AssetNotFoundError, ContractValidationError, ValueError) as exc:
            exit_code = int(
                getattr(exc, "exit_code", 20 if isinstance(exc, AssetNotFoundError) else 10)
            )
            hint = getattr(
                exc,
                "agent_fix_hint",
                "Run: python scripts/prepare_benchmark_assets.py --dataset all --verify",
            )
            if args.json:
                sys.stdout.write(
                    (
                        str(
                            json.dumps(
                                {
                                    "status": "error",
                                    "exit_code": exit_code,
                                    "error": str(exc),
                                    "agent_fix_hint": hint,
                                },
                                indent=2,
                            )
                        )
                    )
                    + "\n"
                )
            else:
                sys.stderr.write((f"Error: {exc}") + "\n")
            return exit_code

        if args.json:
            sys.stdout.write((str(json.dumps({"status": "ok", **ext_result}, indent=2))) + "\n")
        else:
            if ext_result.get("mode") == "verify":
                sys.stdout.write(
                    (
                        f"[prepare_benchmark_assets] Verified {ext_result['verified_count']}/"
                        f"{ext_result['total_expected']} external scenario assets under {ext_result['external_root']}"
                    )
                    + "\n"
                )
            else:
                sys.stdout.write(
                    (
                        f"[prepare_benchmark_assets] Staged {ext_result['staged_count']} external "
                        f"scenario assets to {ext_result['external_root']}"
                    )
                    + "\n"
                )
        return 0

    source_root = args.source_root.resolve() if args.source_root else DEFAULT_LOCAL_OPEN_DATA

    if not args.json:
        sys.stdout.write(
            ("======================================================================") + "\n"
        )
        sys.stdout.write(
            (">>> Synapse RFC 0063 Benchmark Dataset Preparation (RFC 0062 compliant)") + "\n"
        )
        sys.stdout.write((f">>> Tier: {tier_canonical}") + "\n")
        sys.stdout.write((f">>> Target Directory: {target_dir}") + "\n")
        sys.stdout.write((f">>> Source Root: {source_root}") + "\n")
        sys.stdout.write(
            ("======================================================================") + "\n"
        )

    all_records: list[dict[str, Any]] = []

    # 1. Stage VBench Prompts (all 16 dimensions)
    vbench_records = stage_vbench_prompts(target_dir / "vbench_prompts", target_dir)
    all_records.extend(vbench_records)

    verbose = not args.json

    # 2. Stage from local authoritative open_data if present
    if source_root.exists() and (source_root / "04_3d_meshes").exists():
        if verbose:
            sys.stdout.write(
                (f"\n>>> [Fast-Path] Staging authoritative assets from {source_root}") + "\n"
            )
        local_records = stage_from_local_open_data(
            target_dir, source_root, tier_canonical, args.force, verbose=verbose
        )
        all_records.extend(local_records)

    # 3. Stage from remote HuggingFace / mirror fallback only if local 3D assets weren't already staged
    has_local_3d = any(
        r["category"] in ("3d_reconstruction", "3d_reconstruction_pbr") for r in all_records
    )
    if not has_local_3d or args.force:
        try:
            remote_records = stage_from_remote_huggingface(
                target_dir,
                tier_canonical,
                args.force,
                verbose=verbose,
                allow_synthetic_smoke=args.allow_synthetic_smoke,
            )
            all_records.extend(remote_records)
        except (AssetNotFoundError, BackendUnavailableError, ValueError) as exc:
            err_msg = str(exc)
            exit_code = getattr(exc, "exit_code", 20)
            # BackendUnavailableError (30) is non-fatal for local-only dev:
            # skip remote assets and proceed if local/synthetic assets exist
            if isinstance(exc, BackendUnavailableError):
                if not args.json:
                    sys.stderr.write((f"  ⚠️  Skipping remote HuggingFace assets: {err_msg}") + "\n")
            else:
                if args.json:
                    sys.stdout.write(
                        (
                            str(
                                json.dumps(
                                    {
                                        "status": "error",
                                        "exit_code": int(exit_code),
                                        "error": err_msg,
                                        "agent_fix_hint": getattr(
                                            exc,
                                            "agent_fix_hint",
                                            "Verify asset integrity and redownload.",
                                        ),
                                    }
                                )
                            )
                        )
                        + "\n"
                    )
                else:
                    sys.stderr.write((f"❌ Error: {err_msg}") + "\n")
                return int(exit_code)

    # 4. Fail-closed check: if only VBench prompts staged and no 3D meshes staged
    has_3d_meshes = any(
        r["category"] in ("3d_reconstruction", "3d_reconstruction_pbr") for r in all_records
    )
    if not has_3d_meshes:
        if args.allow_synthetic_smoke:
            if not args.json:
                sys.stdout.write(
                    (
                        "\n>>> [--allow-synthetic-smoke] Generating procedural calibration geometry..."
                    )
                    + "\n"
                )
            smoke_records = stage_procedural_synthetic(target_dir)
            all_records.extend(smoke_records)
        else:
            err_msg = (
                f"No authoritative 3D benchmark assets staged. Local open_data not found at '{source_root}' "
                "and remote assets are unavailable. Provide --source-root, set DERVGEN_OPEN_DATA, "
                "or pass --allow-synthetic-smoke for minimal CI smoke testing."
            )
            if args.json:
                sys.stdout.write(
                    (
                        str(
                            json.dumps(
                                {
                                    "status": "error",
                                    "exit_code": 20,
                                    "error": err_msg,
                                    "agent_fix_hint": "Specify --source-root <path> or pass --allow-synthetic-smoke",
                                }
                            )
                        )
                    )
                    + "\n"
                )
            else:
                sys.stderr.write((f"❌ Error: {err_msg}") + "\n")
            return 20

    # 5. Write Manifest
    manifest_path = (
        args.manifest_out.resolve() if args.manifest_out else target_dir / "staged_manifest.json"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    total_bytes = sum(r["size_bytes"] for r in all_records)
    manifest_data = {
        "version": "1.0.0",
        "rfc": "RFC-0063",
        "tier": tier_canonical,
        "total_assets": len(all_records),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "assets": all_records,
    }

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    if args.json:
        sys.stdout.write(
            (
                str(
                    json.dumps(
                        {
                            "status": "ok",
                            "tier": tier_canonical,
                            "target_dir": str(target_dir),
                            "manifest": str(manifest_path),
                            "total_assets": len(all_records),
                            "total_size_mb": round(total_bytes / (1024 * 1024), 2),
                        },
                        indent=2,
                    )
                )
            )
            + "\n"
        )
    else:
        sys.stdout.write(
            ("\n======================================================================") + "\n"
        )
        sys.stdout.write((" Benchmark Dataset Staging Complete!") + "\n")
        sys.stdout.write((f"   Total Staged Files: {len(all_records)}") + "\n")
        sys.stdout.write((f"   Total Size: {total_bytes / (1024 * 1024):.2f} MB") + "\n")
        sys.stdout.write((f"   Integrity Manifest: {manifest_path}") + "\n")
        sys.stdout.write(
            ("======================================================================") + "\n"
        )

    return 0
