#!/usr/bin/env python3
"""Fetch, normalize, verify SPDX/SimHash64, and stage ReconBench-v1 GT 3D assets (PR-RB04 / PR-M89-04).

Supports:
  - ``--procedural-only``: zero-network deterministic generation of canonical Tier-A/F
    and procedural fallback GT meshes for CI / PR Fast Gate.
  - ``--source-root``: stage high-quality curated GT meshes (plus optional views & orbit videos)
    from local NAS / open_data.
  - ``--drive-root``: pull curated GT meshes (plus optional views & orbit videos) from Google
    Drive SSOT via ``rclone``.
  - ``--verify``: strictly read-only SHA-256 verification that NEVER mutates manifests or
    catalogs and exits with ``ExitCode 20`` on any missing file or hash mismatch (``NEG-M89-04``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.recon_bench import (
    ALLOWED_RECON_BENCH_SPDX,
    ReconBenchAsset,
    ReconBenchManifest,
    ReconBenchSuiteMode,
)
from synapse.bench.whitebox_rig import generate_recon_bench_procedural_mesh
from synapse.errors import AssetNotFoundError, ContractValidationError, ExitCode, SynapseError
from synapse.metrics.recon_fidelity import compute_geometry_simhash64

DEFAULT_CATALOG_PATH = REPO_ROOT / "benchmarks" / "recon_bench" / "gt_asset_catalog.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_obj_mesh(path: Path, verts: np.ndarray, faces: np.ndarray) -> Path:
    """Write a canonical Wavefront OBJ mesh (zero external dependencies)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# ReconBench-v1 canonical Y-up Y_min=0 GT mesh\n"]
    for v in np.asarray(verts, dtype=np.float64):
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    for f in np.asarray(faces, dtype=np.int64):
        lines.append(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _rclone_base_cmd(rclone_config: Path | None) -> list[str]:
    cmd = ["rclone"]
    if rclone_config is not None:
        cmd.extend(["--config", str(rclone_config)])
    return cmd


def _stage_views_external(
    asset: ReconBenchAsset,
    output_dir: Path,
    *,
    source_root: Path | None,
    drive_root: str | None,
    rclone_config: Path | None,
) -> None:
    """Copy or rclone rendered multi-view directories for *asset* when ``--include-views`` is set."""
    if not asset.views_dir_relpath:
        return
    if source_root is not None:
        src_views = source_root / asset.views_dir_relpath
        if not src_views.is_dir():
            raise AssetNotFoundError(
                f"Missing source views directory for '{asset.asset_id}': {src_views}",
                agent_fix_hint="Generate views via build_recon_bench_dataset.py or omit --include-views.",
            )
        dst_views = output_dir / asset.views_dir_relpath
        shutil.copytree(src_views, dst_views, dirs_exist_ok=True)
        if asset.eval_views_dir_relpath:
            src_eval = source_root / asset.eval_views_dir_relpath
            if src_eval.is_dir():
                shutil.copytree(
                    src_eval, output_dir / asset.eval_views_dir_relpath, dirs_exist_ok=True
                )
    elif drive_root:
        base_drive = drive_root.rstrip("/")
        dst_views = output_dir / asset.views_dir_relpath
        dst_views.mkdir(parents=True, exist_ok=True)
        cmd = [
            *_rclone_base_cmd(rclone_config),
            "copy",
            f"{base_drive}/{asset.views_dir_relpath}",
            str(dst_views),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise AssetNotFoundError(
                f"rclone views copy failed for '{asset.asset_id}': {proc.stderr.strip()}",
                agent_fix_hint="Verify rclone credentials and views path on Drive.",
            )


def _stage_video_external(
    asset: ReconBenchAsset,
    output_dir: Path,
    *,
    source_root: Path | None,
    drive_root: str | None,
    rclone_config: Path | None,
) -> tuple[str, str]:
    """Copy or rclone orbit turntable video for *asset* when ``--include-videos`` is set."""
    vid_rel = asset.orbit_video_relpath or f"videos/{asset.asset_id}_orbit_60f.mp4"
    out_vid = output_dir / vid_rel
    if source_root is not None:
        src_vid = source_root / vid_rel
        if not src_vid.is_file():
            alt_vid = source_root / Path(vid_rel).name
            if alt_vid.is_file():
                src_vid = alt_vid
        if not src_vid.is_file():
            raise AssetNotFoundError(
                f"Missing source orbit video for '{asset.asset_id}': {src_vid}",
                agent_fix_hint="Generate orbit videos via build_recon_bench_dataset.py or omit --include-videos.",
            )
        out_vid.parent.mkdir(parents=True, exist_ok=True)
        out_vid.write_bytes(src_vid.read_bytes())
    elif drive_root:
        out_vid.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            *_rclone_base_cmd(rclone_config),
            "copyto",
            f"{drive_root.rstrip('/')}/{vid_rel}",
            str(out_vid),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise AssetNotFoundError(
                f"rclone orbit video copy failed for '{asset.asset_id}': {proc.stderr.strip()}",
                agent_fix_hint="Verify rclone credentials and videos path on Drive.",
            )
    sha = _sha256_file(out_vid) if out_vid.is_file() else asset.orbit_video_sha256
    return vid_rel, sha


def stage_recon_bench_assets(
    catalog_path: Path,
    output_dir: Path,
    *,
    procedural_only: bool = False,
    source_root: Path | None = None,
    drive_root: str | None = None,
    rclone_config: Path | None = None,
    include_views: bool = False,
    include_videos: bool = False,
) -> ReconBenchManifest:
    """Stage GT assets from catalog into *output_dir* and return a SHA256-verified manifest."""
    if not catalog_path.is_file():
        raise AssetNotFoundError(
            f"ReconBench GT catalog not found: {catalog_path}",
            agent_fix_hint="Pass --catalog benchmarks/recon_bench/gt_asset_catalog.json.",
        )
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    entries = raw.get("assets")
    if not isinstance(entries, list) or not entries:
        raise ContractValidationError(f"Catalog '{catalog_path}' has no 'assets' entries.")

    gt_dir = output_dir / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)

    staged_assets: list[ReconBenchAsset] = []
    for item in entries:
        asset = ReconBenchAsset.from_dict(item)
        if asset.commercial_allowed and asset.license_spdx not in ALLOWED_RECON_BENCH_SPDX:
            raise ContractValidationError(
                f"Catalog asset '{asset.asset_id}' violates SPDX whitelist ({asset.license_spdx})."
            )

        out_rel = asset.gt_mesh_relpath or f"gt/{asset.asset_id}_{asset.name}.obj"
        out_path = output_dir / out_rel
        simhash = asset.simhash64
        orbit_rel = asset.orbit_video_relpath or f"videos/{asset.asset_id}_orbit_60f.mp4"
        orbit_sha = asset.orbit_video_sha256

        use_external = (not procedural_only) and (source_root is not None or bool(drive_root))
        if use_external and source_root is not None:
            src_cand = source_root / out_rel
            if not src_cand.is_file():
                alt_cand = source_root / Path(out_rel).name
                if alt_cand.is_file():
                    src_cand = alt_cand
            if not src_cand.is_file():
                raise AssetNotFoundError(
                    f"Missing source GT asset for '{asset.asset_id}': {src_cand}",
                    agent_fix_hint="Stage source assets in --source-root or pass --procedural-only.",
                )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(src_cand.read_bytes())
        elif use_external and drive_root:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            remote_name = (
                Path(out_rel).name if drive_root.rstrip("/").endswith("gt_hires_v2") else out_rel
            )
            cmd = [
                *_rclone_base_cmd(rclone_config),
                "copyto",
                f"{drive_root.rstrip('/')}/{remote_name}",
                str(out_path),
            ]
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if proc.returncode != 0:
                raise AssetNotFoundError(
                    f"rclone failed for '{asset.asset_id}': {proc.stderr.strip()}",
                    agent_fix_hint="Verify rclone credentials and Drive path.",
                )
        elif procedural_only or asset.source_kind == "procedural" or asset.procedural_recipe:
            recipe = asset.procedural_recipe or "chamfer_cube"
            verts, faces = generate_recon_bench_procedural_mesh(
                recipe, metric_height_m=asset.metric_height_m
            )
            if out_path.suffix.lower() != ".obj":
                out_path = out_path.with_suffix(".obj")
                out_rel = str(out_path.relative_to(output_dir)).replace("\\", "/")
            write_obj_mesh(out_path, verts, faces)
            simhash = compute_geometry_simhash64(verts, faces)

        if use_external and include_views:
            _stage_views_external(
                asset,
                output_dir,
                source_root=source_root,
                drive_root=drive_root,
                rclone_config=rclone_config,
            )
        if use_external and include_videos:
            orbit_rel, orbit_sha = _stage_video_external(
                asset,
                output_dir,
                source_root=source_root,
                drive_root=drive_root,
                rclone_config=rclone_config,
            )

        sha = _sha256_file(out_path) if out_path.is_file() else asset.gt_mesh_sha256
        d = asset.to_dict()
        d["gt_mesh_relpath"] = out_rel
        d["gt_mesh_sha256"] = sha
        d["orbit_video_relpath"] = orbit_rel
        d["orbit_video_sha256"] = orbit_sha
        d["simhash64"] = simhash
        staged_assets.append(ReconBenchAsset.from_dict(d))

    manifest = ReconBenchManifest(
        version=str(raw.get("version", "1.0.0")),
        drive_root=str(raw.get("drive_root", "gdrive:dervgen/data/benchmarks/recon_bench_v1")),
        default_renderer=raw.get("default_renderer", "fulgur"),
        default_shading=raw.get("default_shading", "clay_matte"),
        assets=tuple(staged_assets),
    )
    manifest.to_json(output_dir / "manifest_v1.json")
    return manifest


def verify_recon_bench_assets(
    manifest_path: Path,
    data_root: Path,
    *,
    suite_mode: ReconBenchSuiteMode = "gpu-weekly-all",
    include_views: bool = False,
    include_videos: bool = False,
) -> dict[str, Any]:
    """Strictly read-only verification of staged ReconBench-v1 assets (``NEG-M89-04``).

    Never modifies *manifest_path*, *data_root*, or any catalog/asset file.
    """
    manifest = ReconBenchManifest.from_json(manifest_path)
    selected = manifest.select_assets(suite_mode)
    if not selected:
        raise AssetNotFoundError(
            f"No ReconBench assets selected for suite_mode={suite_mode!r} in '{manifest_path}'.",
            agent_fix_hint="Pass --mode gpu-weekly-all or verify the manifest contains assets.",
        )

    errors: list[str] = []
    for asset in selected:
        if not asset.gt_mesh_relpath:
            errors.append(f"{asset.asset_id}: empty gt_mesh_relpath (NEG-M89-04)")
        else:
            gp = data_root / asset.gt_mesh_relpath
            if not gp.is_file() or gp.stat().st_size == 0:
                errors.append(f"{asset.asset_id}: missing or empty GT mesh '{gp}' (NEG-M89-04)")
            elif not asset.gt_mesh_sha256:
                errors.append(
                    f"{asset.asset_id}: missing expected gt_mesh_sha256 in manifest (NEG-M89-04)"
                )
            else:
                actual_gt = _sha256_file(gp)
                if actual_gt.lower() != asset.gt_mesh_sha256.lower():
                    errors.append(
                        f"{asset.asset_id}: gt_mesh_sha256 mismatch for '{gp}' "
                        f"(expected={asset.gt_mesh_sha256[:12]} actual={actual_gt[:12]}, NEG-M89-04)"
                    )

        if include_views:
            if not asset.views_dir_relpath:
                errors.append(f"{asset.asset_id}: empty views_dir_relpath (NEG-M89-04)")
            else:
                vp = data_root / asset.views_dir_relpath
                if not vp.is_dir():
                    errors.append(f"{asset.asset_id}: missing views dir '{vp}' (NEG-M89-04)")
                elif not any(p.is_file() for p in vp.iterdir()):
                    errors.append(f"{asset.asset_id}: empty views dir '{vp}' (NEG-M89-04)")

        if include_videos:
            if not asset.orbit_video_relpath:
                errors.append(f"{asset.asset_id}: empty orbit_video_relpath (NEG-M89-04)")
            else:
                ov = data_root / asset.orbit_video_relpath
                if not ov.is_file() or ov.stat().st_size == 0:
                    errors.append(
                        f"{asset.asset_id}: missing or empty orbit video '{ov}' (NEG-M89-04)"
                    )
                elif asset.orbit_video_sha256:
                    actual_vid = _sha256_file(ov)
                    if actual_vid.lower() != asset.orbit_video_sha256.lower():
                        errors.append(
                            f"{asset.asset_id}: orbit_video_sha256 mismatch for '{ov}' "
                            f"(expected={asset.orbit_video_sha256[:12]} "
                            f"actual={actual_vid[:12]}, NEG-M89-04)"
                        )

    passed = len(errors) == 0
    payload: dict[str, Any] = {
        "status": "ok" if passed else "error",
        "exit_code": int(ExitCode.OK) if passed else int(ExitCode.RESOURCE_MISSING),
        "passed": passed,
        "read_only": True,
        "manifest_path": str(manifest_path),
        "data_root": str(data_root),
        "suite_mode": suite_mode,
        "checked_assets": len(selected),
        "include_views": include_views,
        "include_videos": include_videos,
        "errors": errors,
    }
    if not passed:
        payload["agent_fix_hint"] = (
            "Re-stage corrupted or missing ReconBench-v1 assets via "
            "scripts/fetch_recon_bench_assets.py or scripts/build_recon_bench_dataset.py."
        )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage or verify ReconBench-v1 GT 3D assets.")
    parser.add_argument("--catalog", type=Path, default=None)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional explicit manifest path (alias for --catalog during --verify).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"),
        default="gpu-weekly-all",
    )
    parser.add_argument("--procedural-only", action="store_true")
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--drive-root", type=str, default=None)
    parser.add_argument("--rclone-config", type=Path, default=None)
    parser.add_argument(
        "--include-views",
        action="store_true",
        help="Also stage (external) or verify multi-view render directories.",
    )
    parser.add_argument(
        "--include-videos",
        action="store_true",
        help="Also stage (external) or verify 60f turntable orbit videos.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Strictly read-only SHA-256 integrity check (exits 20 on missing/tampered asset).",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.verify:
            staged_manifest = args.output_dir / "manifest_v1.json"
            manifest_path = (
                args.manifest
                or args.catalog
                or (staged_manifest if staged_manifest.is_file() else DEFAULT_CATALOG_PATH)
            )
            report = verify_recon_bench_assets(
                manifest_path,
                args.output_dir,
                suite_mode=args.mode,
                include_views=args.include_views,
                include_videos=args.include_videos,
            )
            if args.json:
                print(json.dumps(report, indent=2))
            elif report["passed"]:
                print(
                    f"Verified {report['checked_assets']} ReconBench-v1 assets (read-only) "
                    f"in {args.output_dir}"
                )
            else:
                print(
                    f"ReconBench-v1 verification failed ({len(report['errors'])} errors): "
                    + "; ".join(report["errors"][:5]),
                    file=sys.stderr,
                )
            return int(report["exit_code"])

        catalog_path = args.manifest or args.catalog or DEFAULT_CATALOG_PATH
        manifest = stage_recon_bench_assets(
            catalog_path,
            args.output_dir,
            procedural_only=args.procedural_only,
            source_root=args.source_root,
            drive_root=args.drive_root,
            rclone_config=args.rclone_config,
            include_views=args.include_views,
            include_videos=args.include_videos,
        )
        payload: dict[str, Any] = {
            "status": "ok",
            "exit_code": int(ExitCode.OK),
            "asset_count": len(manifest.assets),
            "manifest_path": str(args.output_dir / "manifest_v1.json"),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Staged {len(manifest.assets)} ReconBench-v1 GT assets -> {args.output_dir}")
        return int(ExitCode.OK)
    except SynapseError as exc:
        err_payload: dict[str, Any] = {
            "status": "error",
            "exit_code": int(exc.exit_code),
            "error": str(exc),
            "agent_fix_hint": exc.agent_fix_hint
            or "Check manifest path, asset files, and SPDX compliance.",
        }
        if args.json:
            print(json.dumps(err_payload, indent=2))
        else:
            print(f"Error (exit {int(exc.exit_code)}): {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
