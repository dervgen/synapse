#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Audit SPDX/SimHash64 provenance, fetch & read-only verify FaceTexBench-v2 Track A / Track B assets.

Supports:
  - ``--verify``: strictly read-only file existence + SHA-256 verification (exits 20 on any missing
    or corrupted Track A or Track B capture file).
  - ``--source-root``: stage Track A/B files from a local NAS or staging directory with SHA-256 check.
  - ``--drive-root``: pull Track A/B files from Google Drive SSOT via ``rclone copyto``.
  - ``--stage-offline-bundles``: materialize deterministic Track A procedural smoke bundles under
    ``<output-dir>/track_a/<asset_id>/`` matching ``manifest_v2.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal, cast

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from synapse.bench.face_tex_ablation import (
    FaceTexBenchAssetV2,
    FaceTexBenchManifestV2,
    FaceTexTrack,
)
from synapse.bench.face_tex_bench import (
    FaceTexBenchSuiteMode,
    _validate_safe_relpath,
    face_tex_asset_seed,
)
from synapse.bench.face_tex_rig import build_gt_facial_head, render_face_benchmark_bundle
from synapse.errors import AssetNotFoundError, ContractValidationError, ExitCode, SynapseError

TrackChoice = Literal["all", "track_a", "track_b"]
_TRACK_MAP: dict[TrackChoice, tuple[FaceTexTrack, ...]] = {
    "all": (),
    "track_a": ("track_a_3d_gt",),
    "track_b": ("track_b_real_capture",),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _emit(payload: dict[str, Any], as_json: bool, *, is_error: bool = False) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    stream = sys.stderr if is_error else sys.stdout
    if is_error:
        code = payload.get("exit_code", int(ExitCode.RESOURCE_MISSING))
        print(f"Error [{code}]: {payload.get('message', 'verification failed')}", file=stream)
        hint = payload.get("agent_fix_hint")
        if hint:
            print(f"  hint: {hint}", file=stream)
    else:
        status = payload.get("status", "ok")
        print(
            f"[fetch_face_tex_bench_assets] status={status} "
            f"track_a={payload.get('track_a_count', 0)} track_b={payload.get('track_b_count', 0)} "
            f"selected={payload.get('selected_count', 0)}",
            file=stream,
        )


def _iter_asset_relpaths(asset: FaceTexBenchAssetV2) -> list[str]:
    rels: list[str] = list(asset.capture_relpaths)
    for extra in asset.capture_sha256s:
        if extra not in rels:
            rels.append(extra)
    return rels


def _fetch_from_source_root(
    assets: list[FaceTexBenchAssetV2],
    source_root: Path,
    output_dir: Path,
) -> tuple[list[str], list[str]]:
    """Copy manifest capture files from local *source_root* into *output_dir* with SHA-256 checks."""
    if not source_root.is_dir():
        raise AssetNotFoundError(
            f"FaceTexBench-v2 source root directory not found: {source_root}",
            agent_fix_hint="Pass an existing local staging/NAS directory to '--source-root'.",
        )
    copied_files: list[str] = []
    staged_ids: list[str] = []
    for asset in assets:
        rels = _iter_asset_relpaths(asset)
        for rel in rels:
            safe_rel = _validate_safe_relpath(rel, asset.asset_id)
            src = source_root / safe_rel
            if not src.is_file() or src.stat().st_size == 0:
                raise AssetNotFoundError(
                    f"Missing or empty source file for '{asset.asset_id}': {src}",
                    agent_fix_hint=(
                        f"Ensure '{rel}' exists under '--source-root {source_root}' "
                        "or fetch from Google Drive via '--drive-root'."
                    ),
                )
            dst = output_dir / safe_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.part")
            try:
                shutil.copy2(src, tmp)
                expected_sha = asset.capture_sha256s.get(rel, "").strip().lower()
                if expected_sha:
                    actual_sha = _sha256_file(tmp)
                    if actual_sha != expected_sha:
                        raise AssetNotFoundError(
                            f"SHA-256 mismatch copying '{rel}' for '{asset.asset_id}': "
                            f"expected {expected_sha}, got {actual_sha}",
                            agent_fix_hint="Replace the corrupted source file and retry.",
                        )
                tmp.replace(dst)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
            copied_files.append(rel)
        staged_ids.append(asset.asset_id)
    return staged_ids, copied_files


def _fetch_from_drive_root(
    assets: list[FaceTexBenchAssetV2],
    drive_root: str,
    output_dir: Path,
    *,
    rclone_config: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Pull manifest capture files from Google Drive SSOT via ``rclone copyto``."""
    if shutil.which("rclone") is None:
        raise AssetNotFoundError(
            "rclone binary not found on PATH; cannot fetch from --drive-root.",
            agent_fix_hint="Install rclone or pass '--source-root <local_dir>' instead.",
        )
    remote_base = drive_root.rstrip("/")
    copied_files: list[str] = []
    staged_ids: list[str] = []
    for asset in assets:
        rels = _iter_asset_relpaths(asset)
        for rel in rels:
            safe_rel = _validate_safe_relpath(rel, asset.asset_id)
            dst = output_dir / safe_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.part")
            cmd = ["rclone"]
            if rclone_config is not None:
                cmd.extend(["--config", str(rclone_config)])
            cmd.extend(["copyto", f"{remote_base}/{rel}", str(tmp)])
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
                tmp.unlink(missing_ok=True)
                raise AssetNotFoundError(
                    f"rclone copyto failed for '{asset.asset_id}' ({rel}): {proc.stderr.strip()}",
                    agent_fix_hint=(
                        "Verify rclone Drive authorization ('rclone lsf "
                        f"{remote_base}') and ensure '{rel}' is uploaded."
                    ),
                )
            expected_sha = asset.capture_sha256s.get(rel, "").strip().lower()
            if expected_sha:
                actual_sha = _sha256_file(tmp)
                if actual_sha != expected_sha:
                    tmp.unlink(missing_ok=True)
                    raise AssetNotFoundError(
                        f"SHA-256 mismatch after Drive fetch of '{rel}' for '{asset.asset_id}': "
                        f"expected {expected_sha}, got {actual_sha}",
                        agent_fix_hint="Re-upload verified capture to Drive SSOT and retry.",
                    )
            tmp.replace(dst)
            copied_files.append(rel)
        staged_ids.append(asset.asset_id)
    return staged_ids, copied_files


def _stage_offline_track_a_bundles(
    assets: list[FaceTexBenchAssetV2],
    output_dir: Path,
    *,
    render_size: int = 128,
) -> list[str]:
    """Materialize Track A procedural smoke bundles under ``<output_dir>/track_a/<asset_id>/``."""
    track_a_root = output_dir / "track_a"
    staged_ids: list[str] = []
    for asset in assets:
        if asset.track != "track_a_3d_gt":
            continue
        gt = build_gt_facial_head(
            asset.asset_id,
            skin_profile=asset.skin_profile,
            resolution=128,
            seed=face_tex_asset_seed(asset.asset_id),
            oily_tzone_boost=asset.oily_tzone_boost,
            age_wrinkle_strength=asset.age_wrinkle_strength,
        )
        render_face_benchmark_bundle(
            gt,
            input_rig=asset.input_rig,
            input_lights=asset.input_lights,
            render_size=render_size,
            add_glasses_occluder=asset.has_glasses_occlusion,
            output_root=track_a_root,
        )
        staged_ids.append(asset.asset_id)
    return staged_ids


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Audit, fetch, stage, and read-only verify FaceTexBench-v2 Track A/B assets."
    )
    p.add_argument(
        "--manifest",
        default=str(_REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v2.json"),
    )
    p.add_argument(
        "--output-dir",
        "--data-dir",
        dest="output_dir",
        default="",
        help="Target staging directory (or existing local dataset root for --verify).",
    )
    p.add_argument(
        "--source-root",
        default="",
        help="Local NAS / staging root directory to copy Track A/B capture files from.",
    )
    p.add_argument(
        "--drive-root",
        default="",
        help="Google Drive rclone remote root (e.g. gdrive:dervgen/data/benchmarks/face_tex_bench_v2).",
    )
    p.add_argument("--rclone-config", default="", help="Optional explicit rclone config path.")
    p.add_argument(
        "--track",
        choices=["all", "track_a", "track_b"],
        default="all",
        help="Filter operations to Track A, Track B, or all assets.",
    )
    p.add_argument(
        "--suite",
        choices=["all", "fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"],
        default="",
        help="Optional suite filter (defaults to all assets for --verify/--source-root/--drive-root, 'fast' for --stage-offline-bundles).",
    )
    p.add_argument("--render-size", type=int, default=128)
    p.add_argument("--stage-offline-bundles", action="store_true")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Strictly read-only existence + SHA-256 verification (exits 20 on missing/corrupted file).",
    )
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = FaceTexBenchManifestV2.load(args.manifest)
        track_choice = cast(TrackChoice, args.track)
        tracks_tuple = _TRACK_MAP[track_choice]
        track_a_all = [a for a in manifest.assets if a.track == "track_a_3d_gt"]
        track_b_all = [a for a in manifest.assets if a.track == "track_b_real_capture"]

        suite_mode: FaceTexBenchSuiteMode | None
        if args.suite in ("", "all"):
            if (
                args.stage_offline_bundles
                and not args.verify
                and not args.source_root
                and not args.drive_root
            ):
                suite_mode = "fast"
            else:
                suite_mode = None
        else:
            suite_mode = cast(FaceTexBenchSuiteMode, args.suite)

        selected = manifest.select_assets(suite_mode, tracks=tracks_tuple)

        # 1. Strictly read-only --verify mode (never creates dirs or writes files)
        if args.verify:
            if not args.output_dir:
                raise AssetNotFoundError(
                    "--verify requires --output-dir (or --data-dir) pointing to a local dataset directory.",
                    agent_fix_hint="Pass '--verify --output-dir <dataset_root> --json'.",
                )
            data_root = Path(args.output_dir)
            if not data_root.is_dir():
                raise AssetNotFoundError(
                    f"FaceTexBench-v2 dataset root does not exist: {data_root}",
                    agent_fix_hint=(
                        f"Stage assets into '{data_root}' via '--source-root', '--drive-root', "
                        "or '--stage-offline-bundles' before running '--verify'."
                    ),
                )
            report = manifest.verify_local_assets(
                data_root,
                track=track_choice,
                suite_mode=suite_mode,
                require_track_b_captures=(track_choice != "track_a"),
                raise_on_error=False,
            )
            if not report.ok:
                err_payload: dict[str, Any] = {
                    "status": "error",
                    "exit_code": int(ExitCode.RESOURCE_MISSING),
                    "schema_version": manifest.schema_version,
                    "track": track_choice,
                    "suite": suite_mode or "all",
                    "verification": report.to_dict(),
                    "message": (
                        f"FaceTexBench-v2 verification failed with {len(report.issues)} issue(s) "
                        f"under '{data_root}'."
                    ),
                    "agent_fix_hint": (
                        f"Re-stage missing or corrupted files via '--source-root <dir> --output-dir {data_root}' "
                        f"or '--drive-root {manifest.drive_root} --output-dir {data_root}'."
                    ),
                }
                _emit(err_payload, args.json, is_error=True)
                return int(ExitCode.RESOURCE_MISSING)

            ok_payload: dict[str, Any] = {
                "status": "verified",
                "exit_code": int(ExitCode.OK),
                "schema_version": manifest.schema_version,
                "total_assets": len(manifest.assets),
                "track_a_count": len(track_a_all),
                "track_b_count": len(track_b_all),
                "selected_count": len(selected),
                "selected_for_suite": len(selected),
                "track": track_choice,
                "suite": suite_mode or "all",
                "verification": report.to_dict(),
            }
            _emit(ok_payload, args.json)
            return int(ExitCode.OK)

        # 2. Fetch / staging modes
        if args.source_root and args.drive_root:
            raise ContractValidationError(
                "Specify either --source-root or --drive-root, not both.",
                agent_fix_hint="Pass only one of '--source-root' or '--drive-root'.",
            )

        staged_ids: list[str] = []
        copied_files: list[str] = []
        mode_used = "audit"

        if args.source_root or args.drive_root:
            if not args.output_dir:
                raise ContractValidationError(
                    "--output-dir is required when using --source-root or --drive-root.",
                    agent_fix_hint="Pass '--output-dir <target_dir>'.",
                )
            out_root = Path(args.output_dir)
            if args.source_root:
                mode_used = "source_root"
                staged_ids, copied_files = _fetch_from_source_root(
                    selected, Path(args.source_root), out_root
                )
            else:
                mode_used = "drive_root"
                rclone_cfg = Path(args.rclone_config) if args.rclone_config else None
                staged_ids, copied_files = _fetch_from_drive_root(
                    selected, str(args.drive_root), out_root, rclone_config=rclone_cfg
                )

        if args.stage_offline_bundles:
            if not args.output_dir:
                raise ContractValidationError(
                    "--output-dir is required when using --stage-offline-bundles.",
                    agent_fix_hint="Pass '--output-dir <target_dir> --stage-offline-bundles'.",
                )
            mode_used = "stage_offline_bundles" if mode_used == "audit" else f"{mode_used}+offline"
            offline_ids = _stage_offline_track_a_bundles(
                selected, Path(args.output_dir), render_size=args.render_size
            )
            for aid in offline_ids:
                if aid not in staged_ids:
                    staged_ids.append(aid)

        payload: dict[str, Any] = {
            "status": "ok",
            "mode": mode_used,
            "schema_version": manifest.schema_version,
            "drive_root": manifest.drive_root,
            "total_assets": len(manifest.assets),
            "track_a_count": len(track_a_all),
            "track_b_count": len(track_b_all),
            "selected_count": len(selected),
            "selected_for_suite": len(selected),
            "track": track_choice,
            "suite": suite_mode or "all",
            "staged_ids": staged_ids,
            "copied_files": copied_files,
        }
        _emit(payload, args.json)
        return int(ExitCode.OK)
    except SynapseError as exc:
        err = {
            "status": "error",
            "exit_code": int(exc.exit_code),
            "message": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        _emit(err, args.json, is_error=True)
        return int(exc.exit_code)


if __name__ == "__main__":
    sys.exit(main())
