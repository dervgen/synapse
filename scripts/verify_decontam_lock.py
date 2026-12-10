#!/usr/bin/env python3
"""Standalone verification CLI for ``data/manifests/decontam_simhash.lock.json``.

Verifies:
1. Lock file schema (``decontam_simhash_lock_v1``) and non-empty unique entries.
2. Strict 64-bit hex format (``0x[0-9a-f]{16}``) for every ``geometry_simhash64``
   and 64-hex format for every non-empty ``sha256``.
3. Zero trivial or sequential dummy hashes (e.g., ``0x0000...0001``, repeated nibbles,
   or constant-step arithmetic progressions across consecutive entries).
4. Exact manifest parity with ``benchmarks/recon_bench/manifest_v1.json`` and
   ``benchmarks/face_tex_bench/manifest_v2.json``.

Deterministic exit codes:
- ``0``: Verification succeeded.
- ``10``: Schema, hex format, dummy hash, or manifest parity contract violation.
- ``20``: Missing lock file or referenced benchmark manifest.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_PY_ROOT = REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from synapse.errors import ExitCode
from synapse.models._decontam_ext import (
    REQUIRED_SEVEN_BENCHMARKS,
    detect_sequential_dummy_runs,
    expected_face_tex_sha256,
    is_trivial_dummy_hash,
    normalize_simhash64,
    verify_extended_benchmark_parity,
)
from synapse.models.decontam import DecontamLockEntry, load_decontam_lock

DEFAULT_LOCK_PATH = REPO_ROOT / "data" / "manifests" / "decontam_simhash.lock.json"
DEFAULT_RECON_MANIFEST = REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json"
DEFAULT_FACE_TEX_MANIFEST = REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v2.json"
DEFAULT_BLUEPRINT_MANIFEST = REPO_ROOT / "benchmarks" / "blueprint_bench" / "manifest_v1.json"
DEFAULT_WGP_ROUNDTRIP_MANIFEST = (
    REPO_ROOT / "benchmarks" / "wgp_roundtrip_bench" / "manifest_v1.json"
)
DEFAULT_WGP_CALIB_DIR = REPO_ROOT / "benchmarks" / "wgp_calib_v1"

_HEX64_RE = re.compile(r"^0x[0-9a-fA-F]{16}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def verify_decontam_lock(
    lock_path: Path = DEFAULT_LOCK_PATH,
    *,
    recon_manifest_path: Path = DEFAULT_RECON_MANIFEST,
    face_tex_manifest_path: Path = DEFAULT_FACE_TEX_MANIFEST,
    blueprint_manifest_path: Path = DEFAULT_BLUEPRINT_MANIFEST,
    wgp_roundtrip_manifest_path: Path = DEFAULT_WGP_ROUNDTRIP_MANIFEST,
    wgp_calib_dir: Path = DEFAULT_WGP_CALIB_DIR,
    require_image_perceptual_2d: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Audit ``decontam_simhash.lock.json`` schema, hashes, and benchmark manifest parity."""
    missing_paths = [
        str(p) for p in (lock_path, recon_manifest_path, face_tex_manifest_path) if not p.is_file()
    ]
    if missing_paths:
        code = int(ExitCode.RESOURCE_MISSING)
        return code, {
            "ok": False,
            "exit_code": code,
            "lock_path": str(lock_path),
            "errors": [f"Required file not found: {p}" for p in missing_paths],
            "agent_fix_hint": (
                "Ensure data/manifests/decontam_simhash.lock.json and benchmark manifests "
                "(benchmarks/recon_bench/manifest_v1.json, benchmarks/face_tex_bench/manifest_v2.json) exist."
            ),
        }

    try:
        lock = load_decontam_lock(lock_path)
    except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        code = int(ExitCode.CONTRACT_ERROR)
        return code, {
            "ok": False,
            "exit_code": code,
            "lock_path": str(lock_path),
            "errors": [f"Invalid decontam lock schema at '{lock_path}': {exc}"],
            "agent_fix_hint": "Fix decontam_simhash.lock.json to conform to decontam_simhash_lock_v1.",
        }

    errors: list[str] = []
    if not lock.entries:
        errors.append("Lock file contains zero entries.")

    seen_keys: set[tuple[str, str]] = set()
    by_bench: dict[str, dict[str, DecontamLockEntry]] = {}
    for entry in lock.entries:
        key = (entry.benchmark, entry.task_id)
        if key in seen_keys:
            errors.append(f"Duplicate lock entry for {entry.benchmark}/{entry.task_id}.")
            continue
        seen_keys.add(key)
        by_bench.setdefault(entry.benchmark, {})[entry.task_id] = entry

        if not _HEX64_RE.match(entry.geometry_simhash64):
            errors.append(
                f"{entry.benchmark}/{entry.task_id}: geometry_simhash64 "
                f"{entry.geometry_simhash64!r} must match 0x[0-9a-f]{{16}}."
            )
        else:
            dummy_reason = is_trivial_dummy_hash(entry.geometry_simhash64)
            if dummy_reason is not None:
                errors.append(f"{entry.benchmark}/{entry.task_id}: {dummy_reason}.")

        if entry.sha256 and not _SHA256_RE.match(entry.sha256):
            errors.append(
                f"{entry.benchmark}/{entry.task_id}: sha256 {entry.sha256!r} must be 64 hex chars."
            )

    errors.extend(detect_sequential_dummy_runs(lock.entries))

    # 1. ReconBench-v1 manifest parity
    try:
        recon_raw = json.loads(recon_manifest_path.read_text(encoding="utf-8"))
        recon_assets = recon_raw.get("assets", [])
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Failed to parse ReconBench manifest '{recon_manifest_path}': {exc}")
        recon_assets = []

    recon_lock = by_bench.get("recon-bench-v1", {})
    expected_recon_ids: set[str] = set()
    for asset in recon_assets:
        tid = f"{asset['asset_id']}_{asset['name']}"
        expected_recon_ids.add(tid)
        if tid not in recon_lock:
            errors.append(f"recon-bench-v1: manifest task '{tid}' missing from decontam lock.")
            continue
        l_entry = recon_lock[tid]
        exp_sha = str(asset.get("gt_mesh_sha256", "")).strip().lower()
        if l_entry.sha256.lower() != exp_sha:
            errors.append(
                f"recon-bench-v1/{tid}: sha256 mismatch (lock={l_entry.sha256!r}, manifest={exp_sha!r})."
            )
        exp_sim = normalize_simhash64(asset.get("simhash64"))
        if exp_sim is None:
            errors.append(
                f"recon-bench-v1/{tid}: invalid manifest simhash64={asset.get('simhash64')!r}."
            )
        elif l_entry.geometry_simhash64.lower() != exp_sim:
            errors.append(
                f"recon-bench-v1/{tid}: geometry_simhash64 mismatch "
                f"(lock={l_entry.geometry_simhash64}, manifest={exp_sim})."
            )
    extra_recon = sorted(set(recon_lock.keys()) - expected_recon_ids)
    if extra_recon:
        errors.append(f"recon-bench-v1: lock contains unknown task_id(s): {extra_recon}")

    # 2. FaceTexBench-v2 manifest parity
    try:
        ft_raw = json.loads(face_tex_manifest_path.read_text(encoding="utf-8"))
        ft_assets = ft_raw.get("assets", [])
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Failed to parse FaceTexBench manifest '{face_tex_manifest_path}': {exc}")
        ft_assets = []

    ft_lock = by_bench.get("face-tex-bench-v2", {})
    expected_ft_ids: set[str] = set()
    for asset in ft_assets:
        tid = str(asset["asset_id"])
        expected_ft_ids.add(tid)
        if tid not in ft_lock:
            errors.append(f"face-tex-bench-v2: manifest task '{tid}' missing from decontam lock.")
            continue
        l_entry = ft_lock[tid]
        exp_sha = expected_face_tex_sha256(asset)
        if l_entry.sha256.lower() != exp_sha:
            errors.append(
                f"face-tex-bench-v2/{tid}: sha256 mismatch "
                f"(lock={l_entry.sha256!r}, manifest={exp_sha!r})."
            )
        exp_sim = normalize_simhash64(asset.get("simhash64"))
        if exp_sim is None:
            errors.append(
                f"face-tex-bench-v2/{tid}: invalid manifest simhash64={asset.get('simhash64')!r}."
            )
        elif l_entry.geometry_simhash64.lower() != exp_sim:
            errors.append(
                f"face-tex-bench-v2/{tid}: geometry_simhash64 mismatch "
                f"(lock={l_entry.geometry_simhash64}, manifest={exp_sim})."
            )
    extra_ft = sorted(set(ft_lock.keys()) - expected_ft_ids)
    if extra_ft:
        errors.append(f"face-tex-bench-v2: lock contains unknown task_id(s): {extra_ft}")

    errors.extend(
        verify_extended_benchmark_parity(
            lock,
            by_bench,
            blueprint_manifest_path=blueprint_manifest_path,
            wgp_roundtrip_manifest_path=wgp_roundtrip_manifest_path,
            wgp_calib_dir=wgp_calib_dir,
        )
    )

    hash_space_counts: dict[str, int] = {}
    for entry in lock.entries:
        hash_space_counts[entry.hash_space] = hash_space_counts.get(entry.hash_space, 0) + 1
    has_2d_space = hash_space_counts.get("image_perceptual_2d", 0) > 0
    if require_image_perceptual_2d and not has_2d_space:
        errors.append("Lock file contains zero 'image_perceptual_2d' entries.")

    bench_counts = {bench: len(entries_map) for bench, entries_map in sorted(by_bench.items())}
    for bench_name in REQUIRED_SEVEN_BENCHMARKS:
        bench_counts.setdefault(bench_name, len(by_bench.get(bench_name, {})))

    ok = not errors
    code = int(ExitCode.OK) if ok else int(ExitCode.CONTRACT_ERROR)
    report: dict[str, Any] = {
        "ok": ok,
        "exit_code": code,
        "schema_version": lock.schema_version,
        "hamming_threshold": lock.hamming_threshold,
        "lock_path": str(lock_path),
        "entry_count": len(lock.entries),
        "benchmarks": bench_counts,
        "hash_spaces": hash_space_counts,
        "has_image_perceptual_2d": has_2d_space,
        "errors": errors,
    }
    if not ok:
        report["agent_fix_hint"] = (
            "Regenerate or reconcile data/manifests/decontam_simhash.lock.json against "
            "benchmarks/recon_bench/manifest_v1.json and benchmarks/face_tex_bench/manifest_v2.json."
        )
    return code, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    parser.add_argument("--recon-manifest", type=Path, default=DEFAULT_RECON_MANIFEST)
    parser.add_argument("--face-tex-manifest", type=Path, default=DEFAULT_FACE_TEX_MANIFEST)
    parser.add_argument("--blueprint-manifest", type=Path, default=DEFAULT_BLUEPRINT_MANIFEST)
    parser.add_argument(
        "--wgp-roundtrip-manifest", type=Path, default=DEFAULT_WGP_ROUNDTRIP_MANIFEST
    )
    parser.add_argument("--wgp-calib-dir", type=Path, default=DEFAULT_WGP_CALIB_DIR)
    parser.add_argument("--require-2d-space", action="store_true", default=False)
    parser.add_argument("--json", action="store_true", default=False)
    args = parser.parse_args(argv)

    code, report = verify_decontam_lock(
        args.lock_path,
        recon_manifest_path=args.recon_manifest,
        face_tex_manifest_path=args.face_tex_manifest,
        blueprint_manifest_path=args.blueprint_manifest,
        wgp_roundtrip_manifest_path=args.wgp_roundtrip_manifest,
        wgp_calib_dir=args.wgp_calib_dir,
        require_image_perceptual_2d=bool(args.require_2d_space),
    )
    if args.json:
        print(json.dumps(report, indent=2))
    elif code == 0:
        print(
            f"[OK] Verified {report['entry_count']} decontam lock entries "
            f"(recon-bench-v1={report['benchmarks']['recon-bench-v1']}, "
            f"face-tex-bench-v2={report['benchmarks']['face-tex-bench-v2']})."
        )
    else:
        for err in report.get("errors", []):
            print(f"[FAIL] {err}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
