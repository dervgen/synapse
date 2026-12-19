#!/usr/bin/env python3
"""Select, sync, and verify WGP 2.0 stage snapshots from `vfx-showcase` (SSOT).

Enforces the DervGen Layer 3 Stage-First workflow (R-ARCH-01 / R-ARCH-02 / R-ENV-02):
  - New luxury/cinema stages MUST be curated, authored, and visually verified in
    `vfx-showcase/stages/wgp/<stage-id>/` and registered in `vfx-showcase/catalog/scene_registry.json`.
  - `avatar-stage` consumes verified snapshots without cross-repo source symlinks,
    locking every imported `assets/stages/wgp/<stage-id>.wgp.json` by SHA-256 in
    `assets/stages/wgp/registry_lock.json`.

Usage:
    python3 scripts/sync_wgp_stages_from_showcase.py --verify
    python3 scripts/sync_wgp_stages_from_showcase.py --verify --showcase-root ../vfx-showcase
    python3 scripts/sync_wgp_stages_from_showcase.py --from-showcase ../vfx-showcase --stage luxury-executive-office
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
WGP_DIR = REPO_ROOT / "assets" / "stages" / "wgp"
LOCK_FILE = WGP_DIR / "registry_lock.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_lock(lock_path: Path = LOCK_FILE) -> dict[str, Any]:
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != "wgp_stage_registry_lock.v1":
        raise ValueError(f"Invalid registry lock schema in {lock_path}")
    return data


def verify_lock(
    wgp_dir: Path = WGP_DIR,
    lock_path: Path = LOCK_FILE,
    showcase_root: Path | None = None,
) -> list[str]:
    errors: list[str] = []
    if not lock_path.is_file():
        return [f"Missing WGP stage registry lockfile: {lock_path}"]
    try:
        lock = load_lock(lock_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [str(exc)]

    stages = lock.get("stages")
    if not isinstance(stages, list) or not stages:
        return ["registry_lock.json must declare a non-empty 'stages' array"]

    locked_files: set[str] = set()
    for entry in stages:
        if not isinstance(entry, dict):
            errors.append("registry_lock.json contains a non-object stage entry")
            continue
        stage_id = str(entry.get("stage_id", "")).strip()
        scene_id = str(entry.get("vfx_showcase_scene_id", "")).strip()
        local_rel = str(entry.get("local_wgp_relpath", "")).strip()
        upstream_rel = str(entry.get("vfx_showcase_relpath", "")).strip()
        expected_sha = str(entry.get("sha256", "")).strip()
        if not all((stage_id, scene_id, local_rel, upstream_rel, expected_sha)):
            errors.append(f"Incomplete lock entry for stage_id={stage_id!r}")
            continue
        local_path = (
            (wgp_dir / Path(local_rel).name) if wgp_dir != WGP_DIR else (REPO_ROOT / local_rel)
        )
        locked_files.add(local_path.name)
        if not local_path.is_file():
            errors.append(f"{stage_id}: missing local WGP file {local_rel}")
            continue
        actual_sha = _sha256_bytes(local_path.read_bytes())
        if actual_sha != expected_sha:
            errors.append(
                f"{stage_id}: SHA-256 mismatch in {local_rel} "
                f"(lock={expected_sha[:12]}..., disk={actual_sha[:12]}...)"
            )
        if showcase_root is not None:
            upstream_path = showcase_root / upstream_rel
            if not upstream_path.is_file():
                errors.append(f"{stage_id}: missing upstream vfx-showcase file {upstream_path}")
            else:
                up_sha = _sha256_bytes(upstream_path.read_bytes())
                if up_sha != expected_sha:
                    errors.append(
                        f"{stage_id}: upstream drift vs vfx-showcase ({up_sha[:12]}... != {expected_sha[:12]}...)"
                    )

    for disk_wgp in sorted(wgp_dir.glob("*.wgp.json")):
        if disk_wgp.name not in locked_files:
            errors.append(
                f"Unregistered local WGP stage {disk_wgp.name}: register it in vfx-showcase/stages/wgp/ and registry_lock.json"
            )
    return errors


def sync_from_showcase(
    showcase_root: Path,
    stage_ids: list[str] | None,
    wgp_dir: Path = WGP_DIR,
    lock_path: Path = LOCK_FILE,
) -> int:
    stages_root = showcase_root / "stages" / "wgp"
    if not stages_root.is_dir():
        raise FileNotFoundError(f"Missing vfx-showcase WGP stages directory: {stages_root}")

    selected = (
        stage_ids
        if stage_ids
        else sorted(
            p.name for p in stages_root.iterdir() if p.is_dir() and (p / "world.wgp.json").is_file()
        )
    )
    entries_by_id: dict[str, dict[str, Any]] = {}
    if lock_path.is_file():
        for item in load_lock(lock_path).get("stages", []):
            entries_by_id[item["stage_id"]] = item

    for sid in selected:
        src_dir = stages_root / sid
        src_wgp = src_dir / "world.wgp.json"
        src_manifest = src_dir / "stage_manifest.json"
        if not src_wgp.is_file() or not src_manifest.is_file():
            raise FileNotFoundError(
                f"Stage '{sid}' missing world.wgp.json or stage_manifest.json in {src_dir}"
            )
        raw = src_wgp.read_bytes()
        manifest = json.loads(src_manifest.read_text(encoding="utf-8"))
        sha = _sha256_bytes(raw)
        if manifest.get("world_wgp_sha256") != sha:
            raise ValueError(f"Upstream stage '{sid}' SHA-256 mismatch in {src_manifest}")

        dst_wgp = wgp_dir / f"{sid}.wgp.json"
        dst_wgp.write_bytes(raw)
        entries_by_id[sid] = {
            "stage_id": sid,
            "vfx_showcase_scene_id": manifest["scene_id"],
            "vfx_showcase_relpath": f"stages/wgp/{sid}/world.wgp.json",
            "local_wgp_relpath": f"assets/stages/wgp/{sid}.wgp.json",
            "craft_tier": manifest.get("craft_tier", "wgp_v2_calibrated"),
            "qa_status": manifest.get("qa_status", "verified"),
            "sha256": sha,
        }
        print(f"Synced {sid} ({manifest['scene_id']}) sha256={sha[:12]}...")

    lock_doc = {
        "schema_version": "wgp_stage_registry_lock.v1",
        "source_repository": "https://github.com/dervgen/vfx-showcase",
        "source_registry_path": "catalog/scene_registry.json",
        "description": "SHA-256 locked WGP 2.0 stage snapshots selected from vfx-showcase/stages/wgp/ (SSOT).",
        "stages": [entries_by_id[k] for k in sorted(entries_by_id.keys())],
    }
    lock_path.write_text(json.dumps(lock_doc, indent=2) + "\n", encoding="utf-8")
    return len(selected)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync and verify WGP 2.0 stage snapshots selected from vfx-showcase."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify registry_lock.json SHA-256 integrity.",
    )
    parser.add_argument(
        "--showcase-root",
        type=Path,
        default=None,
        help="Optional local vfx-showcase checkout to cross-check upstream parity during --verify.",
    )
    parser.add_argument(
        "--from-showcase",
        type=Path,
        default=None,
        help="Sync one or more stages from a local vfx-showcase checkout.",
    )
    parser.add_argument(
        "--stage",
        action="append",
        default=[],
        help="Specific stage_id(s) to sync (omit to sync all stages in vfx-showcase/stages/wgp/).",
    )
    args = parser.parse_args(argv)

    if args.from_showcase is not None:
        count = sync_from_showcase(args.from_showcase.resolve(), args.stage or None)
        print(f"OK: synced {count} stage(s) from {args.from_showcase}")
        return 0

    if args.verify:
        errs = verify_lock(
            showcase_root=args.showcase_root.resolve() if args.showcase_root else None
        )
        if errs:
            for err in errs:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(f"OK: verified WGP stage registry lock ({LOCK_FILE})")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
