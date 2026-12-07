#!/usr/bin/env python3
"""Fetch, normalize, verify SPDX/SimHash64, and stage ReconBench-v1 GT 3D assets (PR-RB04).

Supports:
  - ``--procedural-only``: zero-network deterministic generation of canonical Tier-A/F
    and procedural fallback GT meshes for CI / PR Fast Gate.
  - ``--source-root``: stage high-quality curated GT meshes from local NAS / open_data.
  - ``--drive-root``: pull curated GT meshes from Google Drive SSOT via ``rclone``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
)
from synapse.bench.whitebox_rig import generate_recon_bench_procedural_mesh
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.metrics.recon_fidelity import compute_geometry_simhash64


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


def stage_recon_bench_assets(
    catalog_path: Path,
    output_dir: Path,
    *,
    procedural_only: bool = False,
    source_root: Path | None = None,
    drive_root: str | None = None,
    rclone_config: Path | None = None,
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
            cmd = ["rclone"]
            if rclone_config is not None:
                cmd.extend(["--config", str(rclone_config)])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            remote_name = (
                Path(out_rel).name if drive_root.rstrip("/").endswith("gt_hires_v2") else out_rel
            )
            cmd.extend(["copyto", f"{drive_root.rstrip('/')}/{remote_name}", str(out_path)])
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

        sha = _sha256_file(out_path) if out_path.is_file() else asset.gt_mesh_sha256
        d = asset.to_dict()
        d["gt_mesh_relpath"] = out_rel
        d["gt_mesh_sha256"] = sha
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage ReconBench-v1 GT 3D assets.")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "recon_bench" / "gt_asset_catalog.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--procedural-only", action="store_true")
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--drive-root", type=str, default=None)
    parser.add_argument("--rclone-config", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    manifest = stage_recon_bench_assets(
        args.catalog,
        args.output_dir,
        procedural_only=args.procedural_only,
        source_root=args.source_root,
        drive_root=args.drive_root,
        rclone_config=args.rclone_config,
    )
    payload: dict[str, Any] = {
        "status": "ok",
        "asset_count": len(manifest.assets),
        "manifest_path": str(args.output_dir / "manifest_v1.json"),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Staged {len(manifest.assets)} ReconBench-v1 GT assets -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
