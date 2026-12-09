#!/usr/bin/env python3
"""Fetch, stage, and verify Domain Recon 4-domain GT assets (PR-M89-04).

Covers all 4 specialized reconstruction suites under ``benchmarks/recon_bench/domains/``:
  - ``hair`` (``hair_suite_v1.json``): strand curve bundles (``.obj`` polylines + ``.abc_meta.json``)
    and hair card strips.
  - ``apparel`` (``apparel_suite_v1.json``): draped open-boundary thin-shell cloth meshes with
    optional rigid hardware sub-groups.
  - ``footwear`` (``footwear_suite_v1.json``): grounded L/R mirrored hollow shoe shells paired
    with interior shoe-last proxies.
  - ``jewelry`` (``jewelry_suite_v1.json``): metric-scaled genus-1 precious-metal bezels paired
    with faceted gemstone assemblies.

Supports:
  - ``--stage-procedural-pack``: offline deterministic permissive (CC0-1.0 / Apache-2.0 / MIT)
    minimal domain geometry staging for CI and local verification.
  - ``--source-root``: stage curated high-res domain assets from local NAS / open_data.
  - ``--drive-root``: pull curated domain assets from Google Drive via ``rclone``.
  - ``--verify``: strictly read-only SHA-256 verification that NEVER mutates manifests or
    asset files and exits with ``ExitCode 20`` on missing or tampered assets (``NEG-M89-04``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.domain_recon_bench import (
    _make_hair_scalp_and_strands,
    _make_open_cylinder,
    _make_shoe_shell_and_last,
    _make_torus,
    _make_uv_sphere,
)
from synapse.errors import AssetNotFoundError, ContractValidationError, ExitCode, SynapseError
from synapse.recon.domains import ALLOWED_COMMERCIAL_SPDX, AssetReconSpec, mirror_mesh_x

DEFAULT_SUITES_DIR = REPO_ROOT / "benchmarks" / "recon_bench" / "domains"
DEFAULT_DRIVE_BASE = "gdrive:dervgen/data/benchmarks/domain_recon_v1"

SUITE_FILE_MAP: dict[str, str] = {
    "hair": "hair_suite_v1.json",
    "hair_groom": "hair_suite_v1.json",
    "apparel": "apparel_suite_v1.json",
    "footwear": "footwear_suite_v1.json",
    "jewelry": "jewelry_suite_v1.json",
}
CANONICAL_SUITES: tuple[str, ...] = ("hair", "apparel", "footwear", "jewelry")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _deterministic_seed(asset_id: str) -> int:
    """Platform-independent deterministic 32-bit integer seed derived from *asset_id*."""
    return int(hashlib.sha256(asset_id.encode("utf-8")).hexdigest()[:8], 16)


def _encode_png_rgba(image: np.ndarray) -> bytes:
    """Encode an ``[H, W, 4]`` uint8 array as deterministic PNG bytes using stdlib zlib."""
    arr = np.asarray(image, dtype=np.uint8)
    h, w = arr.shape[:2]

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        raw = ctype + data
        return struct.pack(">I", len(data)) + raw + struct.pack(">I", zlib.crc32(raw) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    rows = [b"\x00" + arr[y].tobytes() for y in range(h)]
    compressed = zlib.compress(b"".join(rows), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _write_multi_group_obj(
    path: Path,
    *,
    header_comments: list[str],
    mesh_groups: list[tuple[str, np.ndarray, np.ndarray]] | None = None,
    polyline_groups: list[tuple[str, np.ndarray]] | None = None,
) -> Path:
    """Write a deterministic Wavefront OBJ supporting named mesh groups and curve polylines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [f"# {c}\n" for c in header_comments]
    vertex_offset = 0

    for group_name, verts, faces in mesh_groups or []:
        lines.append(f"g {group_name}\n")
        v_arr = np.asarray(verts, dtype=np.float64)
        f_arr = np.asarray(faces, dtype=np.int64)
        for v in v_arr:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for f in f_arr:
            lines.append(
                f"f {int(f[0]) + 1 + vertex_offset} "
                f"{int(f[1]) + 1 + vertex_offset} "
                f"{int(f[2]) + 1 + vertex_offset}\n"
            )
        vertex_offset += len(v_arr)

    for group_name, strands in polyline_groups or []:
        lines.append(f"g {group_name}\n")
        s_arr = np.asarray(strands, dtype=np.float64)
        for strand in s_arr:
            start_idx = vertex_offset + 1
            for pt in strand:
                lines.append(f"v {pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f}\n")
            indices = " ".join(str(start_idx + i) for i in range(len(strand)))
            lines.append(f"l {indices}\n")
            vertex_offset += len(strand)

    path.write_text("".join(lines), encoding="utf-8")
    return path


def _make_faceted_gem(
    center: tuple[float, float, float],
    radius_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a deterministic brilliant-cut octagonal faceted gemstone mesh."""
    cx, cy, cz = center
    n_facets = 8
    verts: list[list[float]] = [
        [cx, cy + radius_m * 0.65, cz],  # table center
        [cx, cy - radius_m * 0.95, cz],  # culet tip
    ]
    # Crown table ring (indices 2 .. 2+n-1)
    for i in range(n_facets):
        ang = 2.0 * math.pi * i / n_facets
        verts.append(
            [
                cx + radius_m * 0.58 * math.cos(ang),
                cy + radius_m * 0.60,
                cz + radius_m * 0.58 * math.sin(ang),
            ]
        )
    # Girdle ring (indices 2+n .. 2+2n-1)
    for i in range(n_facets):
        ang = 2.0 * math.pi * (i + 0.5) / n_facets
        verts.append(
            [cx + radius_m * math.cos(ang), cy + radius_m * 0.12, cz + radius_m * math.sin(ang)]
        )

    faces: list[list[int]] = []
    crown_base = 2
    girdle_base = 2 + n_facets
    for i in range(n_facets):
        nxt = (i + 1) % n_facets
        c0, c1 = crown_base + i, crown_base + nxt
        g0, g1 = girdle_base + i, girdle_base + nxt
        faces.append([0, c1, c0])
        faces.append([c0, c1, g0])
        faces.append([c1, g1, g0])
        faces.append([1, g0, g1])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _generate_procedural_domain_asset(
    spec: AssetReconSpec,
    out_path: Path,
    *,
    views_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate a deterministic permissive minimal 3D asset for *spec*."""
    seed = _deterministic_seed(spec.asset_id)
    phase = (seed % 360) * math.pi / 180.0
    extra_meta: dict[str, Any] = {}

    if spec.domain == "hair_groom":
        num_strands = int(spec.domain_params.get("min_guide_strands", 32))
        length_m = float(spec.domain_params.get("strand_length_m", 0.16))
        bundle, _head_proxy, preview_rgba = _make_hair_scalp_and_strands(
            num_strands=num_strands,
            pts_per_strand=10,
            strand_len_m=length_m,
        )
        strands = bundle.strands.copy()
        # Deterministic style modulation (wave / curl / ponytail variation per asset_id)
        t_axis = np.linspace(0.0, 1.0, strands.shape[1], dtype=np.float64)[None, :, None]
        wave_amp = 0.004 if "curly" in spec.sub_category or "wavy" in spec.sub_category else 0.0015
        strands[:, :, 0] += (
            wave_amp * np.sin(t_axis[:, :, 0] * 4.0 * math.pi + phase) * t_axis[:, :, 0]
        )
        strands[:, :, 2] += (
            wave_amp * np.cos(t_axis[:, :, 0] * 3.0 * math.pi + phase) * t_axis[:, :, 0]
        )

        header = [
            f"DomainRecon-v1 Hair Groom GT ({spec.asset_id})",
            f"SPDX-License-Identifier: {spec.spdx_license}",
            f"representation={spec.representation} strands={num_strands} length_m={length_m:.4f}",
        ]
        if spec.representation == "hair_cards":
            card_w = float(spec.domain_params.get("card_width_m", 0.008)) * 0.5
            verts_list: list[np.ndarray] = []
            faces_list: list[np.ndarray] = []
            v_cursor = 0
            for s in strands:
                n_pts = len(s)
                side = np.array([math.cos(phase), 0.0, math.sin(phase)], dtype=np.float64) * card_w
                left = s - side[None, :]
                right = s + side[None, :]
                ribbon_v = np.empty((2 * n_pts, 3), dtype=np.float64)
                ribbon_v[0::2] = left
                ribbon_v[1::2] = right
                ribbon_f: list[list[int]] = []
                for p in range(n_pts - 1):
                    a = v_cursor + 2 * p
                    b = a + 1
                    c = a + 2
                    d = a + 3
                    ribbon_f.append([a, b, c])
                    ribbon_f.append([b, d, c])
                verts_list.append(ribbon_v)
                faces_list.append(np.asarray(ribbon_f, dtype=np.int64))
                v_cursor += 2 * n_pts
            _write_multi_group_obj(
                out_path,
                header_comments=header,
                mesh_groups=[("hair_cards", np.vstack(verts_list), np.vstack(faces_list))],
            )
        else:
            _write_multi_group_obj(
                out_path,
                header_comments=header,
                polyline_groups=[("hair_strand_curves", strands)],
            )

        # Companion Alembic Groom metadata (.abc_meta.json)
        abc_meta_path = out_path.with_suffix(".abc_meta.json")
        abc_meta = {
            "schema": "alembic_groom_metadata_v1",
            "alembic_schema": "AbcGeom_Curve_v2",
            "asset_id": spec.asset_id,
            "sub_category": spec.sub_category,
            "representation": spec.representation,
            "num_strands": num_strands,
            "points_per_strand": int(strands.shape[1]),
            "strand_radius_m": bundle.strand_radius_m,
            "strand_length_m": length_m,
            "wearable_slot": spec.wearable_slot,
            "spdx_license": spec.spdx_license,
            "openpbr_hair": spec.domain_params.get("openpbr_hair", bundle.openpbr_hair),
        }
        abc_meta_path.write_text(json.dumps(abc_meta, indent=2) + "\n", encoding="utf-8")
        extra_meta["abc_meta_path"] = str(abc_meta_path)
        preview = preview_rgba

    elif spec.domain == "apparel":
        flare = 1.32 if "skirt" in spec.sub_category or "gown" in spec.sub_category else 1.15
        height_m = 0.88 if "gown" in spec.sub_category or "coat" in spec.sub_category else 0.58
        gv, gf = _make_open_cylinder(
            radius=0.155,
            height=height_m,
            y_bottom=0.02,
            n_seg=28,
            n_rings=10,
            flare_bottom=flare,
        )
        # Draped cloth folds preserving top/bottom open boundary loops
        theta = np.arctan2(gv[:, 2], gv[:, 0])
        fold_freq = 8.0 if "pleated" in spec.sub_category else 5.0
        drape_weight = np.clip(1.0 - (gv[:, 1] - 0.02) / max(height_m, 1e-6), 0.0, 1.0)
        radial_mod = 1.0 + 0.045 * drape_weight * np.sin(fold_freq * theta + phase)
        gv[:, 0] *= radial_mod
        gv[:, 2] *= radial_mod

        groups: list[tuple[str, np.ndarray, np.ndarray]] = [("primary_fabric_shell", gv, gf)]
        if bool(spec.domain_params.get("require_rigid_hardware_separation", False)):
            hv, hf = _make_uv_sphere((0.0, height_m * 0.55, 0.165), 0.009, n_lat=6, n_lon=8)
            groups.append(("zipper_hardware", hv, hf))

        _write_multi_group_obj(
            out_path,
            header_comments=[
                f"DomainRecon-v1 Apparel Draped Cloth GT ({spec.asset_id})",
                f"SPDX-License-Identifier: {spec.spdx_license}",
                f"sub_category={spec.sub_category} topology_policy={spec.topology_policy}",
            ],
            mesh_groups=groups,
        )
        preview = _make_domain_preview_rgba(seed, (90, 130, 195))

    elif spec.domain == "footwear":
        heel_h = float(spec.domain_params.get("heel_height_m", 0.08))
        (sv, sf), last_proxy = _make_shoe_shell_and_last(heel_height_m=heel_h)
        # Offset left/right pair cleanly along +/-X so pair & shoe last are spatially separated
        lv = sv.copy()
        lv[:, 0] -= 0.065
        rv, rf = mirror_mesh_x(lv, sf)
        last_v = last_proxy.vertices.copy()
        last_v[:, 0] -= 0.065
        _write_multi_group_obj(
            out_path,
            header_comments=[
                f"DomainRecon-v1 Footwear Pair + Shoe Last GT ({spec.asset_id})",
                f"SPDX-License-Identifier: {spec.spdx_license}",
                f"sub_category={spec.sub_category} heel_height_m={heel_h:.4f}",
            ],
            mesh_groups=[
                ("shoe_left", lv, sf),
                ("shoe_right", rv, rf),
                ("shoe_last", last_v, last_proxy.faces),
            ],
        )
        preview = _make_domain_preview_rgba(seed, (185, 110, 95))

    elif spec.domain == "jewelry":
        target_in_mm = float(spec.domain_params.get("target_inner_diameter_mm", 60.0))
        minor_r = max(0.0018, min(0.0045, target_in_mm * 0.00008))
        major_r = (target_in_mm / 2000.0) + minor_r
        jv, jf = _make_torus(major_r=major_r, minor_r=minor_r, n_major=32, n_minor=14)
        groups = [("precious_metal_setting", jv, jf)]
        if bool(spec.domain_params.get("has_gemstones", False)):
            gem_r = max(0.0025, minor_r * 1.45)
            gv, gf = _make_faceted_gem((0.0, minor_r * 1.9, major_r), gem_r)
            groups.append(("faceted_gemstones", gv, gf))

        _write_multi_group_obj(
            out_path,
            header_comments=[
                f"DomainRecon-v1 Jewelry Multi-Part Assembly GT ({spec.asset_id})",
                f"SPDX-License-Identifier: {spec.spdx_license}",
                f"sub_category={spec.sub_category} inner_diameter_mm={target_in_mm:.2f}",
            ],
            mesh_groups=groups,
        )
        preview = _make_domain_preview_rgba(seed, (215, 185, 90))

    else:
        sv, sf = _make_uv_sphere((0.0, 0.25, 0.0), 0.25, n_lat=12, n_lon=18)
        _write_multi_group_obj(
            out_path,
            header_comments=[
                f"DomainRecon-v1 Generic Rigid GT ({spec.asset_id})",
                f"SPDX-License-Identifier: {spec.spdx_license}",
            ],
            mesh_groups=[("primary_mesh", sv, sf)],
        )
        preview = _make_domain_preview_rgba(seed, (160, 160, 160))

    if views_dir is not None:
        views_dir.mkdir(parents=True, exist_ok=True)
        (views_dir / "view_000_front.png").write_bytes(_encode_png_rgba(preview))

    return extra_meta


def _make_domain_preview_rgba(seed: int, base_rgb: tuple[int, int, int]) -> np.ndarray:
    """Create a tiny deterministic 32x32 RGBA studio preview thumbnail."""
    yy, xx = np.mgrid[0:32, 0:32]
    cx, cy = 15.5, 15.5
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = dist <= 11.5
    shade = np.clip(0.55 + 0.45 * np.cos((xx - 12.0) * 0.14 + (seed % 7) * 0.2), 0.2, 1.0)
    rgba = np.full((32, 32, 4), 36, dtype=np.uint8)
    rgba[..., 3] = 255
    for c_idx, base in enumerate(base_rgb):
        ch = np.clip(base * shade, 0, 255).astype(np.uint8)
        rgba[..., c_idx] = np.where(mask, ch, 36)
    return rgba


def resolve_suite_files(suite: str, suites_dir: Path) -> list[Path]:
    """Resolve ``--suite {hair,apparel,footwear,jewelry,all}`` into ordered suite JSON paths."""
    key = suite.strip().lower()
    if key == "all":
        return [suites_dir / SUITE_FILE_MAP[k] for k in CANONICAL_SUITES]
    if key not in SUITE_FILE_MAP:
        raise ContractValidationError(
            f"Unknown domain recon suite: {suite!r}.",
            agent_fix_hint="Pass --suite hair, apparel, footwear, jewelry, or all.",
        )
    return [suites_dir / SUITE_FILE_MAP[key]]


def _rclone_base_cmd(rclone_config: Path | None) -> list[str]:
    cmd = ["rclone"]
    if rclone_config is not None:
        cmd.extend(["--config", str(rclone_config)])
    return cmd


def _canonical_asset_defaults(
    item: dict[str, Any], suite_domain: str, suite_drive_root: str
) -> dict[str, Any]:
    """Return normalized staging metadata fields for a domain suite entry."""
    aid = str(item["asset_id"])
    domain = str(item.get("domain", suite_domain))
    drive_root = str(item.get("drive_root") or suite_drive_root or f"{DEFAULT_DRIVE_BASE}/{domain}")
    gt_rel = str(item.get("gt_asset_relpath") or f"{domain}/gt/{aid}.obj")
    views_rel = str(item.get("views_dir_relpath") or f"{domain}/views/{aid}")
    spdx = str(item.get("spdx_license", "CC0-1.0"))
    commercial_allowed = bool(item.get("commercial_allowed", spdx in ALLOWED_COMMERCIAL_SPDX))
    return {
        "drive_root": drive_root,
        "gt_asset_relpath": gt_rel,
        "views_dir_relpath": views_rel,
        "asset_sha256": str(item.get("asset_sha256", "")),
        "commercial_allowed": commercial_allowed,
    }


def stage_domain_recon_assets(
    suite: str,
    output_dir: Path,
    *,
    suites_dir: Path = DEFAULT_SUITES_DIR,
    source_root: Path | None = None,
    drive_root: str | None = None,
    rclone_config: Path | None = None,
    stage_procedural_pack: bool = False,
    include_views: bool = False,
    commercial_only: bool = False,
) -> dict[str, Any]:
    """Stage Domain Recon assets into *output_dir* and emit SHA-256 verified suite manifests."""
    if not stage_procedural_pack and source_root is None and not drive_root:
        raise ContractValidationError(
            "Must specify one staging source: --stage-procedural-pack, --source-root, or --drive-root.",
            agent_fix_hint="Pass --stage-procedural-pack for offline deterministic assets or --source-root/--drive-root.",
        )

    suite_files = resolve_suite_files(suite, suites_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    staged_suites_summary: list[dict[str, Any]] = []
    total_assets = 0

    for sf in suite_files:
        if not sf.is_file():
            raise AssetNotFoundError(
                f"Domain suite manifest not found: {sf}",
                agent_fix_hint="Check --suites-dir (default: benchmarks/recon_bench/domains).",
            )
        raw = json.loads(sf.read_text(encoding="utf-8"))
        suite_id = str(raw.get("suite_id", sf.stem))
        suite_domain = str(raw.get("domain", ""))
        suite_drive_root = str(raw.get("drive_root") or f"{DEFAULT_DRIVE_BASE}/{suite_domain}")
        assets_raw = raw.get("assets", [])
        if not isinstance(assets_raw, list) or not assets_raw:
            raise ContractValidationError(f"Domain suite '{suite_id}' contains no assets.")

        updated_entries: list[dict[str, Any]] = []
        for item in assets_raw:
            spec = AssetReconSpec.model_validate(item)
            meta = _canonical_asset_defaults(item, suite_domain, suite_drive_root)
            if (meta["commercial_allowed"] or commercial_only) and (
                spec.spdx_license not in ALLOWED_COMMERCIAL_SPDX
            ):
                raise ContractValidationError(
                    f"Domain asset '{spec.asset_id}' violates commercial SPDX whitelist "
                    f"({spec.spdx_license}, NEG-RB01)."
                )
            if commercial_only and not meta["commercial_allowed"]:
                raise ContractValidationError(
                    f"Domain asset '{spec.asset_id}' has commercial_allowed=False under --commercial-only."
                )

            gt_rel = str(meta["gt_asset_relpath"])
            views_rel = str(meta["views_dir_relpath"])
            out_asset = output_dir / gt_rel
            out_views = output_dir / views_rel

            if stage_procedural_pack:
                _generate_procedural_domain_asset(
                    spec,
                    out_asset,
                    views_dir=out_views,
                )
            elif source_root is not None:
                src_cand = source_root / gt_rel
                if not src_cand.is_file():
                    alt_cand = source_root / Path(gt_rel).name
                    if alt_cand.is_file():
                        src_cand = alt_cand
                if not src_cand.is_file():
                    raise AssetNotFoundError(
                        f"Missing source domain asset for '{spec.asset_id}': {src_cand}",
                        agent_fix_hint="Stage source domain assets under --source-root or pass --stage-procedural-pack.",
                    )
                out_asset.parent.mkdir(parents=True, exist_ok=True)
                out_asset.write_bytes(src_cand.read_bytes())
                if include_views:
                    src_views = source_root / views_rel
                    if not src_views.is_dir():
                        raise AssetNotFoundError(
                            f"Missing source views dir for '{spec.asset_id}': {src_views}",
                            agent_fix_hint="Stage views under --source-root or omit --include-views.",
                        )
                    shutil.copytree(src_views, out_views, dirs_exist_ok=True)
            elif drive_root:
                out_asset.parent.mkdir(parents=True, exist_ok=True)
                remote_root = drive_root.rstrip("/")
                cmd = [
                    *_rclone_base_cmd(rclone_config),
                    "copyto",
                    f"{remote_root}/{gt_rel}",
                    str(out_asset),
                ]
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise AssetNotFoundError(
                        f"rclone failed for domain asset '{spec.asset_id}': {proc.stderr.strip()}",
                        agent_fix_hint="Verify rclone credentials and --drive-root path.",
                    )
                if include_views:
                    out_views.mkdir(parents=True, exist_ok=True)
                    vcmd = [
                        *_rclone_base_cmd(rclone_config),
                        "copy",
                        f"{remote_root}/{views_rel}",
                        str(out_views),
                    ]
                    vproc = subprocess.run(vcmd, check=False, capture_output=True, text=True)
                    if vproc.returncode != 0:
                        raise AssetNotFoundError(
                            f"rclone views copy failed for '{spec.asset_id}': {vproc.stderr.strip()}",
                            agent_fix_hint="Verify Drive views directory or omit --include-views.",
                        )

            sha = _sha256_file(out_asset)
            updated_item = dict(item)
            updated_item["drive_root"] = meta["drive_root"]
            updated_item["gt_asset_relpath"] = gt_rel
            updated_item["views_dir_relpath"] = views_rel
            updated_item["asset_sha256"] = sha
            updated_item["commercial_allowed"] = meta["commercial_allowed"]
            updated_entries.append(updated_item)
            total_assets += 1

        staged_suite = dict(raw)
        staged_suite["drive_root"] = suite_drive_root
        staged_suite["assets"] = updated_entries
        out_suite_path = output_dir / sf.name
        out_suite_path.write_text(json.dumps(staged_suite, indent=2) + "\n", encoding="utf-8")
        staged_suites_summary.append(
            {
                "suite_id": suite_id,
                "domain": suite_domain,
                "manifest_path": str(out_suite_path),
                "asset_count": len(updated_entries),
            }
        )

    index_payload: dict[str, Any] = {
        "schema_version": "domain_recon_assets_manifest_v1",
        "status": "ok",
        "exit_code": int(ExitCode.OK),
        "output_dir": str(output_dir),
        "total_assets": total_assets,
        "suites": staged_suites_summary,
    }
    (output_dir / "domain_assets_manifest_v1.json").write_text(
        json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
    )
    return index_payload


def verify_domain_recon_assets(
    suite: str,
    data_root: Path,
    *,
    suites_dir: Path | None = None,
    include_views: bool = False,
    commercial_only: bool = False,
) -> dict[str, Any]:
    """Strictly read-only SHA-256 verification of staged Domain Recon assets (``NEG-M89-04``).

    Never creates, updates, or overwrites any manifest or asset file.
    """
    if suites_dir is not None:
        suite_files = resolve_suite_files(suite, suites_dir)
    else:
        # Prefer staged suite manifests inside data_root (read-only), falling back to repo defaults.
        key = suite.strip().lower()
        target_keys = CANONICAL_SUITES if key == "all" else (key,)
        suite_files = []
        for k in target_keys:
            if k not in SUITE_FILE_MAP:
                raise ContractValidationError(
                    f"Unknown domain recon suite: {suite!r}.",
                    agent_fix_hint="Pass --suite hair, apparel, footwear, jewelry, or all.",
                )
            fname = SUITE_FILE_MAP[k]
            staged_candidate = data_root / fname
            suite_files.append(
                staged_candidate if staged_candidate.is_file() else (DEFAULT_SUITES_DIR / fname)
            )

    errors: list[str] = []
    checked_assets = 0
    checked_suites: list[str] = []

    for sf in suite_files:
        if not sf.is_file():
            errors.append(f"Missing domain suite manifest: '{sf}' (NEG-M89-04)")
            continue
        raw = json.loads(sf.read_text(encoding="utf-8"))
        suite_id = str(raw.get("suite_id", sf.stem))
        suite_domain = str(raw.get("domain", ""))
        suite_drive_root = str(raw.get("drive_root") or f"{DEFAULT_DRIVE_BASE}/{suite_domain}")
        assets_raw = raw.get("assets", [])
        if not isinstance(assets_raw, list) or not assets_raw:
            errors.append(f"Domain suite '{suite_id}' contains no assets (NEG-M89-04)")
            continue

        checked_suites.append(suite_id)
        for item in assets_raw:
            spec = AssetReconSpec.model_validate(item)
            checked_assets += 1
            meta = _canonical_asset_defaults(item, suite_domain, suite_drive_root)
            if (meta["commercial_allowed"] or commercial_only) and (
                spec.spdx_license not in ALLOWED_COMMERCIAL_SPDX
            ):
                raise ContractValidationError(
                    f"Domain asset '{spec.asset_id}' violates commercial SPDX whitelist "
                    f"({spec.spdx_license}, NEG-RB01)."
                )
            if commercial_only and not meta["commercial_allowed"]:
                raise ContractValidationError(
                    f"Domain asset '{spec.asset_id}' has commercial_allowed=False under --commercial-only."
                )

            gt_rel = str(item.get("gt_asset_relpath") or "")
            expected_sha = str(item.get("asset_sha256") or "")
            if not gt_rel:
                errors.append(f"{spec.asset_id}: empty gt_asset_relpath (NEG-M89-04)")
            else:
                ap = data_root / gt_rel
                if not ap.is_file() or ap.stat().st_size == 0:
                    errors.append(f"{spec.asset_id}: missing or empty GT asset '{ap}' (NEG-M89-04)")
                elif len(expected_sha) != 64:
                    errors.append(
                        f"{spec.asset_id}: missing or invalid expected asset_sha256 in '{sf.name}' (NEG-M89-04)"
                    )
                else:
                    actual_sha = _sha256_file(ap)
                    if actual_sha.lower() != expected_sha.lower():
                        errors.append(
                            f"{spec.asset_id}: asset_sha256 mismatch for '{ap}' "
                            f"(expected={expected_sha[:12]} actual={actual_sha[:12]}, NEG-M89-04)"
                        )

            if include_views:
                views_rel = str(item.get("views_dir_relpath") or "")
                if not views_rel:
                    errors.append(f"{spec.asset_id}: empty views_dir_relpath (NEG-M89-04)")
                else:
                    vp = data_root / views_rel
                    if not vp.is_dir() or not any(p.is_file() for p in vp.iterdir()):
                        errors.append(
                            f"{spec.asset_id}: missing or empty views dir '{vp}' (NEG-M89-04)"
                        )

    passed = len(errors) == 0
    payload: dict[str, Any] = {
        "status": "ok" if passed else "error",
        "exit_code": int(ExitCode.OK) if passed else int(ExitCode.RESOURCE_MISSING),
        "passed": passed,
        "read_only": True,
        "data_root": str(data_root),
        "checked_suites": checked_suites,
        "checked_assets": checked_assets,
        "include_views": include_views,
        "errors": errors,
    }
    if not passed:
        payload["agent_fix_hint"] = (
            "Re-stage missing or corrupted Domain Recon assets via "
            "scripts/fetch_domain_recon_assets.py --suite all --stage-procedural-pack --output-dir <dir>."
        )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage or verify Domain Recon 4-domain GT asset packs."
    )
    parser.add_argument(
        "--suite",
        choices=("hair", "apparel", "footwear", "jewelry", "all"),
        default="all",
    )
    parser.add_argument(
        "--suites-dir",
        type=Path,
        default=None,
        help="Directory containing *_suite_v1.json manifests (default: benchmarks/recon_bench/domains).",
    )
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--drive-root", type=str, default=None)
    parser.add_argument("--rclone-config", type=Path, default=None)
    parser.add_argument(
        "--stage-procedural-pack",
        action="store_true",
        help="Generate offline permissive CC0/Apache-2.0/MIT minimal domain meshes & metadata.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-views", action="store_true")
    parser.add_argument("--commercial-only", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Strictly read-only SHA-256 verification (exits 20 on missing/tampered assets).",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.verify:
            report = verify_domain_recon_assets(
                args.suite,
                args.output_dir,
                suites_dir=args.suites_dir,
                include_views=args.include_views,
                commercial_only=args.commercial_only,
            )
            if args.json:
                print(json.dumps(report, indent=2))
            elif report["passed"]:
                print(
                    f"Verified {report['checked_assets']} Domain Recon assets across "
                    f"{len(report['checked_suites'])} suite(s) (read-only) in {args.output_dir}"
                )
            else:
                print(
                    f"Domain Recon verification failed ({len(report['errors'])} errors): "
                    + "; ".join(report["errors"][:5]),
                    file=sys.stderr,
                )
            return int(report["exit_code"])

        res = stage_domain_recon_assets(
            args.suite,
            args.output_dir,
            suites_dir=args.suites_dir or DEFAULT_SUITES_DIR,
            source_root=args.source_root,
            drive_root=args.drive_root,
            rclone_config=args.rclone_config,
            stage_procedural_pack=args.stage_procedural_pack,
            include_views=args.include_views,
            commercial_only=args.commercial_only,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"Staged {res['total_assets']} Domain Recon assets across "
                f"{len(res['suites'])} suite(s) -> {args.output_dir}"
            )
        return int(ExitCode.OK)
    except SynapseError as exc:
        err_payload: dict[str, Any] = {
            "status": "error",
            "exit_code": int(exc.exit_code),
            "error": str(exc),
            "agent_fix_hint": exc.agent_fix_hint
            or "Check --suite, --output-dir, and asset integrity.",
        }
        if args.json:
            print(json.dumps(err_payload, indent=2))
        else:
            print(f"Error (exit {int(exc.exit_code)}): {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
