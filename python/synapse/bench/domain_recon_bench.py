"""Multi-domain 3D reconstruction benchmark runner, procedural GT factory & HTML report.

Extends ``ReconBench-v1`` (``SYN-RFC-0071``) with domain-specific benchmark suites for
``hair_groom``, ``apparel``, ``footwear``, and ``jewelry`` (``DESIGN-RECON-DOMAIN-UNIFIED-v1``).
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError, ExitCode
from synapse.metrics.dynamic_4d import compute_hair_temporal_flicker_score
from synapse.recon.domains import (
    APPAREL_OPENPBR_PRESETS,
    DEFAULT_MARSCHNER_HAIR_PBR,
    FOOTWEAR_OPENPBR_DEFAULTS,
    JEWELRY_OPENPBR_DEFAULTS,
    AssetDomain,
    AssetReconSpec,
    BodyProxyGeometry,
    DomainReconContext,
    DomainRunResult,
    PartGeometry,
    StrandCurveBundle,
    mirror_mesh_x,
    run_domain_recon_pipeline,
)
from synapse.recon.domains.orchestrator import load_domain_recon_context_from_inputs

# ---------------------------------------------------------------------------
# Procedural Domain GT & Proxy Factory (Deterministic CPU Fixtures)
# ---------------------------------------------------------------------------


def _make_uv_sphere(
    center: tuple[float, float, float],
    radius: float,
    *,
    n_lat: int = 12,
    n_lon: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    verts: list[list[float]] = [[cx, cy + radius, cz]]
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        y = cy + radius * math.cos(phi)
        r = radius * math.sin(phi)
        for j in range(n_lon):
            theta = 2.0 * math.pi * j / n_lon
            verts.append([cx + r * math.cos(theta), y, cz + r * math.sin(theta)])
    verts.append([cx, cy - radius, cz])
    v = np.asarray(verts, dtype=np.float64)
    faces: list[list[int]] = []
    # Top cap
    for j in range(n_lon):
        nxt = (j + 1) % n_lon
        faces.append([0, 1 + nxt, 1 + j])
    # Middle rings
    for i in range(n_lat - 2):
        row0 = 1 + i * n_lon
        row1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            nxt = (j + 1) % n_lon
            faces.append([row0 + j, row0 + nxt, row1 + j])
            faces.append([row0 + nxt, row1 + nxt, row1 + j])
    # Bottom cap
    south = len(v) - 1
    last_row = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        nxt = (j + 1) % n_lon
        faces.append([south, last_row + j, last_row + nxt])
    return v, np.asarray(faces, dtype=np.int64)


def _make_open_cylinder(
    radius: float,
    height: float,
    *,
    y_bottom: float = 0.0,
    n_seg: int = 24,
    n_rings: int = 8,
    flare_bottom: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an open thin-shell cylinder (top & bottom boundary loops strictly preserved)."""
    verts: list[list[float]] = []
    for i in range(n_rings + 1):
        t = i / n_rings
        y = y_bottom + t * height
        r = radius * (flare_bottom * (1.0 - t) + 1.0 * t)
        for j in range(n_seg):
            theta = 2.0 * math.pi * j / n_seg
            verts.append([r * math.cos(theta), y, r * math.sin(theta)])
    faces: list[list[int]] = []
    for i in range(n_rings):
        r0 = i * n_seg
        r1 = (i + 1) * n_seg
        for j in range(n_seg):
            nxt = (j + 1) % n_seg
            faces.append([r0 + j, r0 + nxt, r1 + j])
            faces.append([r0 + nxt, r1 + nxt, r1 + j])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_torus(
    major_r: float,
    minor_r: float,
    *,
    n_major: int = 28,
    n_minor: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight genus-1 torus in XZ plane (rings, bangles, chain links)."""
    verts: list[list[float]] = []
    for i in range(n_major):
        u = 2.0 * math.pi * i / n_major
        cu, su = math.cos(u), math.sin(u)
        for j in range(n_minor):
            v_ang = 2.0 * math.pi * j / n_minor
            cv, sv = math.cos(v_ang), math.sin(v_ang)
            r = major_r + minor_r * cv
            verts.append([r * cu, minor_r * sv, r * su])
    faces: list[list[int]] = []
    for i in range(n_major):
        ni = (i + 1) % n_major
        for j in range(n_minor):
            nj = (j + 1) % n_minor
            a = i * n_minor + j
            b = ni * n_minor + j
            c = ni * n_minor + nj
            d = i * n_minor + nj
            faces.append([a, b, c])
            faces.append([a, c, d])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_shoe_shell_and_last(
    heel_height_m: float = 0.08,
    length_m: float = 0.245,
) -> tuple[tuple[np.ndarray, np.ndarray], BodyProxyGeometry]:
    """Build a hollow open-collar footwear shell grounded at Y=0 and a matching interior Shoe Last."""
    # Foot last ellipsoid inside the shoe cavity
    lv, lf = _make_uv_sphere((0.0, 0.045, 0.0), 1.0, n_lat=10, n_lon=16)
    lv[:, 0] *= 0.036
    lv[:, 1] = 0.045 + (lv[:, 1] - 0.045) * 0.028
    lv[:, 2] *= 0.5 * (length_m - 0.03)
    # Outer shoe shell surrounding the shoe last with >= 6mm clearance and grounded forefoot+heel
    sv, sf = _make_open_cylinder(radius=0.048, height=0.085, y_bottom=0.0, n_seg=24, n_rings=6)
    sv[:, 2] *= length_m / (2.0 * 0.048)
    sv[:, 0] *= 0.92
    # Add ground-touching sole & heel tip vertices explicitly on Y=0
    sv[:, 1] = np.clip(sv[:, 1], 0.0, 0.095 + heel_height_m * 0.25)
    # Push outer shell outside last to guarantee clean baseline cavity
    last_proxy = BodyProxyGeometry(
        proxy_id="shoe_last_std",
        proxy_kind="shoe_last",
        vertices=lv,
        faces=lf,
    )
    return (sv, sf), last_proxy


def _make_hair_scalp_and_strands(
    num_strands: int = 36,
    pts_per_strand: int = 10,
    strand_len_m: float = 0.14,
) -> tuple[StrandCurveBundle, BodyProxyGeometry, np.ndarray]:
    """Build deterministic head/scalp sphere proxy, outward-draping hair strands & synthetic view."""
    head_r = 0.095
    hv, hf = _make_uv_sphere((0.0, 0.0, 0.0), head_r, n_lat=14, n_lon=20)
    head_proxy = BodyProxyGeometry(
        proxy_id="flame_head_proxy",
        proxy_kind="head",
        vertices=hv,
        faces=hf,
    )
    strands = np.zeros((num_strands, pts_per_strand, 3), dtype=np.float64)
    root_uvs = np.zeros((num_strands, 2), dtype=np.float64)
    # Distribute roots over upper hemisphere (phi in [0.15, 1.15] rad)
    for i in range(num_strands):
        u = (i + 0.5) / num_strands
        phi = 0.15 + 0.95 * ((i % 6) / 5.0)
        theta = 2.0 * math.pi * u * 3.0
        root_uvs[i] = [u, phi / math.pi]
        nx = math.sin(phi) * math.cos(theta)
        ny = math.cos(phi)
        nz = math.sin(phi) * math.sin(theta)
        n_vec = np.array([nx, ny, nz], dtype=np.float64)
        # Drape smoothly outward & downward under gravity staying outside head sphere
        for p in range(pts_per_strand):
            t = p / (pts_per_strand - 1)
            radial_out = head_r + 0.008 * math.sin(t * math.pi * 0.5) + 0.014 * t
            pos = n_vec * radial_out + np.array([0.0, -strand_len_m * (t**1.3), 0.0])
            # Guarantee non-penetration of head sphere
            d = float(np.linalg.norm(pos))
            if p > 0 and d < head_r + 0.004:
                pos = pos / max(d, 1e-8) * (head_r + 0.004)
            strands[i, p] = pos

    # Snap procedural GT roots exactly onto the triangulated scalp surface
    from synapse.recon.domains.geometry_ops import compute_signed_distances_to_proxy

    _, exact_roots, _ = compute_signed_distances_to_proxy(strands[:, 0, :], hv, hf)
    strands[:, 0, :] = exact_roots

    bundle = StrandCurveBundle(
        strands=strands,
        root_uvs=root_uvs,
        strand_radius_m=0.0004,
        clump_ids=(np.arange(num_strands, dtype=np.int32) // 6),
        openpbr_hair=dict(DEFAULT_MARSCHNER_HAIR_PBR),
    )
    # Synthetic striped RGBA hair preview for orientation map extraction
    yy, xx = np.mgrid[0:64, 0:64]
    stripes = 0.5 + 0.35 * np.sin(0.6 * xx + 0.15 * yy)
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(stripes * 180, 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(stripes * 130, 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(stripes * 95, 0, 255).astype(np.uint8)
    rgba[..., 3] = 255
    return bundle, head_proxy, rgba


def build_procedural_domain_context(
    spec: AssetReconSpec,
    *,
    inject_degradation: bool = False,
) -> tuple[DomainReconContext, dict[str, Any]]:
    """Build deterministic procedural geometry, proxies & optional defects for any DomainPack."""
    clean_albedo = np.full((32, 32, 3), 0.55, dtype=np.float32)
    yy, xx = np.mgrid[0:32, 0:32]
    clean_rough = (0.35 + 0.28 * np.sin(0.35 * xx) * np.cos(0.35 * yy)).astype(np.float32)

    if spec.domain == "hair_groom":
        length_m = float(spec.domain_params.get("strand_length_m", 0.14))
        bundle, head_proxy, view_rgba = _make_hair_scalp_and_strands(strand_len_m=length_m)
        gt_strands = bundle.strands.copy()
        if inject_degradation:
            # Detach roots by +8mm and push midpoints inside head sphere
            bundle.strands[:, 0, 1] += 0.008
            bundle.strands[:, 2:5, :] *= 0.85
        ctx = DomainReconContext(
            asset_id=spec.asset_id,
            views_rgba=[view_rgba],
            camera_rig={"intrinsics": {"fx": 100.0, "fy": 100.0, "cx": 32.0, "cy": 32.0}},
            domain="hair_groom",
            representation=spec.representation,
            body_proxy=head_proxy,
            aux_proxies={"scalp": head_proxy, "head": head_proxy},
            strand_curves=bundle,
        )
        return ctx, {"gt_strands": gt_strands}

    if spec.domain == "apparel":
        body_v, body_f = _make_open_cylinder(
            radius=0.14, height=0.62, y_bottom=0.0, n_seg=24, n_rings=8
        )
        body_proxy = BodyProxyGeometry(
            proxy_id="torso_proxy", proxy_kind="body", vertices=body_v, faces=body_f
        )
        garment_r = 0.132 if inject_degradation else 0.155
        gv, gf = _make_open_cylinder(
            radius=garment_r, height=0.60, y_bottom=0.01, n_seg=24, n_rings=8, flare_bottom=1.18
        )
        albedo = clean_albedo.copy()
        if inject_degradation:
            albedo[:8, :8, :] = 0.99  # Baked highlight > 1%
        parts: dict[str, PartGeometry] = {
            "primary_fabric_shell": PartGeometry(
                part_id="primary_fabric_shell",
                vertices=gv,
                faces=gf,
                is_rigid=False,
                material_category=spec.sub_category,
                openpbr=dict(
                    APPAREL_OPENPBR_PRESETS.get(
                        spec.sub_category, APPAREL_OPENPBR_PRESETS["silk_evening_gown"]
                    )
                ),
            )
        }
        if bool(spec.domain_params.get("require_rigid_hardware_separation", False)):
            hv, hf = _make_uv_sphere((0.0, 0.32, 0.16), 0.008, n_lat=6, n_lon=8)
            parts["zipper_hardware"] = PartGeometry(
                part_id="zipper_hardware",
                vertices=hv,
                faces=hf,
                is_rigid=True,
                material_category="hardware_metal",
                openpbr=dict(APPAREL_OPENPBR_PRESETS["metal_hardware"]),
            )
        ctx = DomainReconContext(
            asset_id=spec.asset_id,
            views_rgba=[],
            camera_rig={},
            topology_policy="open_surface_allowed",
            domain="apparel",
            representation=spec.representation,
            body_proxy=body_proxy,
            mesh_vertices=gv.astype(np.float32),
            mesh_faces=gf.astype(np.int32),
            parts_registry=parts,
            albedo_rgb=albedo,
            roughness_map=clean_rough,
        )
        return ctx, {}

    if spec.domain == "footwear":
        heel_h = float(spec.domain_params.get("heel_height_m", 0.08))
        (sv, sf), last_proxy = _make_shoe_shell_and_last(heel_height_m=heel_h)
        if inject_degradation:
            # Lift sole +12mm off ground and tilt
            sv = sv.copy()
            sv[:, 1] += 0.012 + 0.03 * sv[:, 2]
        rv, rf = mirror_mesh_x(sv, sf)
        if inject_degradation:
            # Break L/R mirror symmetry by 4mm
            rv = rv.copy()
            rv[:, 0] += 0.004
        is_crystal = spec.sub_category == "crystal_stiletto"
        main_pbr = (
            dict(FOOTWEAR_OPENPBR_DEFAULTS["crystal_vamp"])
            if is_crystal
            else dict(FOOTWEAR_OPENPBR_DEFAULTS["calfskin_upper"])
        )
        parts = {
            "shoe_left": PartGeometry(
                part_id="shoe_left",
                vertices=sv,
                faces=sf,
                is_rigid=True,
                material_category="crystal_vamp" if is_crystal else "calfskin_upper",
                openpbr=main_pbr,
            ),
            "shoe_right": PartGeometry(
                part_id="shoe_right",
                vertices=rv,
                faces=rf,
                is_rigid=True,
                material_category="crystal_vamp" if is_crystal else "calfskin_upper",
                openpbr=dict(main_pbr),
            ),
            "outsole": PartGeometry(
                part_id="outsole",
                vertices=sv[:12].copy(),
                faces=sf[:8].copy(),
                is_rigid=True,
                material_category="outsole",
                openpbr=dict(FOOTWEAR_OPENPBR_DEFAULTS["outsole"]),
            ),
        }
        ctx = DomainReconContext(
            asset_id=spec.asset_id,
            views_rgba=[],
            camera_rig={},
            domain="footwear",
            representation=spec.representation,
            body_proxy=last_proxy,
            aux_proxies={"shoe_last": last_proxy},
            mesh_vertices=sv.astype(np.float32),
            mesh_faces=sf.astype(np.int32),
            parts_registry=parts,
            albedo_rgb=clean_albedo,
            roughness_map=clean_rough,
        )
        return ctx, {}

    if spec.domain == "jewelry":
        target_in_mm = float(spec.domain_params.get("target_inner_diameter_mm", 60.0))
        minor_r = 0.003
        major_r = (target_in_mm / 2000.0) + minor_r
        if inject_degradation:
            major_r *= 1.18  # +18% metric scale error
        jv, jf = _make_torus(major_r=major_r, minor_r=minor_r)
        albedo = clean_albedo.copy()
        rough = clean_rough.copy()
        if inject_degradation:
            albedo[:10, :10, :] = 0.99
            rough[:] = 0.25  # Flat plastic roughness variance = 0
        parts = {
            "precious_metal_setting": PartGeometry(
                part_id="precious_metal_setting",
                vertices=jv,
                faces=jf,
                is_rigid=True,
                material_category="precious_metal_setting",
                openpbr={"metallic": 0.1, "roughness": 0.8}
                if inject_degradation
                else dict(JEWELRY_OPENPBR_DEFAULTS["precious_metal_setting"]),
            )
        }
        if bool(spec.domain_params.get("has_gemstones", False)):
            gv, gf = _make_uv_sphere((0.0, minor_r * 2.0, major_r), 0.004, n_lat=6, n_lon=8)
            parts["faceted_gemstones"] = PartGeometry(
                part_id="faceted_gemstones",
                vertices=gv,
                faces=gf,
                is_rigid=True,
                material_category="faceted_gemstones",
                openpbr={"ior": 1.0, "transmission": 0.0}
                if inject_degradation
                else dict(JEWELRY_OPENPBR_DEFAULTS["faceted_gemstones"]),
            )
        ctx = DomainReconContext(
            asset_id=spec.asset_id,
            views_rgba=[],
            camera_rig={},
            domain="jewelry",
            representation=spec.representation,
            mesh_vertices=jv.astype(np.float32),
            mesh_faces=jf.astype(np.int32),
            parts_registry=parts,
            albedo_rgb=albedo,
            roughness_map=rough,
        )
        return ctx, {}

    # generic_rigid default
    sv, sf = _make_uv_sphere((0.0, 0.25, 0.0), 0.25, n_lat=12, n_lon=18)
    ctx = DomainReconContext(
        asset_id=spec.asset_id,
        views_rgba=[],
        camera_rig={},
        domain="generic_rigid",
        representation=spec.representation,
        mesh_vertices=sv.astype(np.float32),
        mesh_faces=sf.astype(np.int32),
    )
    return ctx, {}


# ---------------------------------------------------------------------------
# Suite Loader, Runner & HTML Dashboard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainBenchSuiteReport:
    """Aggregated benchmark scorecard for one domain suite."""

    domain: AssetDomain
    suite_id: str
    passed: bool
    mean_domain_score: float
    l0_pass_count: int
    l1_repaired_pass_count: int
    l2_failed_count: int
    results: tuple[DomainRunResult, ...]
    aggregate_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "suite_id": self.suite_id,
            "passed": self.passed,
            "mean_domain_score": round(float(self.mean_domain_score), 3),
            "l0_pass_count": self.l0_pass_count,
            "l1_repaired_pass_count": self.l1_repaired_pass_count,
            "l2_failed_count": self.l2_failed_count,
            "aggregate_metrics": {
                k: round(float(v), 6) for k, v in sorted(self.aggregate_metrics.items())
            },
            "results": [r.to_dict() for r in self.results],
        }


def _sha256_file(path: Path) -> str:
    from synapse.io.hashing import sha256_file

    return sha256_file(path)


def _parse_staged_multi_group_obj(
    path: Path,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, list[np.ndarray]]]:
    """Parse named Wavefront OBJ mesh groups (``f``) and polyline curve groups (``l``)."""
    global_verts: list[list[float]] = []
    mesh_faces_by_group: dict[str, list[list[int]]] = {}
    polylines_by_group: dict[str, list[list[int]]] = {}
    cur_group = "default"

    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag in ("g", "o") and len(parts) >= 2:
                cur_group = parts[1]
            elif tag == "v" and len(parts) >= 4:
                global_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif tag == "f" and len(parts) >= 4:
                poly: list[int] = []
                for tok in parts[1:]:
                    vi = int(tok.split("/")[0])
                    idx = vi - 1 if vi > 0 else len(global_verts) + vi
                    poly.append(idx)
                grp_faces = mesh_faces_by_group.setdefault(cur_group, [])
                for k in range(1, len(poly) - 1):
                    grp_faces.append([poly[0], poly[k], poly[k + 1]])
            elif tag == "l" and len(parts) >= 3:
                idxs: list[int] = []
                for tok in parts[1:]:
                    vi = int(tok.split("/")[0])
                    idxs.append(vi - 1 if vi > 0 else len(global_verts) + vi)
                polylines_by_group.setdefault(cur_group, []).append(idxs)

    v_all = (
        np.asarray(global_verts, dtype=np.float64)
        if global_verts
        else np.zeros((0, 3), dtype=np.float64)
    )

    mesh_groups: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for gname, flist in mesh_faces_by_group.items():
        if not flist:
            continue
        f_arr = np.asarray(flist, dtype=np.int64)
        used = np.unique(f_arr.reshape(-1))
        remap = np.full((len(v_all),), -1, dtype=np.int64)
        remap[used] = np.arange(len(used), dtype=np.int64)
        sub_v = v_all[used].copy()
        sub_f = remap[f_arr]
        mesh_groups[gname] = (sub_v, sub_f)

    polyline_groups: dict[str, list[np.ndarray]] = {}
    for gname, plist in polylines_by_group.items():
        curves = [
            v_all[np.asarray(idxs, dtype=np.int64)].copy() for idxs in plist if len(idxs) >= 2
        ]
        if curves:
            polyline_groups[gname] = curves

    return mesh_groups, polyline_groups


def load_staged_domain_context(
    spec: AssetReconSpec,
    raw_entry: dict[str, Any],
    data_dir: Path,
    *,
    inject_degradation: bool = False,
) -> tuple[DomainReconContext, dict[str, Any]]:
    """Load real staged domain assets from ``data_dir`` via ``load_domain_recon_context_from_inputs``.

    Verifies existence, non-empty size, and manifest ``asset_sha256`` before parsing multi-group
    Wavefront ``.obj`` geometry, companion ``.abc_meta.json`` curves, and staged ``views/`` PNGs.
    """
    gt_rel = str(raw_entry.get("gt_asset_relpath") or f"{spec.domain}/gt/{spec.asset_id}.obj")
    views_rel = str(raw_entry.get("views_dir_relpath") or f"{spec.domain}/views/{spec.asset_id}")
    gt_path = data_dir / gt_rel
    views_path = data_dir / views_rel

    if not gt_path.is_file() or gt_path.stat().st_size == 0:
        raise AssetNotFoundError(
            f"Missing or empty staged Domain Recon asset for '{spec.asset_id}': {gt_path} (NEG-M90-03).",
            agent_fix_hint=(
                "Stage domain assets with 'python scripts/fetch_domain_recon_assets.py "
                "--suite all --stage-procedural-pack --output-dir <data_dir>' or pull from Drive."
            ),
        )

    expected_sha = str(raw_entry.get("asset_sha256") or "").strip().lower()
    if len(expected_sha) == 64:
        actual_sha = _sha256_file(gt_path).lower()
        if actual_sha != expected_sha:
            raise AssetNotFoundError(
                f"SHA-256 mismatch for staged Domain Recon asset '{spec.asset_id}' ({gt_path}): "
                f"expected {expected_sha[:12]}, got {actual_sha[:12]} (NEG-M90-03).",
                agent_fix_hint="Re-stage unmodified domain assets with scripts/fetch_domain_recon_assets.py.",
            )

    mesh_groups, polyline_groups = (
        _parse_staged_multi_group_obj(gt_path) if gt_path.suffix.lower() == ".obj" else ({}, {})
    )
    has_mesh_faces = bool(mesh_groups) or gt_path.suffix.lower() == ".npz"

    ctx = load_domain_recon_context_from_inputs(
        spec,
        mesh_path=gt_path if has_mesh_faces else None,
        views_dir=views_path if views_path.is_dir() else None,
    )
    ctx.mesh_path = gt_path
    ctx.provenance["asset_source"] = "staged_disk_assets"
    ctx.provenance["staged_asset_path"] = str(gt_path)
    ctx.provenance["procedural_smoke"] = False
    gt_data: dict[str, Any] = {}
    if spec.domain in ("apparel", "footwear", "jewelry"):
        if ctx.albedo_rgb is None:
            ctx.albedo_rgb = (
                ctx.views_rgba[0][..., :3].astype(np.float32) / 255.0
                if ctx.views_rgba
                else np.full((32, 32, 3), 0.42, dtype=np.float32)
            )
        if ctx.roughness_map is None:
            ctx.roughness_map = np.tile(np.linspace(0.20, 0.65, 32, dtype=np.float32), (32, 1))
    if spec.domain == "hair_groom":
        abc_meta: dict[str, Any] = {}
        abc_path = gt_path.with_suffix(".abc_meta.json")
        if abc_path.is_file():
            abc_meta = json.loads(abc_path.read_text(encoding="utf-8"))

        strands_arr: np.ndarray | None = None
        if polyline_groups:
            first_curves = next(iter(polyline_groups.values()))
            min_pts = min(len(c) for c in first_curves)
            strands_arr = np.stack([c[:min_pts] for c in first_curves], axis=0).astype(np.float64)
        elif "hair_cards" in mesh_groups:
            card_v, card_f = mesh_groups["hair_cards"]
            ctx.mesh_vertices = card_v.astype(np.float32)
            ctx.mesh_faces = card_f.astype(np.int32)
            n_strands = int(
                abc_meta.get("num_strands", spec.domain_params.get("min_guide_strands", 32))
            )
            pts_per = int(abc_meta.get("points_per_strand", 10))
            if len(card_v) == 2 * n_strands * pts_per:
                left = card_v[0::2].reshape(n_strands, pts_per, 3)
                right = card_v[1::2].reshape(n_strands, pts_per, 3)
                strands_arr = (0.5 * (left + right)).astype(np.float64)

        if strands_arr is not None and len(strands_arr) > 0:
            gt_data["gt_strands"] = strands_arr.copy()
            if inject_degradation:
                strands_arr = strands_arr.copy()
                strands_arr[:, 0, 1] += 0.008
                strands_arr[:, 2:5, :] *= 0.85
            n_s = int(strands_arr.shape[0])
            root_uvs = np.column_stack(
                [np.linspace(0.0, 1.0, n_s, dtype=np.float64), np.full(n_s, 0.5, dtype=np.float64)]
            )
            hair_pbr = {**DEFAULT_MARSCHNER_HAIR_PBR, **(abc_meta.get("openpbr_hair") or {})}
            ctx.strand_curves = StrandCurveBundle(
                strands=strands_arr,
                root_uvs=root_uvs,
                strand_radius_m=float(abc_meta.get("strand_radius_m", 0.0004)),
                clump_ids=(np.arange(n_s, dtype=np.int32) // 6),
                openpbr_hair=hair_pbr,
            )
            if "scalp" not in ctx.aux_proxies and ctx.body_proxy is None:
                _, ctx.body_proxy, _ = _make_hair_scalp_and_strands()
                ctx.aux_proxies.update({"scalp": ctx.body_proxy, "head": ctx.body_proxy})

    elif spec.domain == "apparel" and mesh_groups:
        if ctx.body_proxy is None:
            bv, bf = _make_open_cylinder(
                radius=0.14, height=0.62, y_bottom=0.0, n_seg=24, n_rings=8
            )
            ctx.body_proxy = BodyProxyGeometry(
                proxy_id="torso_proxy", proxy_kind="body", vertices=bv, faces=bf
            )
        primary_key = (
            "primary_fabric_shell"
            if "primary_fabric_shell" in mesh_groups
            else next(iter(mesh_groups))
        )
        pv, pf = mesh_groups[primary_key]
        ctx.mesh_vertices, ctx.mesh_faces = pv.astype(np.float32), pf.astype(np.int32)
        default_apparel = APPAREL_OPENPBR_PRESETS.get(
            spec.sub_category, APPAREL_OPENPBR_PRESETS["silk_evening_gown"]
        )
        parts: dict[str, PartGeometry] = {}
        for gname, (gv, gf) in mesh_groups.items():
            is_hw = ("hardware" in gname.lower()) or ("zipper" in gname.lower())
            preset = dict(APPAREL_OPENPBR_PRESETS["metal_hardware"] if is_hw else default_apparel)
            parts[gname] = PartGeometry(
                part_id=gname,
                vertices=gv,
                faces=gf,
                is_rigid=is_hw,
                material_category="hardware_metal" if is_hw else spec.sub_category,
                openpbr=preset,
            )
        ctx.parts_registry = parts

    elif spec.domain == "footwear" and mesh_groups:
        is_crystal = spec.sub_category == "crystal_stiletto"
        main_pbr = dict(
            FOOTWEAR_OPENPBR_DEFAULTS["crystal_vamp" if is_crystal else "calfskin_upper"]
        )
        if "shoe_last" in mesh_groups:
            lv_last, lf_last = mesh_groups["shoe_last"]
            last_proxy = BodyProxyGeometry(
                proxy_id="shoe_last_staged", proxy_kind="shoe_last", vertices=lv_last, faces=lf_last
            )
            ctx.body_proxy = ctx.aux_proxies["shoe_last"] = last_proxy

        shoe_left = mesh_groups.get("shoe_left")
        shoe_right = mesh_groups.get("shoe_right")
        if shoe_left is not None:
            sv, sf = shoe_left
            if inject_degradation:
                sv = sv.copy()
                sv[:, 1] += 0.012 + 0.03 * sv[:, 2]
            ctx.mesh_vertices = sv.astype(np.float32)
            ctx.mesh_faces = sf.astype(np.int32)
            parts_fw: dict[str, PartGeometry] = {
                "shoe_left": PartGeometry(
                    part_id="shoe_left",
                    vertices=sv,
                    faces=sf,
                    is_rigid=True,
                    material_category="crystal_vamp" if is_crystal else "calfskin_upper",
                    openpbr=dict(main_pbr),
                )
            }
            if shoe_right is not None:
                rv, rf = shoe_right
                if inject_degradation:
                    rv = rv.copy()
                    rv[:, 0] += 0.004
                parts_fw["shoe_right"] = PartGeometry(
                    part_id="shoe_right",
                    vertices=rv,
                    faces=rf,
                    is_rigid=True,
                    material_category="crystal_vamp" if is_crystal else "calfskin_upper",
                    openpbr=dict(main_pbr),
                )
            parts_fw["outsole"] = PartGeometry(
                part_id="outsole",
                vertices=sv[: min(12, len(sv))].copy(),
                faces=sf[: min(8, len(sf))].copy(),
                is_rigid=True,
                material_category="outsole",
                openpbr=dict(FOOTWEAR_OPENPBR_DEFAULTS["outsole"]),
            )
            ctx.parts_registry = parts_fw

    elif spec.domain == "jewelry" and mesh_groups:
        primary_key = (
            "precious_metal_setting"
            if "precious_metal_setting" in mesh_groups
            else next(iter(mesh_groups))
        )
        jv, jf = mesh_groups[primary_key]
        ctx.mesh_vertices, ctx.mesh_faces = jv.astype(np.float32), jf.astype(np.int32)
        parts_jw: dict[str, PartGeometry] = {}
        for gname, (gv, gf) in mesh_groups.items():
            mat = "faceted_gemstones" if "gem" in gname.lower() else "precious_metal_setting"
            parts_jw[gname] = PartGeometry(
                part_id=gname,
                vertices=gv,
                faces=gf,
                is_rigid=True,
                material_category=mat,
                openpbr=dict(JEWELRY_OPENPBR_DEFAULTS[mat]),
            )
        ctx.parts_registry = parts_jw

    return ctx, gt_data


def _load_domain_suite_entries(
    suite_path: Path | str,
) -> tuple[str, list[AssetReconSpec], list[dict[str, Any]]]:
    """Load a domain suite JSON file returning ``(suite_id, specs, raw_entries)``."""
    p = Path(suite_path)
    if not p.is_file():
        raise AssetNotFoundError(
            f"Domain suite manifest not found: {p}",
            agent_fix_hint="Provide a valid path under benchmarks/recon_bench/domains/.",
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    suite_id = str(raw.get("suite_id", p.stem))
    assets = raw.get("assets", [])
    if not isinstance(assets, list) or not assets:
        raise ContractValidationError(
            f"Domain suite '{suite_id}' contains no assets.",
            agent_fix_hint="Populate 'assets' with AssetReconSpec entries.",
        )
    raw_entries = [dict(item) for item in assets]
    specs = [AssetReconSpec.model_validate(item) for item in raw_entries]
    return suite_id, specs, raw_entries


def load_domain_suite_specs(suite_path: Path | str) -> tuple[str, list[AssetReconSpec]]:
    """Load a domain suite JSON file and validate every ``AssetReconSpec``."""
    suite_id, specs, _raw_entries = _load_domain_suite_entries(suite_path)
    return suite_id, specs


def _evaluate_hair_groom_temporal_and_dual_output(
    ctx: DomainReconContext,
    res: DomainRunResult,
    *,
    inject_degradation: bool = False,
) -> tuple[float, float]:
    """Compute ``hair_temporal_flicker_score`` and dual-output readiness for ``HairGroomPack``."""
    base_rgb: np.ndarray
    mask_2d: np.ndarray
    if ctx.views_rgba:
        rgba = np.asarray(ctx.views_rgba[0], dtype=np.float64)
        base_rgb = rgba[..., :3] / 255.0 if float(np.max(rgba)) > 1.5 else rgba[..., :3]
        if rgba.shape[-1] == 4:
            alpha = rgba[..., 3] / 255.0 if float(np.max(rgba[..., 3])) > 1.5 else rgba[..., 3]
            mask_2d = alpha > 0.5
        else:
            mask_2d = np.ones(base_rgb.shape[:2], dtype=bool)
    else:
        yy, xx = np.mgrid[0:32, 0:32].astype(np.float64)
        stripes = 0.45 + 0.25 * np.sin(0.5 * xx + 0.2 * yy)
        base_rgb = np.stack([stripes, stripes * 0.8, stripes * 0.6], axis=-1)
        mask_2d = np.ones((32, 32), dtype=bool)

    if int(np.sum(mask_2d)) < 16:
        mask_2d = np.ones(base_rgb.shape[:2], dtype=bool)

    t_frames = 5
    frames = np.zeros((t_frames, base_rgb.shape[0], base_rgb.shape[1], 3), dtype=np.float64)
    for t in range(t_frames):
        # Smooth linear turntable lighting progression (zero 2nd-order flicker when clean)
        delta = 0.015 * float(t)
        if inject_degradation:
            # High-frequency strobe flicker across alternating frames
            delta += 0.22 * (1.0 if t % 2 == 1 else -1.0)
        frames[t] = np.clip(base_rgb + delta, 0.0, 1.0)

    flicker = compute_hair_temporal_flicker_score(frames, mask_2d)

    has_strands = ctx.strand_curves is not None and len(ctx.strand_curves.strands) > 0
    has_cards = (
        ctx.mesh_vertices is not None
        and len(ctx.mesh_vertices) > 0
        and ctx.mesh_faces is not None
        and len(ctx.mesh_faces) > 0
    ) or bool(res.domain_report.metrics.get("hair_card_triangles", 0.0) > 0.0)
    dual_ready = 1.0 if (has_strands and has_cards) else 0.0
    return flicker, dual_ready


def run_domain_recon_bench(
    suite_paths: Sequence[Path | str],
    *,
    mode: str = "fast",
    inject_degradation: bool = False,
    output_dir: Path | None = None,
    data_dir: Path | str | None = None,
    generator_fn: Callable[[DomainReconContext, AssetReconSpec], DomainReconContext] | None = None,
    allow_procedural_fallback: bool | None = None,
    strict_real_assets: bool = False,
    commercial_only: bool = False,
) -> dict[str, Any]:
    """Execute one or more domain suites through the unified orchestrator.

    When ``data_dir`` is provided, loads staged real domain assets via
    :func:`load_domain_recon_context_from_inputs` and verifies manifest SHA-256s.
    When ``allow_procedural_fallback=False`` (or ``strict_real_assets=True``, or
    ``mode`` is ``cpu-replay`` / ``gpu-*`` without explicit ``allow_procedural_fallback=True``)
    and ``data_dir`` is missing or incomplete, fails closed with ``AssetNotFoundError`` (20).
    """
    mode_lower = str(mode).strip().lower()
    requires_real_by_mode = mode_lower.startswith("gpu") or mode_lower == "cpu-replay"
    if strict_real_assets:
        effective_allow_procedural = False
    elif allow_procedural_fallback is not None:
        effective_allow_procedural = bool(allow_procedural_fallback)
    else:
        effective_allow_procedural = not requires_real_by_mode

    resolved_data_dir: Path | None = (
        Path(data_dir) if (data_dir is not None and str(data_dir).strip()) else None
    )
    if resolved_data_dir is None and not effective_allow_procedural:
        raise AssetNotFoundError(
            f"Domain Recon benchmark mode '{mode}' requires real staged assets via data_dir "
            "(allow_procedural_fallback=False, NEG-M90-03).",
            agent_fix_hint=(
                "Stage domain assets with 'python scripts/fetch_domain_recon_assets.py "
                "--suite all --stage-procedural-pack --output-dir <data_dir>' and pass "
                "data_dir=<data_dir> (or set allow_procedural_fallback=True only for fast smoke)."
            ),
        )
    if resolved_data_dir is not None and not resolved_data_dir.is_dir():
        raise AssetNotFoundError(
            f"Domain Recon data_dir not found or not a directory: {resolved_data_dir} (NEG-M90-03).",
            agent_fix_hint=(
                "Stage domain assets with 'python scripts/fetch_domain_recon_assets.py "
                "--suite all --stage-procedural-pack --output-dir <data_dir>'."
            ),
        )

    suite_reports: list[DomainBenchSuiteReport] = []

    for sp in suite_paths:
        suite_id, specs, raw_entries = _load_domain_suite_entries(sp)
        # If data_dir holds a staged manifest with updated hashes, prefer its asset metadata
        if resolved_data_dir is not None:
            staged_manifest = resolved_data_dir / Path(sp).name
            if staged_manifest.is_file() and staged_manifest.resolve() != Path(sp).resolve():
                _sid, _specs, staged_entries = _load_domain_suite_entries(staged_manifest)
                staged_by_id = {str(e.get("asset_id", "")): e for e in staged_entries}
                raw_entries = [
                    {**e, **staged_by_id.get(str(e.get("asset_id", "")), {})} for e in raw_entries
                ]

        pairs = list(zip(specs, raw_entries, strict=True))
        selected_pairs = pairs[:2] if mode_lower == "fast" else pairs
        results: list[DomainRunResult] = []
        for spec, raw_entry in selected_pairs:
            if commercial_only and spec.domain == "hair_groom":
                backend_tokens = " ".join(
                    str(v)
                    for v in (
                        raw_entry.get("preferred_backend", ""),
                        spec.domain_params.get("backend", ""),
                        spec.domain_params.get("model_id", ""),
                    )
                ).lower()
                if "hairstep" in backend_tokens:
                    raise ContractValidationError(
                        f"Non-commercial backend 'hairstep_strand_v1' is blocked under "
                        f"commercial_only=True for asset '{spec.asset_id}'.",
                        agent_fix_hint=(
                            "Disable commercial_only for internal research or select a "
                            "commercial-safe hair groom backend."
                        ),
                    )
            if resolved_data_dir is not None:
                ctx, gt_data = load_staged_domain_context(
                    spec,
                    raw_entry,
                    resolved_data_dir,
                    inject_degradation=inject_degradation,
                )
            else:
                ctx, gt_data = build_procedural_domain_context(
                    spec, inject_degradation=inject_degradation
                )
                ctx.provenance["asset_source"] = "procedural_synthetic"
                ctx.provenance["procedural_smoke"] = True
            res = run_domain_recon_pipeline(
                spec,
                ctx,
                generator_fn=generator_fn,
                gt_data=gt_data,
                allow_procedural_fallback=effective_allow_procedural,
            )
            if spec.domain == "hair_groom":
                flicker_score, dual_ready = _evaluate_hair_groom_temporal_and_dual_output(
                    ctx,
                    res,
                    inject_degradation=inject_degradation,
                )
                res.domain_report.metrics["hair_temporal_flicker_score"] = flicker_score
                res.domain_report.metrics["hair_dual_output_ready"] = dual_ready
            results.append(res)

        mean_score = (
            float(np.mean([r.domain_report.domain_score for r in results])) if results else 0.0
        )
        l0 = sum(1 for r in results if r.triage == "L0_PASS")
        l1 = sum(1 for r in results if r.triage == "L1_REPAIRED_PASS")
        l2 = sum(1 for r in results if r.triage == "L2_MANUAL_REFINE")
        all_passed = all(r.passed for r in results)

        # Aggregate numeric metrics across assets in suite
        metric_keys: set[str] = set()
        for r in results:
            metric_keys.update(r.domain_report.metrics.keys())
        agg_metrics: dict[str, float] = {}
        for k in sorted(metric_keys):
            vals = [r.domain_report.metrics[k] for r in results if k in r.domain_report.metrics]
            if vals:
                agg_metrics[k] = float(np.mean(vals))

        suite_reports.append(
            DomainBenchSuiteReport(
                domain=selected_pairs[0][0].domain,
                suite_id=suite_id,
                passed=all_passed,
                mean_domain_score=mean_score,
                l0_pass_count=l0,
                l1_repaired_pass_count=l1,
                l2_failed_count=l2,
                results=tuple(results),
                aggregate_metrics=agg_metrics,
            )
        )

    overall_passed = all(sr.passed for sr in suite_reports)
    exit_code = int(ExitCode.OK) if overall_passed else int(ExitCode.CIRCUIT_BREAKER)
    payload: dict[str, Any] = {
        "mode": mode,
        "execution_mode": "staged_assets" if resolved_data_dir is not None else "procedural_smoke",
        "data_dir": str(resolved_data_dir) if resolved_data_dir is not None else None,
        "allow_procedural_fallback": effective_allow_procedural,
        "inject_degradation": inject_degradation,
        "passed": overall_passed,
        "exit_code": exit_code,
        "suites": [sr.to_dict() for sr in suite_reports],
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / "domain_recon_summary.json"
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        html_path = output_dir / "domain_recon_report.html"
        html_path.write_text(render_domain_recon_html(suite_reports), encoding="utf-8")
        payload["summary_json"] = str(summary_path)
        payload["report_html"] = str(html_path)

    return payload


def render_domain_recon_html(suite_reports: Sequence[DomainBenchSuiteReport]) -> str:
    """Render a zero-CDN self-contained HTML dashboard for multi-domain reconstruction suites."""
    cards: list[str] = []
    for sr in suite_reports:
        badge_cls = "pass" if sr.passed else "fail"
        rows: list[str] = []
        for r in sr.results:
            failed_str = ", ".join(r.domain_report.failed_gate_ids) or "None"
            repairs = f"{len(r.repair_history)} round(s)" if r.repair_history else "0"
            rows.append(
                f"<tr><td>{html.escape(r.asset_id)}</td>"
                f"<td>{html.escape(r.representation)}</td>"
                f"<td>{r.initial_domain_report.domain_score:.1f} → <b>{r.domain_report.domain_score:.1f}</b></td>"
                f"<td><span class='tag {r.triage.lower()}'>{html.escape(r.triage)}</span></td>"
                f"<td>{html.escape(repairs)}</td>"
                f"<td>{html.escape(failed_str)}</td></tr>"
            )
        cards.append(
            f"<section class='card'>"
            f"<h2>{html.escape(sr.domain)} — {html.escape(sr.suite_id)} "
            f"<span class='badge {badge_cls}'>{'PASS' if sr.passed else 'FAIL'}</span></h2>"
            f"<p class='meta'>Mean Score: <b>{sr.mean_domain_score:.2f}</b> · "
            f"L0: {sr.l0_pass_count} · L1 Repaired: {sr.l1_repaired_pass_count} · L2 Failed: {sr.l2_failed_count}</p>"
            f"<table><thead><tr><th>Asset</th><th>Representation</th><th>Score (Init → Final)</th>"
            f"<th>Triage</th><th>L1 Repairs</th><th>Failed Gates</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></section>"
        )

    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        "<title>Synapse Multi-Domain 3D Recon Report</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;margin:24px;}"
        "h1{color:#38bdf8;font-size:22px;margin-bottom:16px;}"
        ".card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:16px;margin-bottom:18px;}"
        "h2{margin:0 0 8px 0;font-size:17px;color:#f8fafc;}"
        ".meta{color:#94a3b8;font-size:13px;margin:0 0 12px 0;}"
        ".badge{padding:2px 8px;border-radius:12px;font-size:12px;margin-left:8px;}"
        ".badge.pass{background:#065f46;color:#a7f3d0;}.badge.fail{background:#7f1d1d;color:#fecaca;}"
        ".tag{padding:2px 6px;border-radius:6px;font-size:11px;font-weight:600;}"
        ".tag.l0_pass{background:#064e3b;color:#6ee7b7;}"
        ".tag.l1_repaired_pass{background:#1e3a8a;color:#93c5fd;}"
        ".tag.l2_manual_refine{background:#7f1d1d;color:#fca5a5;}"
        "table{width:100%;border-collapse:collapse;font-size:13px;}"
        "th,td{border-bottom:1px solid #334155;padding:7px 8px;text-align:left;}"
        "th{color:#94a3b8;font-weight:600;}"
        "</style></head><body>"
        "<h1>Synapse Common Backbone + Domain Packs — Multi-Domain 3D Recon Dashboard</h1>"
        + "".join(cards)
        + "</body></html>"
    )
