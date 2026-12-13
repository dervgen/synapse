# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Typed Tier-0 wrappers over ``@aether//geo`` & ``@aether//animation`` C++20 bindings (PLAN-0239).

Consumes ``aether@0.23.1`` (Fence ``F239-1``) pybind11 extensions without importing heavy GPU or
deep-learning frameworks at cold ``import synapse`` time:
  - ``MeshBoolean`` exact polygon/half-edge CSG (``native_mesh_boolean``)
  - ``profile_sweep`` solids of revolution, 2D polygon+hole extrusion, and hard-surface bevels
  - ``ConvexDecomposer`` CoACD collision hulls and ``LOD0..LOD3`` chain generation/selection
  - ``MikkTSpace`` tangent frames and ``MeshBaker`` Cage + MikkTSpace high-to-low PBR baking
  - Non-causal Schmitt-trigger ``solve_zero_slip_foot_ik`` (``< 0.3 cm/s`` stance slip)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from synapse.bridge.aether_bridge import get_aether_animation, get_aether_geo

__all__ = [
    "native_bake_high_to_low_pbr",
    "native_bevel_creases",
    "native_compute_mikktspace_tangents",
    "native_convex_decompose",
    "native_extrude_polygon_2d",
    "native_generate_lod_chain",
    "native_mesh_boolean",
    "native_revolve_profile",
    "native_select_lod_level",
    "native_solve_zero_slip_foot_ik",
]


def native_mesh_boolean(
    vertices_a: np.ndarray,
    faces_a: np.ndarray,
    vertices_b: np.ndarray,
    faces_b: np.ndarray,
    *,
    op: str = "union",
    reject_self_intersecting: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Execute exact C++20 ``aether_geo.mesh_boolean`` or return ``None`` if unavailable."""
    geo = get_aether_geo()
    fn = getattr(geo, "mesh_boolean", None) if geo is not None else None
    if not callable(fn):
        return None
    va = np.ascontiguousarray(vertices_a, dtype=np.float64)
    fa = np.ascontiguousarray(faces_a, dtype=np.int32)
    vb = np.ascontiguousarray(vertices_b, dtype=np.float64)
    fb = np.ascontiguousarray(faces_b, dtype=np.int32)
    res = fn(va, fa, vb, fb, op=str(op), reject_self_intersecting=bool(reject_self_intersecting))
    return (
        np.ascontiguousarray(res["vertices"], dtype=np.float32),
        np.ascontiguousarray(res["faces"], dtype=np.int32),
    )


def native_revolve_profile(
    profile_rz: Sequence[tuple[float, float]],
    *,
    axis: str = "Y",
    angle_deg: float = 360.0,
    radial_segments: int = 36,
    min_wall_mm: float = 0.0,
    max_segment_len_m: float = 0.02,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Execute C++20 ``aether_geo.revolve_profile`` or return ``None`` if unavailable."""
    geo = get_aether_geo()
    fn = getattr(geo, "revolve_profile", None) if geo is not None else None
    if not callable(fn):
        return None
    pts = [[float(r), float(z)] for r, z in profile_rz]
    res = fn(
        pts,
        axis=str(axis),
        angle_deg=float(angle_deg),
        radial_segments=int(radial_segments),
        min_wall_mm=float(min_wall_mm),
        max_segment_len_m=float(max_segment_len_m),
    )
    return (
        np.ascontiguousarray(res["vertices"], dtype=np.float32),
        np.ascontiguousarray(res["faces"], dtype=np.int32),
    )


def native_extrude_polygon_2d(
    outer_loop: Sequence[tuple[float, float]],
    hole_loops: Sequence[Sequence[tuple[float, float]]] = (),
    *,
    axis: str = "Y",
    depth_m: float = 0.10,
    taper_deg: float = 0.0,
    open_start_cap: bool = False,
    open_end_cap: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Execute C++20 ``aether_geo.extrude_polygon_2d`` or return ``None`` if unavailable."""
    geo = get_aether_geo()
    fn = getattr(geo, "extrude_polygon_2d", None) if geo is not None else None
    if not callable(fn):
        return None
    outer = [[float(u), float(v)] for u, v in outer_loop]
    holes = [[[float(u), float(v)] for u, v in h] for h in hole_loops]
    res = fn(
        outer,
        holes,
        axis=str(axis),
        depth_m=float(depth_m),
        taper_deg=float(taper_deg),
        open_start_cap=bool(open_start_cap),
        open_end_cap=bool(open_end_cap),
    )
    return (
        np.ascontiguousarray(res["vertices"], dtype=np.float32),
        np.ascontiguousarray(res["faces"], dtype=np.int32),
    )


def native_bevel_creases(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    chamfer_width_m: float = 0.002,
    crease_angle_deg: float = 40.0,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    reject_self_intersecting: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Execute C++20 ``aether_geo.bevel_creases`` or return ``None`` if unavailable."""
    geo = get_aether_geo()
    fn = getattr(geo, "bevel_creases", None) if geo is not None else None
    if not callable(fn):
        return None
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    n_arg = np.ascontiguousarray(normals, dtype=np.float64) if normals is not None else None
    uv_arg = np.ascontiguousarray(uvs, dtype=np.float64) if uvs is not None else None
    res = fn(
        v,
        f,
        chamfer_width_m=float(chamfer_width_m),
        crease_angle_deg=float(crease_angle_deg),
        normals=n_arg,
        uvs=uv_arg,
        reject_self_intersecting=bool(reject_self_intersecting),
    )
    return (
        np.ascontiguousarray(res["vertices"], dtype=np.float32),
        np.ascontiguousarray(res["faces"], dtype=np.int32),
    )


def native_convex_decompose(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_hulls: int = 16,
    max_concavity: float = 0.03,
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Execute C++20 ``aether_geo.convex_decompose`` (CoACD) or return ``None`` if unavailable."""
    geo = get_aether_geo()
    fn = getattr(geo, "convex_decompose", None) if geo is not None else None
    if not callable(fn):
        return None
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    raw_hulls = fn(v, f, max_hulls=int(max_hulls), max_concavity=float(max_concavity))
    return [
        (
            np.ascontiguousarray(h["vertices"], dtype=np.float32),
            np.ascontiguousarray(h["faces"], dtype=np.int32),
        )
        for h in raw_hulls
    ]


def native_generate_lod_chain(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    lod_ratios: Sequence[float] = (1.0, 0.5, 0.25, 0.125),
    lod_screen_coverages: Sequence[float] = (1.0, 0.5, 0.25, 0.125),
) -> list[dict[str, Any]] | None:
    """Generate multi-level ``LOD0..LOD3`` chain via ``aether_geo.generate_lod_chain``."""
    geo = get_aether_geo()
    fn = getattr(geo, "generate_lod_chain", None) if geo is not None else None
    if not callable(fn):
        return None
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    res = fn(
        v,
        f,
        lod_ratios=[float(r) for r in lod_ratios],
        lod_screen_coverages=[float(c) for c in lod_screen_coverages],
    )
    levels = res.get("levels", []) if isinstance(res, dict) else res
    out: list[dict[str, Any]] = []
    for idx, lv in enumerate(levels):
        out.append(
            {
                "level": int(lv.get("level", idx)),
                "vertices": np.ascontiguousarray(lv["vertices"], dtype=np.float32),
                "faces": np.ascontiguousarray(lv["faces"], dtype=np.int32),
                "screen_coverage": float(lv.get("screen_coverage", 0.0)),
            }
        )
    return out


def native_select_lod_level(
    screen_coverage: float,
    *,
    lod_screen_coverages: Sequence[float] = (1.0, 0.5, 0.25, 0.125),
    hysteresis: float = 0.02,
    current_lod: int = 0,
) -> int | None:
    """Select active LOD index via ``aether_geo.select_lod_level``."""
    geo = get_aether_geo()
    fn = getattr(geo, "select_lod_level", None) if geo is not None else None
    if not callable(fn):
        return None
    return int(
        fn(
            float(screen_coverage),
            lod_screen_coverages=[float(c) for c in lod_screen_coverages],
            hysteresis=float(hysteresis),
            current_lod=int(current_lod),
        )
    )


def native_compute_mikktspace_tangents(
    vertices: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    *,
    angular_threshold_deg: float = 180.0,
    split_uv_seams: bool = True,
) -> dict[str, np.ndarray] | None:
    """Compute canonical C++20 MikkTSpace ``(T, sign)`` tangents via ``aether_geo``."""
    geo = get_aether_geo()
    fn = getattr(geo, "compute_mikktspace_tangents", None) if geo is not None else None
    if not callable(fn):
        return None
    res = fn(
        np.ascontiguousarray(vertices, dtype=np.float64),
        np.ascontiguousarray(normals, dtype=np.float64),
        np.ascontiguousarray(uvs, dtype=np.float64),
        np.ascontiguousarray(faces, dtype=np.int32),
        angular_threshold_deg=float(angular_threshold_deg),
        split_uv_seams=bool(split_uv_seams),
    )
    return {
        "vertices": np.ascontiguousarray(res["vertices"], dtype=np.float32),
        "normals": np.ascontiguousarray(res["normals"], dtype=np.float32),
        "uvs": np.ascontiguousarray(res["uvs"], dtype=np.float32),
        "tangents": np.ascontiguousarray(res["tangents"], dtype=np.float32),
        "faces": np.ascontiguousarray(res["faces"], dtype=np.int32),
    }


def native_bake_high_to_low_pbr(
    low_vertices: np.ndarray,
    low_faces: np.ndarray,
    low_uvs: np.ndarray,
    high_vertices: np.ndarray,
    high_faces: np.ndarray,
    *,
    low_normals: np.ndarray | None = None,
    high_normals: np.ndarray | None = None,
    resolution: int = 512,
    cage_extrusion_m: float = 0.015,
    use_mikktspace_tangents: bool = True,
) -> dict[str, np.ndarray] | None:
    """Execute Cage + MikkTSpace high-to-low normal/AO/position baking via ``aether_geo``."""
    geo = get_aether_geo()
    fn = getattr(geo, "bake_high_to_low_pbr", None) if geo is not None else None
    if not callable(fn):
        return None
    res = fn(
        np.ascontiguousarray(low_vertices, dtype=np.float64),
        np.ascontiguousarray(low_faces, dtype=np.int32),
        np.ascontiguousarray(low_uvs, dtype=np.float64),
        np.ascontiguousarray(high_vertices, dtype=np.float64),
        np.ascontiguousarray(high_faces, dtype=np.int32),
        low_normals=(
            np.ascontiguousarray(low_normals, dtype=np.float64)
            if low_normals is not None
            else None
        ),
        high_normals=(
            np.ascontiguousarray(high_normals, dtype=np.float64)
            if high_normals is not None
            else None
        ),
        width=int(resolution),
        height=int(resolution),
        cage_extrusion=float(cage_extrusion_m),
        use_mikktspace_tangents=bool(use_mikktspace_tangents),
    )
    out: dict[str, np.ndarray] = {}
    for k in ("tangent_normal", "world_normal", "ao", "coverage", "bent_normal", "thickness"):
        if k in res and res[k] is not None:
            out[k] = np.ascontiguousarray(res[k], dtype=np.float32)
    return out


def native_solve_zero_slip_foot_ik(
    pelvis: np.ndarray,
    limbs: Sequence[dict[str, np.ndarray]],
    *,
    fps: float = 30.0,
    ground_height: float = 0.0,
    planted_height_threshold: float = 0.06,
    max_planted_speed_mps: float = 0.45,
) -> dict[str, Any] | None:
    """Solve Schmitt-trigger zero-slip spacetime foot IK via ``aether_animation``."""
    anim = get_aether_animation()
    fn = getattr(anim, "solve_zero_slip_foot_ik", None) if anim is not None else None
    if not callable(fn):
        return None
    pelvis_list = np.asarray(pelvis, dtype=np.float64).tolist()
    limb_payloads: list[dict[str, Any]] = []
    for limb in limbs:
        item: dict[str, Any] = {
            "hips": np.asarray(limb["hips"], dtype=np.float64).tolist(),
            "knees": np.asarray(limb["knees"], dtype=np.float64).tolist(),
            "ankles": np.asarray(limb["ankles"], dtype=np.float64).tolist(),
        }
        if "toes" in limb and limb["toes"] is not None:
            item["toes"] = np.asarray(limb["toes"], dtype=np.float64).tolist()
        if "contacts" in limb and limb["contacts"] is not None:
            item["contacts"] = [int(x) for x in np.asarray(limb["contacts"]).reshape(-1)]
        limb_payloads.append(item)
    res = fn(
        pelvis_list,
        limb_payloads,
        fps=float(fps),
        ground_height=float(ground_height),
        planted_height_threshold=float(planted_height_threshold),
        max_planted_speed_mps=float(max_planted_speed_mps),
    )
    return dict(res)
