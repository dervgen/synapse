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
    reject_self_intersecting: bool = True,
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
    if isinstance(res, dict):
        shared_verts = (
            np.ascontiguousarray(res["vertices"], dtype=np.float32)
            if "vertices" in res and res["vertices"] is not None
            else np.ascontiguousarray(v, dtype=np.float32)
        )
        raw_levels = res.get("lods")
        if raw_levels is None:
            raw_levels = res.get("levels")
        levels: list[Any] = list(raw_levels) if raw_levels is not None else []
    else:
        shared_verts = np.ascontiguousarray(v, dtype=np.float32)
        levels = list(res) if res is not None else []
    out: list[dict[str, Any]] = []
    for idx, lv in enumerate(levels):
        lv_verts = (
            np.ascontiguousarray(lv["vertices"], dtype=np.float32)
            if "vertices" in lv and lv["vertices"] is not None
            else shared_verts
        )
        out.append(
            {
                "level": int(lv.get("level_index", lv.get("level", idx))),
                "level_index": int(lv.get("level_index", lv.get("level", idx))),
                "vertices": lv_verts,
                "faces": np.ascontiguousarray(lv["faces"], dtype=np.int32),
                "screen_coverage": float(lv.get("screen_coverage", 0.0)),
                "triangle_count": int(lv.get("triangle_count", len(lv["faces"]))),
                "local_geometric_error": float(lv.get("local_geometric_error", 0.0)),
                "acmr": float(lv.get("acmr", 0.0)),
            }
        )
    return out


def native_select_lod_level(
    lod_errors: Sequence[float],
    distance: float,
    *,
    world_scale: float = 1.0,
    screen_height: float = 1080.0,
    fov_y_rad: float = 0.78539816339,
    error_threshold_px: float = 1.0,
    lod_bias: float = 0.0,
    hysteresis_ratio: float = 0.15,
    fade_band_width: float = 0.2,
    previous_lod: int = 0,
    min_lod: int = 0,
    max_lod: int = 255,
    force_lod0: bool = False,
) -> dict[str, Any] | None:
    """Select active LOD index via ``aether_geo.select_lod_level`` (exact C++20 signature)."""
    geo = get_aether_geo()
    fn = getattr(geo, "select_lod_level", None) if geo is not None else None
    if not callable(fn):
        return None
    raw = fn(
        [float(e) for e in lod_errors],
        float(distance),
        world_scale=float(world_scale),
        screen_height=float(screen_height),
        fov_y_rad=float(fov_y_rad),
        error_threshold_px=float(error_threshold_px),
        lod_bias=float(lod_bias),
        hysteresis_ratio=float(hysteresis_ratio),
        fade_band_width=float(fade_band_width),
        previous_lod=int(previous_lod),
        min_lod=int(min_lod),
        max_lod=int(max_lod),
        force_lod0=bool(force_lod0),
    )
    if isinstance(raw, dict):
        return {
            "selected_lod": int(raw["selected_lod"]),
            "fade_factor": float(raw.get("fade_factor", 1.0)),
            "projected_errors_px": [float(x) for x in raw.get("projected_errors_px", [])],
        }
    return {"selected_lod": int(raw), "fade_factor": 1.0, "projected_errors_px": []}


def native_compute_mikktspace_tangents(
    vertices: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    *,
    angular_threshold_deg: float = 180.0,
    split_uv_seams: bool = True,
) -> dict[str, Any] | None:
    """Compute canonical C++20 MikkTSpace ``(T, sign)`` tangents via ``aether_geo``."""
    geo = get_aether_geo()
    fn = getattr(geo, "compute_mikktspace_tangents", None) if geo is not None else None
    if not callable(fn):
        return None
    v_in = np.ascontiguousarray(vertices, dtype=np.float64)
    n_in = np.ascontiguousarray(normals, dtype=np.float64)
    uv_in = np.ascontiguousarray(uvs, dtype=np.float64)
    f_in = np.ascontiguousarray(faces, dtype=np.int32)
    res = fn(
        v_in,
        n_in,
        uv_in,
        f_in,
        angular_threshold_deg=float(angular_threshold_deg),
        split_uv_seams=bool(split_uv_seams),
    )
    src_map = (
        np.ascontiguousarray(res["source_vertex_map"], dtype=np.int64)
        if "source_vertex_map" in res and res["source_vertex_map"] is not None
        else np.arange(len(v_in), dtype=np.int64)
    )
    out_verts = (
        np.ascontiguousarray(res["vertices"], dtype=np.float32)
        if "vertices" in res
        else np.ascontiguousarray(v_in[src_map], dtype=np.float32)
    )
    out_nrms = (
        np.ascontiguousarray(res["normals"], dtype=np.float32)
        if "normals" in res
        else np.ascontiguousarray(n_in[src_map], dtype=np.float32)
    )
    out_uvs = (
        np.ascontiguousarray(res["uvs"], dtype=np.float32)
        if "uvs" in res
        else np.ascontiguousarray(uv_in[src_map], dtype=np.float32)
    )
    return {
        "vertices": out_verts,
        "normals": out_nrms,
        "uvs": out_uvs,
        "tangents": np.ascontiguousarray(res["tangents"], dtype=np.float32),
        "faces": np.ascontiguousarray(res["faces"], dtype=np.int32),
        "source_vertex_map": src_map,
        "split_vertex_count": int(res.get("split_vertex_count", len(src_map) - len(v_in))),
    }


def _write_temp_gltf(
    path: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    uvs: np.ndarray | None = None,
    normals: np.ndarray | None = None,
) -> None:
    """Serialize an in-memory triangle mesh (POSITION/NORMAL/TEXCOORD_0/indices) to glTF 2.0 + .bin."""
    import json
    from pathlib import Path

    v_arr = np.ascontiguousarray(vertices, dtype=np.float32)
    f_arr = np.ascontiguousarray(faces, dtype=np.uint32).ravel()
    if normals is not None and len(normals) == len(v_arr):
        n_arr = np.ascontiguousarray(normals, dtype=np.float32)
    else:
        n_acc = np.zeros_like(v_arr, dtype=np.float64)
        f2 = np.asarray(faces, dtype=np.int64)
        if len(f2) > 0:
            e1 = v_arr[f2[:, 1]].astype(np.float64) - v_arr[f2[:, 0]].astype(np.float64)
            e2 = v_arr[f2[:, 2]].astype(np.float64) - v_arr[f2[:, 0]].astype(np.float64)
            fn = np.cross(e1, e2)
            for c in range(3):
                np.add.at(n_acc, f2[:, c], fn)
        n_len = np.linalg.norm(n_acc, axis=-1, keepdims=True)
        n_arr = np.where(
            n_len > 1e-12, n_acc / np.maximum(n_len, 1e-12), np.array([0.0, 0.0, 1.0])
        ).astype(np.float32)

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def _append_chunk(raw_bytes: bytes, target: int) -> int:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(raw_bytes)
        idx = len(buffer_views)
        buffer_views.append(
            {"buffer": 0, "byteOffset": off, "byteLength": len(raw_bytes), "target": target}
        )
        return idx

    bv_pos = _append_chunk(v_arr.tobytes(), 34962)
    bv_nrm = _append_chunk(n_arr.tobytes(), 34962)
    acc_pos = len(accessors)
    accessors.append(
        {
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": len(v_arr),
            "type": "VEC3",
            "min": [float(x) for x in np.min(v_arr, axis=0)],
            "max": [float(x) for x in np.max(v_arr, axis=0)],
        }
    )
    acc_nrm = len(accessors)
    accessors.append(
        {"bufferView": bv_nrm, "componentType": 5126, "count": len(n_arr), "type": "VEC3"}
    )
    attrs: dict[str, int] = {"POSITION": acc_pos, "NORMAL": acc_nrm}
    if uvs is not None and len(uvs) == len(v_arr):
        uv_arr = np.ascontiguousarray(uvs, dtype=np.float32)
        bv_uv = _append_chunk(uv_arr.tobytes(), 34962)
        acc_uv = len(accessors)
        accessors.append(
            {"bufferView": bv_uv, "componentType": 5126, "count": len(uv_arr), "type": "VEC2"}
        )
        attrs["TEXCOORD_0"] = acc_uv
    bv_idx = _append_chunk(f_arr.tobytes(), 34963)
    acc_idx = len(accessors)
    accessors.append(
        {"bufferView": bv_idx, "componentType": 5125, "count": len(f_arr), "type": "SCALAR"}
    )
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    gltf_path = Path(path)
    bin_path = gltf_path.with_suffix(".bin")
    bin_path.write_bytes(bytes(bin_buf))
    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "synapse-aether-bake-bridge"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": acc_idx, "mode": 4}]}],
        "buffers": [{"uri": bin_path.name, "byteLength": len(bin_buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    gltf_path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")


def _load_baked_png_float32(
    path: str, target_size: tuple[int, int] | None = None
) -> np.ndarray | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            rgba = im.convert("RGBA")
            if target_size is not None and rgba.size != target_size:
                rgba = rgba.resize(target_size, Image.Resampling.BILINEAR)
            arr = np.asarray(rgba, dtype=np.float32) / 255.0
        return arr
    except Exception:
        return None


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
    gutter_px: int = 8,
    normal_convention: str = "opengl",
    use_mikktspace_tangents: bool = True,
    ao_sample_rays: int = 16,
    bake_height: bool = False,
) -> dict[str, Any] | None:
    """Execute Cage + MikkTSpace high-to-low normal/AO baking via ``aether_geo.bake_high_to_low_pbr``.

    Bridges in-memory NumPy meshes to the canonical C++20 glTF/GLB file-path signature
    ``bake_high_to_low_pbr(high_glb_or_mesh, low_mesh_path, output_dir, *, ...)`` and
    returns decoded ``float32`` arrays in ``[0, 1]`` alongside bake counters.

    Note: C++20 ``aether::geo::MeshBaker`` enforces ``width >= 64 && height >= 64``; smaller
    requested resolutions are baked at ``64x64`` and bilinearly downsampled to ``resolution``.
    """
    import tempfile
    from pathlib import Path

    geo = get_aether_geo()
    fn = getattr(geo, "bake_high_to_low_pbr", None) if geo is not None else None
    if not callable(fn):
        return None
    req_res = max(1, int(resolution))
    bake_res = max(64, req_res)
    target_size = (req_res, req_res) if bake_res != req_res else None
    with tempfile.TemporaryDirectory(prefix="synapse_aether_bake_") as tmp:
        tmp_dir = Path(tmp)
        high_gltf = str(tmp_dir / "high.gltf")
        low_gltf = str(tmp_dir / "low.gltf")
        out_path = tmp_dir / "baked"
        out_path.mkdir(parents=True, exist_ok=True)
        out_dir = str(out_path)
        _write_temp_gltf(high_gltf, high_vertices, high_faces, normals=high_normals)
        _write_temp_gltf(low_gltf, low_vertices, low_faces, uvs=low_uvs, normals=low_normals)
        res = fn(
            high_gltf,
            low_gltf,
            out_dir,
            width=bake_res,
            height=bake_res,
            gutter_px=int(gutter_px),
            normal_convention=str(normal_convention),
            use_mikktspace_tangents=bool(use_mikktspace_tangents),
            ao_sample_rays=int(ao_sample_rays),
            bake_height=bool(bake_height),
        )
        out: dict[str, Any] = {
            "width": req_res,
            "height": req_res,
            "native_bake_resolution": bake_res,
            "baked_texels": int(res.get("baked_texels", 0)),
            "missed_texels": int(res.get("missed_texels", 0)),
            "used_mikktspace_tangents": bool(
                res.get("used_mikktspace_tangents", use_mikktspace_tangents)
            ),
        }
        baked_maps = res.get("baked_maps", {}) if isinstance(res, dict) else {}
        if isinstance(baked_maps, dict):
            for map_key, png_path in baked_maps.items():
                if not isinstance(png_path, str):
                    continue
                rgba = _load_baked_png_float32(png_path, target_size=target_size)
                if rgba is None:
                    continue
                if map_key == "tangent_normal":
                    out["tangent_normal"] = np.ascontiguousarray(rgba[..., :3], dtype=np.float32)
                    out["coverage"] = np.ascontiguousarray(rgba[..., 3], dtype=np.float32)
                elif map_key == "ao":
                    out["ao"] = np.ascontiguousarray(rgba[..., 0], dtype=np.float32)
                else:
                    out[map_key] = np.ascontiguousarray(rgba[..., :3], dtype=np.float32)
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
