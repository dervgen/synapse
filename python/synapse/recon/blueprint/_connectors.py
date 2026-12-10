# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Core assembly data models and geometric connectors (SYN-RFC-0077 PR-BP06)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import QualityGateError
from synapse.recon.blueprint._sdf_math import OpenBoundaryLoop, extract_open_boundary_loops
from synapse.recon.blueprint.schema import BlueprintAxis, normalize_socket_name
from synapse.recon.domains.geometry_ops import compute_signed_distances_to_proxy, mirror_mesh_x
from synapse.recon.geometry.topology import compute_normals, validate_recon_mesh_manifold
from synapse.recon.multiview import _marching_cubes


@dataclass(frozen=True)
class SocketPose:
    """Resolved 3D position, outward unit normal & approximate radius of a part socket."""

    socket_name: str
    position: np.ndarray  # (3,) float64
    normal: np.ndarray  # (3,) float64 unit vector
    radius_m: float = 0.04


@dataclass
class AssembledPartMesh:
    """In-memory 3D geometry & interface metadata for one assembly part node."""

    part_id: str
    wearable_slot: str
    domain_category: str
    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) int32
    normals: np.ndarray  # (V, 3) float32
    is_manifold: bool
    is_watertight: bool
    sockets: dict[str, SocketPose] = field(default_factory=dict)
    open_boundary_loops: list[OpenBoundaryLoop] = field(default_factory=list)
    hierarchy_tier: int = 0  # 0 = Part, 1 = Assembly (mirrors aether HierarchyTier)


@dataclass(frozen=True)
class ConnectorOutcome:
    """Execution telemetry & hard-gate outcome for one assembly connector."""

    connector_id: str
    mode: str
    parent_part_id: str
    child_part_id: str
    merged_into_parent: bool
    is_manifold: bool
    seam_max_gap_mm: float
    hair_penetration_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "connector_id": self.connector_id,
            "mode": self.mode,
            "parent_part_id": self.parent_part_id,
            "child_part_id": self.child_part_id,
            "merged_into_parent": self.merged_into_parent,
            "is_manifold": self.is_manifold,
            "seam_max_gap_mm": round(self.seam_max_gap_mm, 5),
            "hair_penetration_ratio": round(self.hair_penetration_ratio, 6),
        }


@dataclass(frozen=True)
class AssemblyResult:
    """Final multi-part assembly geometry, per-connector telemetry & GLB export paths."""

    assembly_id: str
    parts: list[AssembledPartMesh]
    connectors: list[ConnectorOutcome]
    all_manifold: bool
    max_hair_penetration_ratio: float
    glb_path: Path | None = None
    report_json_path: Path | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "assembly_id": self.assembly_id,
            "node_count": len(self.parts),
            "all_manifold": self.all_manifold,
            "max_hair_penetration_ratio": round(self.max_hair_penetration_ratio, 6),
            "nodes": [
                {
                    "part_id": p.part_id,
                    "wearable_slot": p.wearable_slot,
                    "domain_category": p.domain_category,
                    "vertex_count": len(p.vertices),
                    "face_count": len(p.faces),
                    "is_manifold": p.is_manifold,
                    "is_watertight": p.is_watertight,
                    "open_boundary_loop_count": len(p.open_boundary_loops),
                }
                for p in self.parts
            ],
            "connectors": [c.to_dict() for c in self.connectors],
            "glb_path": str(self.glb_path) if self.glb_path else None,
            "report_json_path": str(self.report_json_path) if self.report_json_path else None,
        }


def unit_vec(vec: np.ndarray, fallback: tuple[float, float, float] = (0.0, 1.0, 0.0)) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return np.asarray(fallback, dtype=np.float64)
    return arr / n


def rotation_between_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute proper ``SO(3)`` rotation matrix aligning unit vector ``src`` onto ``dst``."""
    a = unit_vec(src)
    b = unit_vec(dst)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(a[0])) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = unit_vec(np.cross(a, ortho))
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)

    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    k = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    rot: np.ndarray = np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - dot) / max(s * s, 1e-12))
    return rot


def _swap_lateral_suffix(name: str) -> str:
    if name.endswith("_l"):
        return f"{name[:-2]}_r"
    if name.endswith("_r"):
        return f"{name[:-2]}_l"
    if "_l_" in name:
        return name.replace("_l_", "_r_")
    if "_r_" in name:
        return name.replace("_r_", "_l_")
    return name


def clone_mirror_part(
    source: AssembledPartMesh,
    *,
    new_part_id: str,
    mirror_axis: BlueprintAxis = "X",
) -> AssembledPartMesh:
    """Deterministically mirror a part mesh & rename ``_l`` <-> ``_r`` sockets."""
    if mirror_axis == "X":
        mv, mf = mirror_mesh_x(source.vertices, source.faces)
        sign = np.array([-1.0, 1.0, 1.0], dtype=np.float64)
    else:
        ax_i = {"X": 0, "Y": 1, "Z": 2}[mirror_axis]
        mv = np.asarray(source.vertices, dtype=np.float64).copy()
        mv[:, ax_i] *= -1.0
        mf = np.asarray(source.faces, dtype=np.int64).copy()
        if len(mf) > 0:
            mf = mf[:, [0, 2, 1]]
        sign = np.ones(3, dtype=np.float64)
        sign[ax_i] = -1.0

    verts_f32 = mv.astype(np.float32)
    faces_i32 = mf.astype(np.int32)
    normals_f32 = compute_normals(verts_f32, faces_i32).astype(np.float32)
    is_man = bool(validate_recon_mesh_manifold(verts_f32, faces_i32))
    loops = extract_open_boundary_loops(verts_f32, faces_i32)

    mirrored_sockets: dict[str, SocketPose] = {}
    for s_name, sp in source.sockets.items():
        new_sname = normalize_socket_name(_swap_lateral_suffix(s_name))
        mirrored_sockets[new_sname] = SocketPose(
            socket_name=new_sname,
            position=sp.position * sign,
            normal=unit_vec(sp.normal * sign),
            radius_m=sp.radius_m,
        )

    return AssembledPartMesh(
        part_id=new_part_id,
        wearable_slot=source.wearable_slot,
        domain_category=source.domain_category,
        vertices=verts_f32,
        faces=faces_i32,
        normals=normals_f32,
        is_manifold=is_man,
        is_watertight=is_man and len(loops) == 0,
        sockets=mirrored_sockets,
        open_boundary_loops=loops,
        hierarchy_tier=source.hierarchy_tier,
    )


def _transform_part_sockets(
    sockets: dict[str, SocketPose],
    rot: np.ndarray,
    scale: float,
    trans: np.ndarray,
) -> dict[str, SocketPose]:
    out: dict[str, SocketPose] = {}
    for name, sp in sockets.items():
        out[name] = SocketPose(
            socket_name=sp.socket_name,
            position=(rot @ (sp.position * scale)) + trans,
            normal=unit_vec(rot @ sp.normal),
            radius_m=sp.radius_m * scale,
        )
    return out


def align_part_to_socket(
    child: AssembledPartMesh,
    *,
    parent_socket: SocketPose,
    child_socket: SocketPose,
    gap_offset_m: float = 0.0,
    match_radius: bool = False,
) -> AssembledPartMesh:
    """Rigidly (or uniformly scaled) align ``child`` so ``child_socket`` faces ``parent_socket``."""
    rot = rotation_between_vectors(child_socket.normal, -parent_socket.normal)
    scale = 1.0
    if match_radius and child_socket.radius_m > 1e-6 and parent_socket.radius_m > 1e-6:
        scale = float(np.clip(parent_socket.radius_m / child_socket.radius_m, 0.70, 1.40))
    target_pos = parent_socket.position + parent_socket.normal * float(gap_offset_m)
    trans = target_pos - (rot @ (child_socket.position * scale))

    v_new = ((np.asarray(child.vertices, dtype=np.float64) * scale) @ rot.T) + trans[None, :]
    v_f32 = v_new.astype(np.float32)
    n_f32 = compute_normals(v_f32, child.faces).astype(np.float32)
    loops = extract_open_boundary_loops(v_f32, child.faces)
    return AssembledPartMesh(
        part_id=child.part_id,
        wearable_slot=child.wearable_slot,
        domain_category=child.domain_category,
        vertices=v_f32,
        faces=child.faces.copy(),
        normals=n_f32,
        is_manifold=child.is_manifold,
        is_watertight=child.is_watertight,
        sockets=_transform_part_sockets(child.sockets, rot, scale, trans),
        open_boundary_loops=loops,
        hierarchy_tier=child.hierarchy_tier,
    )


def find_nearest_boundary_loop(
    loops: list[OpenBoundaryLoop],
    socket_pos: np.ndarray,
) -> OpenBoundaryLoop | None:
    if not loops:
        return None
    best = loops[0]
    best_d = float("inf")
    for lp in loops:
        d = float(np.linalg.norm(np.asarray(lp.centroid_xyz, dtype=np.float64) - socket_pos))
        if d < best_d:
            best_d = d
            best = lp
    return best


def assemble_seam_loop_bridge(
    parent: AssembledPartMesh,
    child: AssembledPartMesh,
    *,
    parent_socket: SocketPose,
    child_socket: SocketPose,
    blend_radius_mm: float = 8.0,
) -> tuple[AssembledPartMesh, float]:
    """Bridge two open boundary rings into a single 2-manifold stitched skin mesh (``NEG-BP07``)."""
    gap_m = max(blend_radius_mm * 0.0005, 0.001)
    aligned_child = align_part_to_socket(
        child,
        parent_socket=parent_socket,
        child_socket=child_socket,
        gap_offset_m=gap_m,
        match_radius=True,
    )

    p_loops = parent.open_boundary_loops or extract_open_boundary_loops(
        parent.vertices, parent.faces
    )
    c_loops = aligned_child.open_boundary_loops or extract_open_boundary_loops(
        aligned_child.vertices, aligned_child.faces
    )
    p_loop = find_nearest_boundary_loop(p_loops, parent_socket.position)
    c_loop = find_nearest_boundary_loop(c_loops, parent_socket.position)
    if p_loop is None or c_loop is None:
        raise QualityGateError(
            f"NEG-BP07 failure: seam_loop_bridge between '{parent.part_id}' and '{child.part_id}' "
            "requires open boundary rings on both meshes.",
            agent_fix_hint="Declare kind='open_boundary_ring' sockets or use mode='sdf_smooth_union'.",
        )

    v_p = np.asarray(parent.vertices, dtype=np.float64)
    v_c = np.asarray(aligned_child.vertices, dtype=np.float64)
    p_idx = list(p_loop.vertex_indices)
    c_idx_raw = list(reversed(c_loop.vertex_indices))

    p0_xyz = v_p[p_idx[0]]
    start_c = int(np.argmin([float(np.linalg.norm(v_c[ci] - p0_xyz)) for ci in c_idx_raw]))
    c_idx = c_idx_raw[start_c:] + c_idx_raw[:start_c]

    c_alt = [c_idx[0], *list(reversed(c_idx[1:]))]
    m_len, n_len = len(p_idx), len(c_idx)
    sample_k = min(m_len, n_len)
    fwd_cost = sum(
        float(
            np.sum((v_p[p_idx[(i * m_len) // sample_k]] - v_c[c_idx[(i * n_len) // sample_k]]) ** 2)
        )
        for i in range(sample_k)
    )
    rev_cost = sum(
        float(
            np.sum((v_p[p_idx[(i * m_len) // sample_k]] - v_c[c_alt[(i * n_len) // sample_k]]) ** 2)
        )
        for i in range(sample_k)
    )
    if rev_cost < fwd_cost:
        c_idx = c_alt

    v_offset = len(v_p)
    p_ring_pos = v_p[np.asarray(p_idx, dtype=np.int64)]
    c_ring_pos = v_c[np.asarray(c_idx, dtype=np.int64)]
    p_cum = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.roll(p_ring_pos, -1, axis=0) - p_ring_pos, axis=1))]
    )
    c_cum = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.roll(c_ring_pos, -1, axis=0) - c_ring_pos, axis=1))]
    )
    p_frac = p_cum / max(float(p_cum[-1]), 1e-12)
    c_frac = c_cum / max(float(c_cum[-1]), 1e-12)

    bridge_tris: list[tuple[int, int, int]] = []
    ip = 0
    ic = 0
    while ip < m_len or ic < n_len:
        p_curr = p_idx[ip % m_len]
        p_next = p_idx[(ip + 1) % m_len]
        c_curr = v_offset + c_idx[ic % n_len]
        c_next = v_offset + c_idx[(ic + 1) % n_len]
        if ip == m_len:
            bridge_tris.append((p_curr, c_next, c_curr))
            ic += 1
        elif ic == n_len or p_frac[ip + 1] <= c_frac[ic + 1]:
            bridge_tris.append((p_curr, p_next, c_curr))
            ip += 1
        else:
            bridge_tris.append((p_curr, c_next, c_curr))
            ic += 1

    p_dir_edges = {(int(tri[k]), int(tri[(k + 1) % 3])) for tri in parent.faces for k in range(3)}
    for t in bridge_tris:
        if t[0] < v_offset and t[1] < v_offset:
            if (t[0], t[1]) in p_dir_edges:
                bridge_tris = [(a, c, b) for (a, b, c) in bridge_tris]
            break

    merged_v = np.vstack([v_p, v_c]).astype(np.float32)
    merged_f = np.vstack(
        [
            parent.faces.astype(np.int32),
            (aligned_child.faces.astype(np.int32) + v_offset),
            np.asarray(bridge_tris, dtype=np.int32),
        ]
    )
    merged_n = compute_normals(merged_v, merged_f).astype(np.float32)
    is_man = bool(validate_recon_mesh_manifold(merged_v, merged_f))
    if not is_man:
        raise QualityGateError(
            f"NEG-BP07 failure: seam_loop_bridge produced non-manifold seam between "
            f"'{parent.part_id}' and '{child.part_id}'.",
            agent_fix_hint="Check open boundary loop orientations and socket ring counts.",
        )

    seam_max_gap_mm = max(
        float(np.min(np.linalg.norm(c_ring_pos - pt[None, :], axis=1))) * 1000.0
        for pt in p_ring_pos
    )
    new_loops = extract_open_boundary_loops(merged_v, merged_f)
    combined_sockets = dict(parent.sockets)
    combined_sockets.pop(parent_socket.socket_name, None)
    for k_name, sp in aligned_child.sockets.items():
        if k_name != child_socket.socket_name:
            combined_sockets[k_name] = sp

    return (
        AssembledPartMesh(
            part_id=parent.part_id,
            wearable_slot=parent.wearable_slot,
            domain_category=parent.domain_category,
            vertices=merged_v,
            faces=merged_f,
            normals=merged_n,
            is_manifold=is_man,
            is_watertight=is_man and len(new_loops) == 0,
            sockets=combined_sockets,
            open_boundary_loops=new_loops,
            hierarchy_tier=parent.hierarchy_tier,
        ),
        seam_max_gap_mm,
    )


def assemble_sdf_smooth_union(
    parent: AssembledPartMesh,
    child: AssembledPartMesh,
    *,
    parent_socket: SocketPose,
    child_socket: SocketPose,
    blend_radius_mm: float = 8.0,
    grid_res: int = 36,
    align_to_sockets: bool = True,
) -> tuple[AssembledPartMesh, float]:
    """Fuse two meshes smoothly with polynomial smooth-min SDF (``smin``) into one watertight mesh."""
    if align_to_sockets:
        aligned_child = align_part_to_socket(
            child,
            parent_socket=parent_socket,
            child_socket=child_socket,
            gap_offset_m=-0.002,
            match_radius=True,
        )
    else:
        aligned_child = child
    all_v = np.vstack([parent.vertices, aligned_child.vertices]).astype(np.float64)
    vmin = np.min(all_v, axis=0)
    vmax = np.max(all_v, axis=0)
    span = np.maximum(vmax - vmin, 1e-4)
    pad = float(np.max(span)) * 0.12
    bmin = vmin - pad
    bmax = vmax + pad
    bsize = bmax - bmin
    voxel = float(np.max(bsize)) / float(max(grid_res - 1, 8))
    nx = max(12, min(grid_res, math.ceil(bsize[0] / voxel) + 1))
    ny = max(12, min(grid_res, math.ceil(bsize[1] / voxel) + 1))
    nz = max(12, min(grid_res, math.ceil(bsize[2] / voxel) + 1))

    xs = np.linspace(bmin[0], bmax[0], nx, dtype=np.float64)
    ys = np.linspace(bmin[1], bmax[1], ny, dtype=np.float64)
    zs = np.linspace(bmin[2], bmax[2], nz, dtype=np.float64)
    xg, yg, zg = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([xg.ravel(), yg.ravel(), zg.ravel()], axis=1)

    d1, _, _ = compute_signed_distances_to_proxy(pts, parent.vertices, parent.faces)
    d2, _, _ = compute_signed_distances_to_proxy(pts, aligned_child.vertices, aligned_child.faces)

    k = max(blend_radius_mm * 0.001, 1e-5)
    h = np.maximum(k - np.abs(d1 - d2), 0.0) / k
    sdf_fused = (np.minimum(d1, d2) - 0.25 * (h * h) * k).reshape(nx, ny, nz).astype(np.float32)

    v_unit, faces = _marching_cubes(
        sdf_fused,
        voxel_size=1.0,
        origin=np.zeros(3, dtype=np.float64),
        isovalue=0.0,
    )
    if len(v_unit) == 0 or len(faces) == 0:
        raise QualityGateError(
            f"NEG-BP07 failure: sdf_smooth_union between '{parent.part_id}' and '{child.part_id}' "
            "produced an empty mesh.",
            agent_fix_hint="Verify both parent and child meshes are non-empty closed volumes.",
        )

    v_world = v_unit.astype(np.float64)
    v_world[:, 0] = bmin[0] + (v_world[:, 0] / max(float(nx - 1), 1.0)) * bsize[0]
    v_world[:, 1] = bmin[1] + (v_world[:, 1] / max(float(ny - 1), 1.0)) * bsize[1]
    v_world[:, 2] = bmin[2] + (v_world[:, 2] / max(float(nz - 1), 1.0)) * bsize[2]

    verts_f32 = v_world.astype(np.float32)
    faces_i32 = faces.astype(np.int32)
    normals_f32 = compute_normals(verts_f32, faces_i32).astype(np.float32)
    is_man = bool(validate_recon_mesh_manifold(verts_f32, faces_i32))
    loops = extract_open_boundary_loops(verts_f32, faces_i32)
    if not is_man:
        raise QualityGateError(
            f"NEG-BP07 failure: sdf_smooth_union produced non-manifold geometry for '{parent.part_id}'.",
            agent_fix_hint="Increase grid_res or verify input part meshes are manifold.",
        )

    combined_sockets = dict(parent.sockets)
    combined_sockets.pop(parent_socket.socket_name, None)
    for k_name, sp in aligned_child.sockets.items():
        if k_name != child_socket.socket_name:
            combined_sockets[k_name] = sp

    return (
        AssembledPartMesh(
            part_id=parent.part_id,
            wearable_slot=parent.wearable_slot,
            domain_category=parent.domain_category,
            vertices=verts_f32,
            faces=faces_i32,
            normals=normals_f32,
            is_manifold=is_man,
            is_watertight=is_man and len(loops) == 0,
            sockets=combined_sockets,
            open_boundary_loops=loops,
            hierarchy_tier=parent.hierarchy_tier,
        ),
        0.0,
    )


def assemble_scalp_hair(
    head: AssembledPartMesh,
    hair: AssembledPartMesh,
    *,
    parent_socket: SocketPose | None = None,
    child_socket: SocketPose | None = None,
    min_clearance_m: float = 0.0015,
) -> tuple[AssembledPartMesh, float]:
    """Attach standalone hair to ``head`` on ``WearableSlot.HairScalp`` with zero skull penetration."""
    positioned = (
        align_part_to_socket(
            hair,
            parent_socket=parent_socket,
            child_socket=child_socket,
            gap_offset_m=0.0,
            match_radius=False,
        )
        if (parent_socket is not None and child_socket is not None)
        else hair
    )

    hv = np.asarray(positioned.vertices, dtype=np.float64).copy()
    sd, closest, normals = compute_signed_distances_to_proxy(hv, head.vertices, head.faces)
    penetrating = sd < min_clearance_m
    if np.any(penetrating):
        hv[penetrating] = closest[penetrating] + normals[penetrating] * float(min_clearance_m)

    sd_after, _, _ = compute_signed_distances_to_proxy(hv, head.vertices, head.faces)
    pen_ratio = float(np.mean(sd_after < 0.0)) if len(sd_after) > 0 else 0.0

    v_f32 = hv.astype(np.float32)
    n_f32 = compute_normals(v_f32, positioned.faces).astype(np.float32)
    is_man = bool(validate_recon_mesh_manifold(v_f32, positioned.faces))
    loops = extract_open_boundary_loops(v_f32, positioned.faces)

    return (
        AssembledPartMesh(
            part_id=positioned.part_id,
            wearable_slot="HairScalp",
            domain_category=positioned.domain_category,
            vertices=v_f32,
            faces=positioned.faces.copy(),
            normals=n_f32,
            is_manifold=is_man,
            is_watertight=is_man and len(loops) == 0,
            sockets=positioned.sockets,
            open_boundary_loops=loops,
            hierarchy_tier=0,
        ),
        pen_ratio,
    )
