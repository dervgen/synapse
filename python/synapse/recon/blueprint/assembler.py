# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Multi-part blueprint assembly orchestrator & multi-node GLB export (SYN-RFC-0077 PR-BP06)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.io.glb import write_glb_chunks
from synapse.recon.blueprint._connectors import (
    AssembledPartMesh,
    AssemblyResult,
    ConnectorOutcome,
    SocketPose,
    align_part_to_socket,
    assemble_scalp_hair,
    assemble_sdf_smooth_union,
    assemble_seam_loop_bridge,
    clone_mirror_part,
    find_nearest_boundary_loop,
    unit_vec,
)
from synapse.recon.blueprint._sdf_math import OpenBoundaryLoop
from synapse.recon.blueprint.quad_loft import QuadLoftConfig, loft_part_from_blueprint
from synapse.recon.blueprint.schema import (
    HAIR_DOMAIN_CATEGORIES,
    AssemblyConnectionSpec,
    load_assembly_blueprint,
    load_part_manifest,
    normalize_socket_name,
)
from synapse.recon.blueprint.slice_sdf import SliceGrowthConfig, grow_part_from_blueprint


def export_assembled_glb(
    out_path: Path,
    parts: list[AssembledPartMesh],
    *,
    assembly_id: str = "blueprint_assembly",
) -> Path:
    """Write a multi-node glTF 2.0 ``.glb`` preserving part hierarchy & ``wearable_slot`` extras."""
    if not parts:
        raise ContractValidationError(
            f"Cannot export empty assembly '{assembly_id}' with zero parts.",
            agent_fix_hint="Provide at least one assembled part mesh.",
        )

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    def _pad4() -> None:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)

    for m_idx, part in enumerate(parts):
        v = np.ascontiguousarray(part.vertices, dtype=np.float32)
        n = np.ascontiguousarray(part.normals, dtype=np.float32)
        idx = np.ascontiguousarray(part.faces.reshape(-1), dtype=np.uint32)

        _pad4()
        pos_off = len(bin_buf)
        pos_b = v.tobytes()
        bin_buf.extend(pos_b)
        bv_pos = len(buffer_views)
        buffer_views.append(
            {"buffer": 0, "byteOffset": pos_off, "byteLength": len(pos_b), "target": 34962}
        )

        _pad4()
        nrm_off = len(bin_buf)
        nrm_b = n.tobytes()
        bin_buf.extend(nrm_b)
        bv_nrm = len(buffer_views)
        buffer_views.append(
            {"buffer": 0, "byteOffset": nrm_off, "byteLength": len(nrm_b), "target": 34962}
        )

        _pad4()
        idx_off = len(bin_buf)
        idx_b = idx.tobytes()
        bin_buf.extend(idx_b)
        bv_idx = len(buffer_views)
        buffer_views.append(
            {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_b), "target": 34963}
        )

        vmin = [float(x) for x in np.min(v, axis=0)]
        vmax = [float(x) for x in np.max(v, axis=0)]
        acc_pos = len(accessors)
        accessors.append(
            {
                "bufferView": bv_pos,
                "componentType": 5126,
                "count": len(v),
                "type": "VEC3",
                "min": vmin,
                "max": vmax,
            }
        )
        acc_nrm = len(accessors)
        accessors.append(
            {"bufferView": bv_nrm, "componentType": 5126, "count": len(n), "type": "VEC3"}
        )
        acc_idx = len(accessors)
        accessors.append(
            {"bufferView": bv_idx, "componentType": 5125, "count": len(idx), "type": "SCALAR"}
        )

        meshes.append(
            {
                "name": part.part_id,
                "primitives": [
                    {
                        "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm},
                        "indices": acc_idx,
                        "mode": 4,
                    }
                ],
            }
        )
        nodes.append(
            {
                "name": part.part_id,
                "mesh": m_idx,
                "extras": {
                    "part_id": part.part_id,
                    "wearable_slot": part.wearable_slot,
                    "domain_category": part.domain_category,
                    "hierarchy_tier": part.hierarchy_tier,
                },
            }
        )

    root_idx = len(nodes)
    nodes.append(
        {
            "name": assembly_id,
            "children": list(range(len(parts))),
            "extras": {"assembly_id": assembly_id, "hierarchy_tier": 1},
        }
    )

    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "synapse-blueprint-assembler-v1"},
        "scene": 0,
        "scenes": [{"name": assembly_id, "nodes": [root_idx]}],
        "nodes": nodes,
        "meshes": meshes,
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    return write_glb_chunks(out_path, doc, bin_buf)


def _resolve_socket_pose(part: AssembledPartMesh, socket_name: str) -> SocketPose:
    norm = normalize_socket_name(socket_name)
    if norm in part.sockets:
        return part.sockets[norm]
    if part.open_boundary_loops:
        lp = part.open_boundary_loops[0]
        return SocketPose(
            socket_name=norm,
            position=np.asarray(lp.centroid_xyz, dtype=np.float64),
            normal=unit_vec(np.asarray(lp.mean_normal_xyz, dtype=np.float64)),
            radius_m=max(lp.mean_radius_m, 0.01),
        )
    v = np.asarray(part.vertices, dtype=np.float64)
    center = np.mean(v, axis=0)
    span = np.max(v, axis=0) - np.min(v, axis=0)
    return SocketPose(
        socket_name=norm,
        position=np.array([center[0], float(np.max(v[:, 1])), center[2]], dtype=np.float64),
        normal=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        radius_m=float(max(np.min(span) * 0.25, 0.02)),
    )


def _sockets_from_part_manifest(
    part_path: Path,
    verts: np.ndarray,
    loops: list[OpenBoundaryLoop],
) -> dict[str, SocketPose]:
    manifest, _ = load_part_manifest(part_path)
    out: dict[str, SocketPose] = {}
    for sock in manifest.sockets:
        pos = np.asarray(sock.local_position, dtype=np.float64)
        nrm = unit_vec(np.asarray(sock.local_normal, dtype=np.float64))
        rad = sock.radius_m
        if sock.kind == "open_boundary_ring" and loops:
            nearest = find_nearest_boundary_loop(loops, pos)
            if nearest is not None:
                pos = np.asarray(nearest.centroid_xyz, dtype=np.float64)
                rad = max(nearest.mean_radius_m, 0.005)
        out[sock.socket_name] = SocketPose(
            socket_name=sock.socket_name,
            position=pos,
            normal=nrm,
            radius_m=rad,
        )
    if not out and len(verts) > 0:
        center = np.mean(verts, axis=0)
        out["socket_root"] = SocketPose(
            socket_name="socket_root",
            position=np.asarray(center, dtype=np.float64),
            normal=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            radius_m=0.04,
        )
    return out


def _resolve_owner(part_owner: dict[str, str], part_id: str) -> str:
    curr = part_id
    seen: set[str] = set()
    while curr in part_owner and curr not in seen:
        seen.add(curr)
        curr = part_owner[curr]
    return curr


def _execute_connection(
    parts_map: dict[str, AssembledPartMesh],
    part_owner: dict[str, str],
    conn: AssemblyConnectionSpec,
    *,
    sdf_grid_res: int,
) -> ConnectorOutcome:
    parent_key = _resolve_owner(part_owner, conn.parent_part_id)
    child_key = _resolve_owner(part_owner, conn.child_part_id)
    parent = parts_map[parent_key]
    child = parts_map[child_key]
    involves_hair = (
        parent.domain_category in HAIR_DOMAIN_CATEGORIES
        or child.domain_category in HAIR_DOMAIN_CATEGORIES
        or parent.wearable_slot == "HairScalp"
        or child.wearable_slot == "HairScalp"
    )
    if involves_hair and conn.mode in ("seam_loop_bridge", "sdf_smooth_union"):
        raise ContractValidationError(
            f"NEG-BP06 violation: connector '{conn.connector_id}' cannot boolean-merge hair.",
            agent_fix_hint="Use mode='scalp_surface_attach' for standalone hair parts.",
        )

    p_sock = _resolve_socket_pose(parent, conn.parent_socket)
    c_sock = _resolve_socket_pose(child, conn.child_socket)

    if conn.mode == "seam_loop_bridge":
        if parent_key == child_key:
            return ConnectorOutcome(
                connector_id=conn.connector_id,
                mode=conn.mode,
                parent_part_id=conn.parent_part_id,
                child_part_id=conn.child_part_id,
                merged_into_parent=False,
                is_manifold=parent.is_manifold,
                seam_max_gap_mm=0.0,
                hair_penetration_ratio=0.0,
            )
        merged, gap_mm = assemble_seam_loop_bridge(
            parent,
            child,
            parent_socket=p_sock,
            child_socket=c_sock,
            blend_radius_mm=conn.blend_radius_mm,
        )
        parts_map[parent_key] = merged
        del parts_map[child_key]
        part_owner[child_key] = parent_key
        return ConnectorOutcome(
            connector_id=conn.connector_id,
            mode=conn.mode,
            parent_part_id=conn.parent_part_id,
            child_part_id=conn.child_part_id,
            merged_into_parent=True,
            is_manifold=merged.is_manifold,
            seam_max_gap_mm=gap_mm,
            hair_penetration_ratio=0.0,
        )

    if conn.mode == "sdf_smooth_union":
        if parent_key == child_key:
            return ConnectorOutcome(
                connector_id=conn.connector_id,
                mode=conn.mode,
                parent_part_id=conn.parent_part_id,
                child_part_id=conn.child_part_id,
                merged_into_parent=False,
                is_manifold=parent.is_manifold,
                seam_max_gap_mm=0.0,
                hair_penetration_ratio=0.0,
            )
        merged, gap_mm = assemble_sdf_smooth_union(
            parent,
            child,
            parent_socket=p_sock,
            child_socket=c_sock,
            blend_radius_mm=conn.blend_radius_mm,
            grid_res=sdf_grid_res,
        )
        parts_map[parent_key] = merged
        del parts_map[child_key]
        part_owner[child_key] = parent_key
        return ConnectorOutcome(
            connector_id=conn.connector_id,
            mode=conn.mode,
            parent_part_id=conn.parent_part_id,
            child_part_id=conn.child_part_id,
            merged_into_parent=True,
            is_manifold=merged.is_manifold,
            seam_max_gap_mm=gap_mm,
            hair_penetration_ratio=0.0,
        )

    if conn.mode == "scalp_surface_attach":
        attached_hair, pen_ratio = assemble_scalp_hair(
            parent,
            child,
            parent_socket=p_sock,
            child_socket=c_sock,
        )
        parts_map[child_key] = attached_hair
        return ConnectorOutcome(
            connector_id=conn.connector_id,
            mode=conn.mode,
            parent_part_id=conn.parent_part_id,
            child_part_id=conn.child_part_id,
            merged_into_parent=False,
            is_manifold=attached_hair.is_manifold,
            seam_max_gap_mm=0.0,
            hair_penetration_ratio=pen_ratio,
        )

    mounted = align_part_to_socket(child, parent_socket=p_sock, child_socket=c_sock)
    parts_map[child_key] = mounted
    return ConnectorOutcome(
        connector_id=conn.connector_id,
        mode=conn.mode,
        parent_part_id=conn.parent_part_id,
        child_part_id=conn.child_part_id,
        merged_into_parent=False,
        is_manifold=mounted.is_manifold,
        seam_max_gap_mm=0.0,
        hair_penetration_ratio=0.0,
    )


def assemble_blueprint_pack(
    assembly_path: Path,
    *,
    output_dir: Path | None = None,
    growth_config: SliceGrowthConfig | None = None,
    sdf_union_grid_res: int = 32,
) -> AssemblyResult:
    """Grow all parts in an ``assembly_blueprint.v1`` pack, mirror clones, execute connectors & export GLB."""
    assembly, base_dir = load_assembly_blueprint(assembly_path)
    gcfg = growth_config or SliceGrowthConfig(target_layers=128, lateral_resolution=40)

    parts_map: dict[str, AssembledPartMesh] = {}
    part_owner: dict[str, str] = {}
    mirror_refs = []

    for pref in assembly.parts:
        if pref.growth_engine == "mirror_clone":
            mirror_refs.append(pref)
            continue
        p_path = (base_dir / pref.manifest_relpath).resolve()
        if not p_path.is_relative_to(base_dir.resolve()):
            raise ContractValidationError(
                f"Part '{pref.part_id}' manifest_relpath '{pref.manifest_relpath}' escapes assembly root.",
                agent_fix_hint="Use a relative path inside the assembly directory without '..'.",
            )
        p_manifest, _ = load_part_manifest(p_path)
        if p_manifest.growth_engine == "quad_loft" or pref.growth_engine == "quad_loft":
            open_socks = [s for s in p_manifest.sockets if s.kind == "open_boundary_ring"]
            k = open_socks[0].ring_vertex_count if open_socks else 24
            qres = loft_part_from_blueprint(
                p_path,
                config=QuadLoftConfig(
                    ring_vertex_count=k,
                    num_rings=24,
                    cap_start=not bool(open_socks),
                    cap_end=not bool(open_socks),
                ),
            )
            verts, faces, normals = qres.vertices, qres.tri_faces, qres.normals
            is_man, is_wt, loops = qres.is_manifold, qres.is_watertight, qres.open_boundary_loops
        else:
            sres = grow_part_from_blueprint(p_path, config=gcfg)
            verts, faces, normals = sres.vertices, sres.faces, sres.normals
            is_man, is_wt, loops = sres.is_manifold, sres.is_watertight, sres.open_boundary_loops

        sockets = _sockets_from_part_manifest(p_path, verts, loops)
        parts_map[pref.part_id] = AssembledPartMesh(
            part_id=pref.part_id,
            wearable_slot=pref.wearable_slot,
            domain_category=pref.domain_category,
            vertices=verts,
            faces=faces,
            normals=normals,
            is_manifold=is_man,
            is_watertight=is_wt,
            sockets=sockets,
            open_boundary_loops=loops,
        )

    for mref in mirror_refs:
        src = parts_map[mref.mirror_source_part_id]
        parts_map[mref.part_id] = clone_mirror_part(
            src,
            new_part_id=mref.part_id,
            mirror_axis=mref.mirror_axis,
        )

    outcomes: list[ConnectorOutcome] = []
    for conn in assembly.connections:
        outcomes.append(
            _execute_connection(parts_map, part_owner, conn, sdf_grid_res=sdf_union_grid_res)
        )

    final_parts = list(parts_map.values())
    all_manifold = all(p.is_manifold for p in final_parts)
    max_hair_pen = max((o.hair_penetration_ratio for o in outcomes), default=0.0)

    glb_path: Path | None = None
    rep_path: Path | None = None
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        glb_path = export_assembled_glb(
            out_root / f"{assembly.assembly_id}.glb",
            final_parts,
            assembly_id=assembly.assembly_id,
        )
        rep_path = out_root / f"{assembly.assembly_id}_assembly_report.json"

    res = AssemblyResult(
        assembly_id=assembly.assembly_id,
        parts=final_parts,
        connectors=outcomes,
        all_manifold=all_manifold,
        max_hair_penetration_ratio=max_hair_pen,
        glb_path=glb_path,
        report_json_path=rep_path,
    )
    if rep_path is not None:
        rep_path.write_text(json.dumps(res.to_summary_dict(), indent=2) + "\n", encoding="utf-8")
    return res


__all__ = [
    "AssembledPartMesh",
    "AssemblyResult",
    "ConnectorOutcome",
    "SocketPose",
    "align_part_to_socket",
    "assemble_blueprint_pack",
    "assemble_scalp_hair",
    "assemble_sdf_smooth_union",
    "assemble_seam_loop_bridge",
    "clone_mirror_part",
    "export_assembled_glb",
]
