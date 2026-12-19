# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Deterministic WGP-Geo v1.0 3D modeling compiler & multi-part GLB assembler (SYN-RFC-0078).

Enforces:
  - Pre-compilation formal verification (``NEG-WG01..04``).
  - Topological DAG evaluation order across ``attach_to``, ``mirror``, and ``connections``.
  - Relative parent-bbox ``pos_rel`` & canonical ``socket_*`` pose resolution.
  - Seamless delegation to ``SYN-RFC-0077`` 4-connector multi-part assembly & GLB export.
  - ``NEG-WG05`` bit-exact float32 canonicalization and SHA-256 geometry digest stability.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bridge.aether_geo_worker_client import AetherGeoWorkerClient
from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    NotImplementedStageError,
    QualityGateError,
)
from synapse.recon.blueprint._connectors import (
    AssembledPartMesh,
    ConnectorOutcome,
    SocketPose,
    align_part_to_socket,
    assemble_scalp_hair,
    assemble_sdf_smooth_union,
    assemble_seam_loop_bridge,
    find_nearest_boundary_loop,
    unit_vec,
)
from synapse.recon.blueprint._sdf_math import (
    OpenBoundaryLoop,
    extract_open_boundary_loops,
)
from synapse.recon.blueprint.schema import HAIR_DOMAIN_CATEGORIES
from synapse.recon.geometry.topology import compute_normals, validate_recon_mesh_manifold
from synapse.recon.wgp_geo._poly2d import apply_quat_and_offset
from synapse.recon.wgp_geo.operators import evaluate_geo_operator
from synapse.recon.wgp_geo.schema import (
    GeoPart,
    ModifierOp,
    WgpGeoBlueprint,
)
from synapse.recon.wgp_geo.wgp_bridge import (
    EXT_WGP_AFFORDANCE_NAME,
    SCENE_STAGE_IR_V3_VERSION,
    build_scene_stage_ir_v3,
    export_wgp_hierarchical_glb,
    verify_blueprint_and_world_via_wgp,
)


@dataclass(frozen=True)
class CompiledWgpAsset:
    """Deterministic compilation result for a ``WgpGeoBlueprint``."""

    blueprint_id: str
    resolved_params: dict[str, float]
    parts: list[AssembledPartMesh]
    merged_vertices: np.ndarray  # (V_total, 3) float32
    merged_faces: np.ndarray  # (F_total, 3) int32
    connectors: list[ConnectorOutcome]
    all_manifold: bool
    geometry_sha256: str
    glb_path: Path | None = None
    execution_backend: str = "python_oracle"
    native_ops_used: tuple[str, ...] = ()
    scene_stage_ir_v3: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "blueprint_id": self.blueprint_id,
            "resolved_params": {k: round(v, 6) for k, v in self.resolved_params.items()},
            "part_count": len(self.parts),
            "total_vertices": len(self.merged_vertices),
            "total_faces": len(self.merged_faces),
            "vertex_count": len(self.merged_vertices),
            "face_count": len(self.merged_faces),
            "all_manifold": self.all_manifold,
            "geometry_sha256": self.geometry_sha256,
            "mesh_sha256": self.geometry_sha256,
            "execution_backend": self.execution_backend,
            "native_ops_used": list(self.native_ops_used),
            "connectors": [c.to_dict() for c in self.connectors],
            "glb_path": str(self.glb_path) if self.glb_path else None,
            "scene_stage_ir_version": SCENE_STAGE_IR_V3_VERSION,
            "gltf_extensions": [EXT_WGP_AFFORDANCE_NAME],
        }


def _canonicalize_float32(arr: np.ndarray) -> np.ndarray:
    """Quantize float32 coordinates to 1e-7 m and normalize -0.0 -> +0.0 for NEG-WG05."""
    q: np.ndarray = np.round(np.asarray(arr, dtype=np.float64), decimals=7).astype(np.float32)
    q[np.abs(q) < 1e-8] = 0.0
    return np.ascontiguousarray(q)


def _canonicalize_part(part: AssembledPartMesh) -> AssembledPartMesh:
    part.vertices = _canonicalize_float32(part.vertices)
    part.faces = np.ascontiguousarray(part.faces, dtype=np.int32)
    part.normals = _canonicalize_float32(part.normals)
    return part


def _compute_geometry_digest(parts: list[AssembledPartMesh]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.part_id.encode("utf-8"))
        h.update(_canonicalize_float32(p.vertices).tobytes())
        h.update(np.ascontiguousarray(p.faces, dtype=np.int32).tobytes())
    return h.hexdigest()


def _topo_sort_parts(blueprint: WgpGeoBlueprint) -> list[GeoPart]:
    by_id = {p.part_id: p for p in blueprint.parts}
    indeg = {p.part_id: 0 for p in blueprint.parts}
    adj: dict[str, list[str]] = {p.part_id: [] for p in blueprint.parts}
    seen_edges: set[tuple[str, str]] = set()

    def _add_edge(u: str, v: str) -> None:
        if u in by_id and v in by_id and u != v and (u, v) not in seen_edges:
            seen_edges.add((u, v))
            adj[u].append(v)
            indeg[v] += 1

    for p in blueprint.parts:
        if p.attach_to:
            _add_edge(p.attach_to, p.part_id)
        if (
            isinstance(p.operator, ModifierOp)
            and p.operator.kind == "mirror"
            and p.operator.source_part_id
        ):
            _add_edge(p.operator.source_part_id, p.part_id)
    for conn in blueprint.connections:
        _add_edge(conn.parent_part_id, conn.child_part_id)

    ready = [pid for pid in [p.part_id for p in blueprint.parts] if indeg[pid] == 0]
    ordered: list[GeoPart] = []
    while ready:
        cur = ready.pop(0)
        ordered.append(by_id[cur])
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    return ordered


def _resolve_part_sockets(
    part_spec: GeoPart,
    vertices: np.ndarray,
    open_loops: list[OpenBoundaryLoop] | None = None,
) -> dict[str, SocketPose]:
    if len(vertices) == 0:
        bmin = np.zeros(3, dtype=np.float64)
        bmax = np.zeros(3, dtype=np.float64)
    else:
        bmin = np.min(vertices.astype(np.float64), axis=0)
        bmax = np.max(vertices.astype(np.float64), axis=0)
    center = 0.5 * (bmin + bmax)
    half_ext = np.maximum(0.5 * (bmax - bmin), 1e-6)

    out: dict[str, SocketPose] = {}
    for s in part_spec.sockets:
        if s.local_position_m is not None:
            pos = np.array(s.local_position_m, dtype=np.float64)
        elif s.pos_rel is not None:
            pos = center + np.array(s.pos_rel, dtype=np.float64) * half_ext
        else:
            pos = center.copy()
        nrm = unit_vec(np.array(s.local_normal, dtype=np.float64))
        rad = float(s.radius_m)
        if s.kind == "open_boundary_ring" and open_loops:
            snapped = find_nearest_boundary_loop(open_loops, pos)
            if snapped is not None:
                pos = np.asarray(snapped.centroid_xyz, dtype=np.float64)
                rad = max(float(snapped.mean_radius_m), 1e-4)
        out[s.socket_name] = SocketPose(
            socket_name=s.socket_name,
            position=pos,
            normal=nrm,
            radius_m=rad,
        )
    return out


def _default_socket(part: AssembledPartMesh) -> SocketPose:
    center = (
        np.mean(part.vertices.astype(np.float64), axis=0)
        if len(part.vertices) > 0
        else np.zeros(3, dtype=np.float64)
    )
    return SocketPose(
        socket_name="socket_center",
        position=center,
        normal=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        radius_m=0.04,
    )


@dataclass
class WgpGeoCompiler:
    """Deterministic compiler mapping ``WgpGeoBlueprint`` programs to 3D GLB assets."""

    base_dir: Path | None = None
    strict_determinism_check: bool = False
    sdf_union_grid_res: int = 36
    prefer_native_worker: bool = True
    strict_native: bool = False
    worker_bin: Path | None = None
    _extra_meta: dict[str, Any] = field(default_factory=dict)

    def _resolve_worker_client(self) -> AetherGeoWorkerClient | None:
        if not self.prefer_native_worker:
            return None
        client = AetherGeoWorkerClient(self.worker_bin)
        try:
            client.resolve_binary()
            return client
        except BackendUnavailableError as exc:
            if self.strict_native:
                raise NotImplementedStageError(
                    f"NEG-BP04: strict_native=True requires @aether//tools:aether_geo_worker: {exc}",
                    agent_fix_hint="Build //tools:aether_geo_worker in ../aether or set AETHER_GEO_WORKER_BIN.",
                ) from exc
            return None

    def compile(
        self,
        blueprint: WgpGeoBlueprint,
        *,
        param_overrides: dict[str, float] | None = None,
        export_glb_path: Path | None = None,
    ) -> CompiledWgpAsset:
        """Compile ``blueprint`` deterministically into multi-part & merged 3D meshes."""
        wgp_check = verify_blueprint_and_world_via_wgp(
            blueprint,
            param_overrides=param_overrides,
            strict_wgp=self.strict_native,
        )
        resolved_params = dict(wgp_check["resolved_params"])
        ordered_specs = _topo_sort_parts(blueprint)
        worker_client = self._resolve_worker_client()
        native_ops_used: list[str] = []

        raw_local_cache: dict[str, tuple[np.ndarray, np.ndarray, list[OpenBoundaryLoop]]] = {}
        assembled_by_id: dict[str, AssembledPartMesh] = {}
        conn_pairs = {(c.parent_part_id, c.child_part_id) for c in blueprint.connections}

        for p_spec in ordered_specs:
            lv, lf, open_loops = evaluate_geo_operator(
                p_spec.operator,
                params=resolved_params,
                base_dir=self.base_dir,
                parts_cache=raw_local_cache,
                worker_client=worker_client,
                strict_native=self.strict_native,
                native_ops_used=native_ops_used,
            )
            raw_local_cache[p_spec.part_id] = (lv.copy(), lf.copy(), list(open_loops))

            wv = apply_quat_and_offset(lv, p_spec.local_rotation_quat, p_spec.local_offset_m)

            if (
                p_spec.attach_to
                and p_spec.attach_to in assembled_by_id
                and (p_spec.attach_to, p_spec.part_id) not in conn_pairs
            ):
                parent_mesh = assembled_by_id[p_spec.attach_to]
                if p_spec.attach_at and p_spec.attach_at in parent_mesh.sockets:
                    anchor = parent_mesh.sockets[p_spec.attach_at].position.astype(np.float32)
                    wv = wv + anchor[None, :]
                elif p_spec.pos_rel is not None and len(parent_mesh.vertices) > 0:
                    pbmin = np.min(parent_mesh.vertices, axis=0)
                    pbmax = np.max(parent_mesh.vertices, axis=0)
                    pcenter = 0.5 * (pbmin + pbmax)
                    phalf = 0.5 * (pbmax - pbmin)
                    anchor = pcenter + np.array(p_spec.pos_rel, dtype=np.float32) * phalf
                    wv = wv + anchor[None, :]
            elif p_spec.pos_rel is not None and not p_spec.attach_to:
                root_half = 0.5 * np.array(blueprint.metric_bbox_m, dtype=np.float32)
                wv = wv + (np.array(p_spec.pos_rel, dtype=np.float32) * root_half)[None, :]

            wv = _canonicalize_float32(wv)
            wf = np.ascontiguousarray(lf, dtype=np.int32)
            wn = _canonicalize_float32(compute_normals(wv, wf))
            loops = (
                extract_open_boundary_loops(wv, wf)
                if p_spec.topology_policy != "curve_bundle"
                else []
            )
            is_man = bool(validate_recon_mesh_manifold(wv, wf))
            is_hair = p_spec.domain_category in HAIR_DOMAIN_CATEGORIES
            wearable_slot = (
                p_spec.wearable_slot
                if p_spec.wearable_slot
                else ("HairScalp" if is_hair else "BodySkin")
            )

            assembled_by_id[p_spec.part_id] = AssembledPartMesh(
                part_id=p_spec.part_id,
                wearable_slot=wearable_slot,
                domain_category=p_spec.domain_category,
                vertices=wv,
                faces=wf,
                normals=wn,
                is_manifold=is_man if not is_hair else True,
                is_watertight=is_man and len(loops) == 0,
                sockets=_resolve_part_sockets(p_spec, wv, loops),
                open_boundary_loops=loops,
            )

        connector_outcomes: list[ConnectorOutcome] = []
        consumed_children: set[str] = set()
        # Union-find owner map ensures multi-hop chains (A -> B -> C) never drop grandchildren
        part_owner: dict[str, str] = {pid: pid for pid in assembled_by_id}

        def _resolve_owner(pid: str) -> str:
            cur = pid
            while part_owner.get(cur, cur) != cur:
                cur = part_owner[cur]
            part_owner[pid] = cur
            return cur

        for idx, conn in enumerate(blueprint.connections):
            cid = f"conn_{idx:02d}_{conn.connector_mode}"
            p_owner_id = _resolve_owner(conn.parent_part_id)
            c_owner_id = _resolve_owner(conn.child_part_id)
            parent = assembled_by_id[p_owner_id]
            child = assembled_by_id[c_owner_id]

            if conn.connector_mode == "seam_loop_bridge":
                if p_owner_id == c_owner_id:
                    connector_outcomes.append(
                        ConnectorOutcome(
                            connector_id=cid,
                            mode=conn.connector_mode,
                            parent_part_id=conn.parent_part_id,
                            child_part_id=conn.child_part_id,
                            merged_into_parent=False,
                            is_manifold=parent.is_manifold,
                            seam_max_gap_mm=0.0,
                            hair_penetration_ratio=0.0,
                        )
                    )
                    continue
                if conn.parent_socket is None or conn.child_socket is None:
                    raise ContractValidationError(
                        f"Connector '{cid}' (seam_loop_bridge) requires both parent_socket and child_socket.",
                        agent_fix_hint="Declare parent_socket and child_socket on seam_loop_bridge connections.",
                    )
                p_sock = parent.sockets[conn.parent_socket]
                c_sock = child.sockets[conn.child_socket]
                fused, gap_mm = assemble_seam_loop_bridge(
                    parent,
                    child,
                    parent_socket=p_sock,
                    child_socket=c_sock,
                    blend_radius_mm=conn.blend_radius_mm,
                )
                assembled_by_id[p_owner_id] = _canonicalize_part(fused)
                consumed_children.add(c_owner_id)
                part_owner[c_owner_id] = p_owner_id
                connector_outcomes.append(
                    ConnectorOutcome(
                        connector_id=cid,
                        mode=conn.connector_mode,
                        parent_part_id=conn.parent_part_id,
                        child_part_id=conn.child_part_id,
                        merged_into_parent=True,
                        is_manifold=fused.is_manifold,
                        seam_max_gap_mm=gap_mm,
                        hair_penetration_ratio=0.0,
                    )
                )
            elif conn.connector_mode == "sdf_smooth_union":
                if p_owner_id == c_owner_id:
                    connector_outcomes.append(
                        ConnectorOutcome(
                            connector_id=cid,
                            mode=conn.connector_mode,
                            parent_part_id=conn.parent_part_id,
                            child_part_id=conn.child_part_id,
                            merged_into_parent=False,
                            is_manifold=parent.is_manifold,
                            seam_max_gap_mm=0.0,
                            hair_penetration_ratio=0.0,
                        )
                    )
                    continue
                p_sock_u = (
                    parent.sockets[conn.parent_socket]
                    if conn.parent_socket and conn.parent_socket in parent.sockets
                    else _default_socket(parent)
                )
                c_sock_u = (
                    child.sockets[conn.child_socket]
                    if conn.child_socket and conn.child_socket in child.sockets
                    else _default_socket(child)
                )
                has_explicit_sockets = (
                    conn.parent_socket is not None or conn.child_socket is not None
                )
                fused, _ = assemble_sdf_smooth_union(
                    parent,
                    child,
                    parent_socket=p_sock_u,
                    child_socket=c_sock_u,
                    blend_radius_mm=conn.blend_radius_mm,
                    grid_res=self.sdf_union_grid_res,
                    align_to_sockets=has_explicit_sockets,
                )
                assembled_by_id[p_owner_id] = _canonicalize_part(fused)
                consumed_children.add(c_owner_id)
                part_owner[c_owner_id] = p_owner_id
                connector_outcomes.append(
                    ConnectorOutcome(
                        connector_id=cid,
                        mode=conn.connector_mode,
                        parent_part_id=conn.parent_part_id,
                        child_part_id=conn.child_part_id,
                        merged_into_parent=True,
                        is_manifold=fused.is_manifold,
                        seam_max_gap_mm=0.0,
                        hair_penetration_ratio=0.0,
                    )
                )
            elif conn.connector_mode == "scalp_surface_attach":
                p_sock_h = (
                    parent.sockets[conn.parent_socket]
                    if conn.parent_socket and conn.parent_socket in parent.sockets
                    else None
                )
                c_sock_h = (
                    child.sockets[conn.child_socket]
                    if conn.child_socket and conn.child_socket in child.sockets
                    else None
                )
                attached_hair, pen_ratio = assemble_scalp_hair(
                    parent,
                    child,
                    parent_socket=p_sock_h,
                    child_socket=c_sock_h,
                )
                attached_hair.is_manifold = True
                assembled_by_id[c_owner_id] = _canonicalize_part(attached_hair)
                connector_outcomes.append(
                    ConnectorOutcome(
                        connector_id=cid,
                        mode=conn.connector_mode,
                        parent_part_id=conn.parent_part_id,
                        child_part_id=conn.child_part_id,
                        merged_into_parent=False,
                        is_manifold=True,
                        seam_max_gap_mm=0.0,
                        hair_penetration_ratio=pen_ratio,
                    )
                )
            else:  # rigid_socket_mount
                if (
                    conn.parent_socket
                    and conn.parent_socket in parent.sockets
                    and conn.child_socket
                    and conn.child_socket in child.sockets
                ):
                    mounted = align_part_to_socket(
                        child,
                        parent_socket=parent.sockets[conn.parent_socket],
                        child_socket=child.sockets[conn.child_socket],
                    )
                    assembled_by_id[c_owner_id] = _canonicalize_part(mounted)
                connector_outcomes.append(
                    ConnectorOutcome(
                        connector_id=cid,
                        mode=conn.connector_mode,
                        parent_part_id=conn.parent_part_id,
                        child_part_id=conn.child_part_id,
                        merged_into_parent=False,
                        is_manifold=assembled_by_id[c_owner_id].is_manifold,
                        seam_max_gap_mm=0.0,
                        hair_penetration_ratio=0.0,
                    )
                )

        final_parts = [
            assembled_by_id[p.part_id]
            for p in blueprint.parts
            if p.part_id not in consumed_children
        ]

        v_chunks: list[np.ndarray] = []
        f_chunks: list[np.ndarray] = []
        v_off = 0
        for pm in final_parts:
            v_chunks.append(pm.vertices)
            f_chunks.append(pm.faces + v_off)
            v_off += len(pm.vertices)
        merged_v = (
            _canonicalize_float32(np.vstack(v_chunks))
            if v_chunks
            else np.zeros((0, 3), dtype=np.float32)
        )
        merged_f = (
            np.ascontiguousarray(np.vstack(f_chunks), dtype=np.int32)
            if f_chunks
            else np.zeros((0, 3), dtype=np.int32)
        )
        all_manifold = all(pm.is_manifold for pm in final_parts)
        digest = _compute_geometry_digest(final_parts)

        if self.strict_determinism_check:
            checker = WgpGeoCompiler(
                base_dir=self.base_dir,
                strict_determinism_check=False,
                sdf_union_grid_res=self.sdf_union_grid_res,
                prefer_native_worker=self.prefer_native_worker,
                strict_native=self.strict_native,
                worker_bin=self.worker_bin,
            )
            rerun = checker.compile(blueprint, param_overrides=param_overrides)
            drift = (
                float(np.max(np.abs(merged_v - rerun.merged_vertices))) if len(merged_v) else 0.0
            )
            if drift > 1e-7 or digest != rerun.geometry_sha256:
                raise QualityGateError(
                    f"NEG-WG05 determinism failure on '{blueprint.blueprint_id}': "
                    f"drift={drift:.3e} m, sha_match={digest == rerun.geometry_sha256}.",
                    agent_fix_hint="Remove non-deterministic ordering or unseeded randomness in operator.",
                )

        written_glb: Path | None = None
        if export_glb_path is not None:
            export_glb_path.parent.mkdir(parents=True, exist_ok=True)
            written_glb, stage_ir_v3 = export_wgp_hierarchical_glb(
                export_glb_path,
                blueprint,
                final_parts,
                connector_outcomes,
            )
        else:
            stage_ir_v3 = build_scene_stage_ir_v3(blueprint, final_parts, connector_outcomes)

        if not native_ops_used:
            exec_backend = "python_oracle"
        elif all(tag.endswith(":aether_geo") for tag in native_ops_used) and len(
            native_ops_used
        ) >= len(blueprint.parts):
            exec_backend = "aether_geo"
        elif len(native_ops_used) >= len(blueprint.parts):
            exec_backend = "aether_geo_worker"
        else:
            exec_backend = "hybrid_aether_python"
        return CompiledWgpAsset(
            blueprint_id=blueprint.blueprint_id,
            resolved_params=resolved_params,
            parts=final_parts,
            merged_vertices=merged_v,
            merged_faces=merged_f,
            connectors=connector_outcomes,
            all_manifold=all_manifold,
            geometry_sha256=digest,
            glb_path=written_glb,
            execution_backend=exec_backend,
            native_ops_used=tuple(native_ops_used),
            scene_stage_ir_v3=stage_ir_v3,
        )


def compile_wgp_geo_blueprint(
    blueprint: WgpGeoBlueprint,
    *,
    param_overrides: dict[str, float] | None = None,
    base_dir: Path | None = None,
    export_glb_path: Path | None = None,
    strict_determinism_check: bool = False,
    prefer_native_worker: bool = True,
    strict_native: bool = False,
    worker_bin: Path | None = None,
) -> CompiledWgpAsset:
    """Convenience entry point for deterministic WGP-Geo 3D compilation."""
    compiler = WgpGeoCompiler(
        base_dir=base_dir,
        strict_determinism_check=strict_determinism_check,
        prefer_native_worker=prefer_native_worker,
        strict_native=strict_native,
        worker_bin=worker_bin,
    )
    return compiler.compile(
        blueprint,
        param_overrides=param_overrides,
        export_glb_path=export_glb_path,
    )
