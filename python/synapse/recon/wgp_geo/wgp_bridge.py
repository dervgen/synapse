# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Native Layer 0.5 ``wgp`` 5D intermediate-language bridge & ``SceneStageIR v3.0`` exporter.

Connects ``synapse.recon.wgp_geo`` directly to upstream ``wgp`` (``>= 0.7.1``, Fence ``F239-1``):
  1. Invokes ``wgp.verify_five_dim_world_and_geo`` / ``wgp.geo_verifier.verify_geo_blueprint``
     across WGP's 5 dimensions (``scene``, ``positioning``, ``camera``, ``world_setting``, ``plot``).
  2. Emits hierarchy-preserving multi-node ``.glb`` assets carrying ``EXT_wgp_affordance``
     (delegating to ``wgp.build_hierarchical_gltf_with_affordance`` when ``wgp`` is installed).
  3. Generates ``SceneStageIR v3.0`` (``schemaVersion="3.0"``) preserving part parent-child trees
     and canonical ``socket_*`` affordances (``PLAN-0239 PR-239-10`` / ``R239-F02``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.io.glb import parse_glb_chunks_bytes, write_glb_chunks
from synapse.recon.blueprint._connectors import AssembledPartMesh, ConnectorOutcome
from synapse.recon.wgp_geo.schema import WgpGeoBlueprint, verify_wgp_geo_blueprint

_wgp_mod: Any = None
try:
    import wgp as _imported_wgp  # type: ignore[import-not-found,unused-ignore]

    _wgp_mod = _imported_wgp
except ImportError:
    pass

EXT_WGP_AFFORDANCE_NAME = "EXT_wgp_affordance"
SCENE_STAGE_IR_V3_VERSION = "3.0"


def has_native_wgp() -> bool:
    """Return ``True`` iff Layer 0.5 ``wgp`` Python SDK (``>= 0.10.1``) is importable."""
    return _wgp_mod is not None and (
        hasattr(_wgp_mod, "World") or hasattr(_wgp_mod, "build_hierarchical_gltf_with_affordance")
    )


def verify_blueprint_and_world_via_wgp(
    blueprint: WgpGeoBlueprint,
    *,
    world: Any = None,
    param_overrides: dict[str, float] | None = None,
    strict_wgp: bool = False,
) -> dict[str, Any]:
    """Verify ``blueprint`` via local ``synapse.recon.wgp_geo.geo_verifier`` and optional ``wgp.World``."""
    from synapse.recon.wgp_geo.geo_verifier import verify_geo_blueprint

    resolved = verify_wgp_geo_blueprint(blueprint, param_overrides=param_overrides)
    bp_doc = blueprint.model_dump(mode="json", exclude_none=True)
    if bp_doc.get("wgp_version") == "2.1":
        bp_doc["wgp_version"] = "2.0.0"

    rep = verify_geo_blueprint(bp_doc, param_overrides=param_overrides)
    if not getattr(rep, "valid", True):
        violations = [
            f"{getattr(v, 'rule_id', 'WGP')}: {getattr(v, 'message', str(v))}"
            for v in getattr(rep, "violations", ())
        ]
        raise ContractValidationError(
            f"synapse.recon.wgp_geo.geo_verifier rejected '{blueprint.blueprint_id}': "
            + "; ".join(violations),
            agent_fix_hint="Fix WGP-Geo schema/socket invariants reported by geo_verifier.",
        )

    if _wgp_mod is None:
        if strict_wgp:
            raise BackendUnavailableError(
                "Upstream 'wgp' (>=0.10.1) package is not installed in current Python environment.",
                agent_fix_hint="Install dervgen-wgp>=0.10.1 or add wgp/python to PYTHONPATH.",
            )
        return {"verifier": "synapse", "resolved_params": resolved, "unsat_core_ids": []}

    unsat_ids: list[str] = []
    five_dim_fn = getattr(_wgp_mod, "verify_five_dim_world_and_geo", None)
    if world is not None and callable(five_dim_fn):
        w_rep = five_dim_fn(world, geo_blueprints=(bp_doc,))
        unsat_ids = list(getattr(w_rep, "unsat_core_ids", ()))
        if not getattr(w_rep, "valid", True):
            raise ContractValidationError(
                f"NEG-239-04: 5D WGP world verification failed for '{blueprint.blueprint_id}': "
                f"unsat_core_ids={unsat_ids}",
                agent_fix_hint="Resolve SnapAnchor collisions, 180-deg camera axis, or dangling sockets.",
                details={"unsat_core_ids": unsat_ids},
            )
    elif world is not None and hasattr(world, "to_dict"):
        world_doc = world.to_dict()
        if not isinstance(world_doc, dict) or not world_doc.get("world_id"):
            raise ContractValidationError(
                f"Invalid Layer 0.5 wgp.World attached to '{blueprint.blueprint_id}': missing world_id.",
                agent_fix_hint="Ensure wgp.World has a non-empty world_id.",
            )

    return {
        "verifier": "wgp+synapse",
        "wgp_five_dimensions": list(
            getattr(
                _wgp_mod,
                "FIVE_DIMENSIONS",
                ("scene", "positioning", "camera", "world_setting", "plot"),
            )
        ),
        "resolved_params": resolved,
        "unsat_core_ids": unsat_ids,
    }


def _build_part_parent_map(
    blueprint: WgpGeoBlueprint,
    active_part_ids: set[str],
) -> dict[str, str]:
    parent_of: dict[str, str] = {}
    for p in blueprint.parts:
        if p.part_id in active_part_ids and p.attach_to and p.attach_to in active_part_ids:
            parent_of[p.part_id] = p.attach_to
    for conn in blueprint.connections:
        if conn.child_part_id in active_part_ids and conn.parent_part_id in active_part_ids:
            parent_of.setdefault(conn.child_part_id, conn.parent_part_id)
    return parent_of


def build_scene_stage_ir_v3(
    blueprint: WgpGeoBlueprint,
    parts: Sequence[AssembledPartMesh],
    connectors: Sequence[ConnectorOutcome],
) -> dict[str, Any]:
    """Construct canonical ``SceneStageIR v3.0`` preserving multi-part hierarchy & sockets."""
    active_ids = {p.part_id for p in parts}
    parent_of = _build_part_parent_map(blueprint, active_ids)
    children_of: dict[str, list[str]] = {p.part_id: [] for p in parts}
    root_part_ids: list[str] = []
    for p in parts:
        par = parent_of.get(p.part_id)
        if par and par in children_of and par != p.part_id:
            children_of[par].append(p.part_id)
        else:
            root_part_ids.append(p.part_id)

    hierarchy_nodes: list[dict[str, Any]] = []
    affordance_sockets: list[dict[str, Any]] = []
    for p in parts:
        socks: list[dict[str, Any]] = []
        for s_name, sp in sorted(p.sockets.items()):
            entry = {
                "name": s_name,
                "partId": p.part_id,
                "position": [round(float(x), 6) for x in sp.position],
                "normal": [round(float(x), 6) for x in sp.normal],
                "radiusM": round(float(sp.radius_m), 6),
            }
            socks.append(entry)
            affordance_sockets.append(entry)
        hierarchy_nodes.append(
            {
                "nodeId": p.part_id,
                "parentNodeId": parent_of.get(p.part_id),
                "childNodeIds": children_of[p.part_id],
                "domainCategory": p.domain_category,
                "wearableSlot": p.wearable_slot,
                "vertexCount": len(p.vertices),
                "faceCount": len(p.faces),
                "isManifold": bool(p.is_manifold),
                "sockets": socks,
            }
        )

    return {
        "schemaVersion": SCENE_STAGE_IR_V3_VERSION,
        "irKind": "SceneStageIR",
        "coordinateSystem": "RH_Y_UP_METERS",
        "blueprintId": blueprint.blueprint_id,
        "category": blueprint.category,
        "metricBboxM": [float(x) for x in blueprint.metric_bbox_m],
        "rootNodeIds": root_part_ids,
        "hierarchyNodes": hierarchy_nodes,
        "affordanceSockets": affordance_sockets,
        "connectors": [c.to_dict() for c in connectors],
        "gltfExtensions": [EXT_WGP_AFFORDANCE_NAME],
    }


def export_wgp_hierarchical_glb(
    out_path: Path,
    blueprint: WgpGeoBlueprint,
    parts: Sequence[AssembledPartMesh],
    connectors: Sequence[ConnectorOutcome],
    *,
    verbs: Sequence[str] = ("inspect",),
    write_scene_stage_ir_sidecar: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Export hierarchy-preserving multi-node ``.glb`` with ``EXT_wgp_affordance`` & ``SceneStageIR v3.0``."""
    if not parts:
        raise ContractValidationError(
            f"Cannot export empty WGP-Geo blueprint '{blueprint.blueprint_id}' with zero parts.",
            agent_fix_hint="Provide at least one compiled part mesh.",
        )

    stage_ir = build_scene_stage_ir_v3(blueprint, parts, connectors)
    bp_doc = blueprint.model_dump(mode="json", exclude_none=True)
    if bp_doc.get("wgp_version") == "2.1":
        bp_doc["wgp_version"] = "2.0.0"

    if _wgp_mod is not None and hasattr(_wgp_mod, "build_hierarchical_gltf_with_affordance"):
        part_dicts = [
            {
                "part_id": p.part_id,
                "vertices": np.asarray(p.vertices, dtype=np.float32).tolist(),
                "faces": np.asarray(p.faces, dtype=np.int32).tolist(),
            }
            for p in parts
        ]
        gltf_doc, raw_glb = _wgp_mod.build_hierarchical_gltf_with_affordance(
            bp_doc,
            part_dicts,
            verbs=verbs,
        )
        _, bin_chunk = parse_glb_chunks_bytes(raw_glb)
        gltf_doc.setdefault("extras", {})["scene_stage_ir_v3"] = stage_ir
        written = write_glb_chunks(out_path, gltf_doc, bin_chunk)
    else:
        written = _export_hierarchical_glb_fallback(out_path, blueprint, parts, stage_ir, verbs)

    if write_scene_stage_ir_sidecar:
        sidecar = out_path.with_suffix(".scene_stage_ir.v3.json")
        sidecar.write_text(json.dumps(stage_ir, indent=2) + "\n", encoding="utf-8")

    return written, stage_ir


def _export_hierarchical_glb_fallback(
    out_path: Path,
    blueprint: WgpGeoBlueprint,
    parts: Sequence[AssembledPartMesh],
    stage_ir: dict[str, Any],
    verbs: Sequence[str],
) -> Path:
    """Fallback hierarchy-preserving multi-node GLB writer using ``synapse.io.glb``."""
    active_ids = {p.part_id for p in parts}
    parent_of = _build_part_parent_map(blueprint, active_ids)

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    idx_by_pid: dict[str, int] = {}
    all_sockets: list[dict[str, Any]] = []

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

        acc_pos = len(accessors)
        accessors.append(
            {
                "bufferView": bv_pos,
                "componentType": 5126,
                "count": len(v),
                "type": "VEC3",
                "min": [float(x) for x in np.min(v, axis=0)],
                "max": [float(x) for x in np.max(v, axis=0)],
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
        p_min = np.min(v, axis=0)
        p_max = np.max(v, axis=0)
        p_dims = [max(1e-4, float(p_max[k] - p_min[k])) for k in range(3)]
        p_center = [round(0.5 * float(p_min[k] + p_max[k]), 6) for k in range(3)]
        part_socks = [
            {
                "name": s_name,
                "position": [round(float(x), 6) for x in sp.position],
                "rotation": [0.0, 0.0, 0.0, 1.0],
            }
            for s_name, sp in sorted(part.sockets.items())
        ]
        all_sockets.extend(part_socks)
        idx_by_pid[part.part_id] = m_idx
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
                "extensions": {
                    EXT_WGP_AFFORDANCE_NAME: {
                        "wgp_version": "2.0.0",
                        "model_id": f"{blueprint.blueprint_id}.{part.part_id}",
                        "category": part.domain_category,
                        "supported_verbs": [{"verb": str(vb)} for vb in verbs],
                        "sockets": part_socks,
                        "proxy_colliders": [
                            {"type": "box", "dimensions": p_dims, "offset": p_center}
                        ],
                    }
                },
            }
        )

    top_children: list[int] = []
    for p in parts:
        n_idx = idx_by_pid[p.part_id]
        par_id = parent_of.get(p.part_id)
        if par_id and par_id in idx_by_pid and par_id != p.part_id:
            p_node = nodes[idx_by_pid[par_id]]
            p_node.setdefault("children", []).append(n_idx)
        else:
            top_children.append(n_idx)

    root_dims = [max(1e-4, float(x)) for x in blueprint.metric_bbox_m]
    root_aff = {
        "wgp_version": "2.0.0",
        "model_id": blueprint.blueprint_id,
        "category": blueprint.category,
        "supported_verbs": [{"verb": str(vb)} for vb in verbs],
        "sockets": all_sockets,
        "proxy_colliders": [
            {"type": "box", "dimensions": root_dims, "offset": [0.0, 0.5 * root_dims[1], 0.0]}
        ],
    }
    root_idx = len(nodes)
    nodes.append(
        {
            "name": blueprint.blueprint_id,
            "children": top_children,
            "extras": {
                "assembly_id": blueprint.blueprint_id,
                "hierarchy_tier": 1,
                "bbox_meters": [float(x) for x in blueprint.metric_bbox_m],
            },
            "extensions": {EXT_WGP_AFFORDANCE_NAME: root_aff},
        }
    )

    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "synapse-wgp-geo-v9"},
        "extensionsUsed": [EXT_WGP_AFFORDANCE_NAME],
        "extensions": {EXT_WGP_AFFORDANCE_NAME: root_aff},
        "scene": 0,
        "scenes": [{"name": blueprint.blueprint_id, "nodes": [root_idx]}],
        "nodes": nodes,
        "meshes": meshes,
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "extras": {"scene_stage_ir_v3": stage_ir},
    }
    return write_glb_chunks(out_path, doc, bin_buf)
