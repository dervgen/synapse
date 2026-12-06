"""Multi-view MRF human wearable decomposition, small accessories, and video pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from synapse.bridge.aether_bridge import get_aether_asset_ir, require_aether_geo
from synapse.errors import BackendUnavailableError
from synapse.recon._human_glb_io import (
    export_composable_human_glb,
)
from synapse.recon._human_materials import (
    build_material_descriptor_for_slot,
    generate_manifold_body_skin_template,
    resolve_lateral_wearable_slot,
)
from synapse.recon._human_rig import (
    HUMANOID_SKELETON_SPEC,
    WEARABLE_PART_LABEL_MAP,
    WEARABLE_SLOT_DEFAULTS,
    ComposableHumanExportReport,
    _normalize_triangles_and_normals,
    build_default_humanoid_skeleton,
    compute_rigid_humanoid_skinning,
)
from synapse.recon.types import MocapKinematics


def process_small_accessories(
    roi_boxes: list[dict[str, Any]],
    *,
    dwpose_keypoints: dict[str, Any] | None = None,
    limb_vertices: np.ndarray | None = None,
    trellis_fn: Any = None,
    small_px_threshold: float = 24.0,
) -> list[dict[str, Any]]:
    """Route <24px accessories to RoI refinement or asset-vault + SurfacePin/LimbFit anchors."""
    aether_geo = require_aether_geo()
    parts_meta: list[dict[str, Any]] = []

    for idx, box_item in enumerate(roi_boxes):
        raw_lbl = str(box_item.get("label", "custom")).strip().lower()
        bbox = box_item.get("bbox")
        short_side = float(box_item.get("short_side_px", 0.0))
        vis_frames = int(box_item.get("visible_frames", 5))
        if short_side >= small_px_threshold and vis_frames >= 3:
            continue

        slot = str(
            box_item.get("resolved_slot")
            or resolve_lateral_wearable_slot(raw_lbl, bbox, dwpose_keypoints)
        )
        score = float(box_item.get("score", 0.7))
        layer, mode, mat_cat, clearance = WEARABLE_SLOT_DEFAULTS.get(
            slot, WEARABLE_SLOT_DEFAULTS["custom"]
        )

        # Dual-mode routing: RoI zoomed TRELLIS refinement vs asset-vault catalog template + pin
        refined_mesh: dict[str, np.ndarray] | None = None
        if trellis_fn is not None and score >= 0.75:
            trellis_out = trellis_fn(box_item)
            if (
                isinstance(trellis_out, dict)
                and "vertices" in trellis_out
                and "faces" in trellis_out
            ):
                refined_mesh = _extract_part_arrays(trellis_out)
            provenance = "roi_refined"
            catalog_ref = ""
        else:
            provenance = "vault_catalog_matched"
            catalog_ref = f"asset-vault://wardrobe/accessories/{slot}_default.glb"

        surface_pin: dict[str, Any] | None = None
        if mode == "surface_pin" or slot in ("brooch", "hair_accessory"):
            parent = "hair_scalp" if slot == "hair_accessory" else "apparel_outer"
            surface_pin = {
                "parent_slot_id": parent,
                "triangle_index": int(box_item.get("triangle_index", 0)),
                "barycentric": [0.34, 0.33, 0.33],
                "fallback_uv": [0.5, 0.5],
                "normal_offset_m": 0.002,
                "tangent_angle_rad": 0.0,
                "scale": 1.0,
            }

        limb_fit: dict[str, Any] | None = None
        if (
            limb_vertices is not None
            and len(limb_vertices) >= 3
            and slot in ("bracelet_l", "bracelet_r", "anklet_l", "anklet_r", "necklace", "ring")
        ):
            limb_arr = np.asarray(limb_vertices, dtype=np.float64)
            default_center = limb_arr.mean(axis=0)
            slice_center = box_item.get("slice_center") or [
                float(default_center[0]),
                float(default_center[1]),
                float(default_center[2]),
            ]
            slice_vec = np.asarray(slice_center, dtype=np.float64)
            axial_win = float(
                box_item.get(
                    "axial_half_window_m",
                    max(0.08, float(np.ptp(limb_arr[:, 1])) * 0.1),
                )
            )
            radial_search = float(
                box_item.get(
                    "radial_search_radius_m",
                    max(0.25, float(np.max(np.linalg.norm(limb_arr - slice_vec, axis=1))) + 0.05),
                )
            )
            fit_raw = aether_geo.fit_limb_cross_section(
                limb_arr,
                slice_center=[float(slice_vec[0]), float(slice_vec[1]), float(slice_vec[2])],
                limb_axis=box_item.get("limb_axis") or [0.0, 1.0, 0.0],
                axial_half_window_m=axial_win,
                radial_search_radius_m=radial_search,
                safety_gap_mm=min(3.0, max(1.5, float(clearance))),
            )
            limb_fit = {
                "limb_semi_axis_a": float(fit_raw["limb_semi_axis_a"]),
                "limb_semi_axis_b": float(fit_raw["limb_semi_axis_b"]),
                "target_semi_axis_a": float(fit_raw["target_semi_axis_a"]),
                "target_semi_axis_b": float(fit_raw["target_semi_axis_b"]),
                "safety_gap_mm": float(fit_raw["safety_gap_mm"]),
            }

        parts_meta.append(
            {
                "partId": f"{slot}_small_{idx}",
                "slot": slot,
                "layer": int(layer),
                "attachmentMode": mode,
                "materialCategory": int(mat_cat),
                "minClearanceMm": float(clearance),
                "occlusionRegions": [],
                "occlusionMaskUri": "",
                "surfacePin": surface_pin,
                "limbFit": limb_fit,
                "vaultCatalogRef": catalog_ref,
                "shortSidePx": short_side,
                "provenance": provenance,
                **({"refined_mesh": refined_mesh} if refined_mesh is not None else {}),
            }
        )
    return parts_meta


def _extract_part_arrays(part_mesh: dict[str, Any]) -> dict[str, np.ndarray]:
    """Normalize C++ aether_geo returned part dictionary into float64/int32 NumPy arrays."""
    verts = np.asarray(part_mesh["vertices"], dtype=np.float64)
    faces = np.asarray(part_mesh["faces"], dtype=np.int32)
    nv = int(verts.shape[0])
    norms = (
        np.asarray(part_mesh["normals"], dtype=np.float64)
        if "normals" in part_mesh
        else np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), (nv, 1))
    )
    uvs = (
        np.asarray(part_mesh["uvs"], dtype=np.float64)
        if "uvs" in part_mesh
        else np.zeros((nv, 2), dtype=np.float64)
    )
    joints = (
        np.asarray(part_mesh["joints"], dtype=np.float64)
        if "joints" in part_mesh
        else compute_rigid_humanoid_skinning(verts)[0].astype(np.float64)
    )
    weights = (
        np.asarray(part_mesh["weights"], dtype=np.float64)
        if "weights" in part_mesh
        else compute_rigid_humanoid_skinning(verts)[1]
    )
    return {
        "vertices": verts,
        "faces": faces,
        "normals": norms,
        "uvs": uvs,
        "joints": joints,
        "weights": weights,
    }


def decompose_human_mesh_mrf(
    vertices: np.ndarray,
    faces: np.ndarray,
    multi_view_observations: list[dict[str, Any]],
    *,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    bone_indices: np.ndarray | None = None,
    bone_weights: np.ndarray | None = None,
    roi_boxes: list[dict[str, Any]] | None = None,
    dwpose_keypoints: dict[str, Any] | None = None,
    complete_body_skin: bool = True,
    push_out_shells: bool = True,
    trellis_fn: Any = None,
) -> dict[str, Any]:
    """Thin Python orchestrator around C++20 ``aether_geo.segment_mesh_multi_view_mrf``.

    Executes multi-view MRF surface cut, completes occluded manifold ``body_skin``
    (>= 1500 vertices), enforces millimeter SSOT clearance via ``push_out_shell_layers``,
    assigns RFC 0091 ``MaterialCategory`` + ACEScg + Toksvig roughness, and integrates
    ``<24px`` small accessory RoI/vault entries without Python per-vertex loops.
    """
    aether_geo = require_aether_geo()
    aether_ir = get_aether_asset_ir()

    verts, tris, norms, uv_arr = _normalize_triangles_and_normals(vertices, faces, normals, uvs)
    if bone_indices is None or bone_weights is None:
        b_idx, b_wt = compute_rigid_humanoid_skinning(verts, num_joints=len(HUMANOID_SKELETON_SPEC))
    else:
        b_idx = np.asarray(bone_indices, dtype=np.float64)
        b_wt = np.asarray(bone_weights, dtype=np.float64)

    # Ensure C++ pySegmentMeshMultiViewMrf gets contiguous float64 / int64 view buffers
    prepared_views: list[dict[str, Any]] = []
    for obs in multi_view_observations:
        vd = dict(obs)
        vd["label_map"] = np.asarray(obs["label_map"], dtype=np.int64).reshape(-1)
        if obs.get("confidence_map") is not None:
            vd["confidence_map"] = np.asarray(obs["confidence_map"], dtype=np.float64).reshape(-1)
        if obs.get("depth_map") is not None:
            vd["depth_map"] = np.asarray(obs["depth_map"], dtype=np.float64).reshape(-1)
        prepared_views.append(vd)

    seg_res = aether_geo.segment_mesh_multi_view_mrf(
        verts,
        tris,
        prepared_views,
        normals=norms,
        uvs=uv_arr,
        joints=b_idx.astype(np.float64),
        weights=b_wt.astype(np.float64),
        num_labels=15,
        smoothness_weight=2.0,
        dihedral_sensitivity=6.0,
        icm_iterations=6,
        split_parts=True,
        cap_exposed_boundaries=True,
        max_hole_edges=32,
    )

    raw_parts = list(seg_res.get("parts") or [])
    part_entries: list[dict[str, Any]] = []
    bmin = tuple(float(x) for x in np.min(verts, axis=0))
    bmax = tuple(float(x) for x in np.max(verts, axis=0))
    body_skin_found = False

    # Short semantic-part loop (bounded <= 15 classes; zero per-vertex or per-face loops)
    for part in raw_parts:
        lbl_id = int(part.get("label", 0))
        if lbl_id == 0:
            continue
        slot_tuple = WEARABLE_PART_LABEL_MAP.get(lbl_id, ("custom",))
        slot = slot_tuple[0]
        arrays = _extract_part_arrays(part["mesh"])
        if int(arrays["faces"].shape[0]) == 0 or int(arrays["vertices"].shape[0]) < 3:
            continue

        provenance = "observed_reconstructed"
        if slot == "body_skin":
            body_skin_found = True
            skin_manifold = bool(aether_geo.check_manifold(arrays["vertices"], arrays["faces"]))
            skin_watertight = bool(aether_geo.check_watertight(arrays["vertices"], arrays["faces"]))
            if complete_body_skin and (
                int(arrays["vertices"].shape[0]) < 1500 or not skin_manifold or not skin_watertight
            ):
                tpl = generate_manifold_body_skin_template(
                    bounds_min=(bmin[0], bmin[1], bmin[2]),
                    bounds_max=(bmax[0], bmax[1], bmax[2]),
                )
                tr_skin = aether_geo.transfer_skin_weights(
                    verts,
                    tris,
                    b_idx.astype(np.float64),
                    b_wt.astype(np.float64),
                    tpl["vertices"],
                    max_influences=4,
                    normalize_weights=True,
                )
                arrays["vertices"] = tpl["vertices"]
                arrays["faces"] = tpl["faces"]
                arrays["normals"] = tpl["normals"]
                arrays["uvs"] = tpl["uvs"]
                arrays["joints"] = np.asarray(tr_skin["joints"], dtype=np.float64)
                arrays["weights"] = np.asarray(tr_skin["weights"], dtype=np.float64)
                provenance = "underlayer_template"

        part_entries.append({"slot": slot, "provenance": provenance, **arrays})

    if complete_body_skin and not body_skin_found:
        tpl = generate_manifold_body_skin_template(
            bounds_min=(bmin[0], bmin[1], bmin[2]),
            bounds_max=(bmax[0], bmax[1], bmax[2]),
        )
        tr_skin = aether_geo.transfer_skin_weights(
            verts,
            tris,
            b_idx.astype(np.float64),
            b_wt.astype(np.float64),
            tpl["vertices"],
            max_influences=4,
            normalize_weights=True,
        )
        part_entries.insert(
            0,
            {
                "slot": "body_skin",
                "provenance": "underlayer_template",
                "vertices": tpl["vertices"],
                "faces": tpl["faces"],
                "normals": tpl["normals"],
                "uvs": tpl["uvs"],
                "joints": np.asarray(tr_skin["joints"], dtype=np.float64),
                "weights": np.asarray(tr_skin["weights"], dtype=np.float64),
            },
        )

    # Sort parts inner -> outer by WEARABLE_SLOT_DEFAULTS layer index
    part_entries.sort(
        key=lambda item: WEARABLE_SLOT_DEFAULTS.get(item["slot"], WEARABLE_SLOT_DEFAULTS["custom"])[
            0
        ]
    )

    # Push outer layers safely outside body_skin using @aether//geo C++20 SSOT
    skin_entry = next((p for p in part_entries if p["slot"] == "body_skin"), None)
    if push_out_shells and skin_entry is not None:
        inner_v = skin_entry["vertices"]
        inner_f = skin_entry["faces"]
        inner_n = skin_entry["normals"]
        for entry in part_entries:
            slot = entry["slot"]
            if slot == "body_skin":
                continue
            target_mm = -1.0
            if aether_ir is not None and hasattr(aether_ir, "parse_wearable_slot"):
                parsed_slot = aether_ir.parse_wearable_slot(slot)
                if parsed_slot is not None:
                    target_mm = float(aether_ir.default_wearable_clearance_mm(parsed_slot))
            pushed = aether_geo.push_out_shell_layers(
                inner_v,
                inner_f,
                entry["vertices"],
                entry["faces"],
                outer_slot=slot,
                inner_normals=inner_n,
                outer_normals=entry["normals"],
                target_clearance_mm=target_mm,
            )
            entry["vertices"] = np.asarray(pushed["vertices"], dtype=np.float64)
            if "normals" in pushed:
                entry["normals"] = np.asarray(pushed["normals"], dtype=np.float64)
            entry["min_observed_clearance_mm"] = float(pushed.get("min_observed_clearance_mm", 0.0))
            entry["meets_ssot_clearance"] = bool(pushed.get("meets_ssot_clearance", True))

    # Process small accessories BEFORE merge so TRELLIS-refined accessory meshes are merged into GLB!
    small_meta_raw = (
        process_small_accessories(
            roi_boxes,
            dwpose_keypoints=dwpose_keypoints,
            limb_vertices=skin_entry["vertices"] if skin_entry is not None else verts,
            trellis_fn=trellis_fn,
        )
        if roi_boxes
        else []
    )
    small_meta_unmerged: list[dict[str, Any]] = []
    for item in small_meta_raw:
        refined = item.pop("refined_mesh", None)
        if (
            refined is not None
            and int(refined["faces"].shape[0]) > 0
            and int(refined["vertices"].shape[0]) >= 3
        ):
            part_entries.append(
                {
                    "slot": item["slot"],
                    "provenance": item["provenance"],
                    "part_meta_override": item,
                    **refined,
                }
            )
        else:
            small_meta_unmerged.append(item)

    # Vectorized merge across parts (prefix sum vertex/index offsets; zero vertex loops!)
    merged_verts = np.concatenate([p["vertices"] for p in part_entries], axis=0)
    merged_norms = np.concatenate([p["normals"] for p in part_entries], axis=0)
    merged_uvs = np.concatenate([p["uvs"] for p in part_entries], axis=0)
    merged_joints = np.concatenate([p["joints"] for p in part_entries], axis=0)
    merged_weights = np.concatenate([p["weights"] for p in part_entries], axis=0)

    v_counts = [int(p["vertices"].shape[0]) for p in part_entries]
    f_counts = [int(p["faces"].shape[0]) for p in part_entries]
    v_offsets = np.cumsum([0, *v_counts[:-1]]).tolist()
    f_offsets = np.cumsum([0, *f_counts[:-1]]).tolist()

    merged_faces = np.concatenate(
        [p["faces"] + int(v_off) for p, v_off in zip(part_entries, v_offsets, strict=True)],
        axis=0,
    ).astype(np.int32)

    submeshes: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    manifest_parts: list[dict[str, Any]] = []
    for mat_i, (p, f_off, f_cnt) in enumerate(zip(part_entries, f_offsets, f_counts, strict=True)):
        slot = p["slot"]
        layer, mode, mat_cat, clearance = WEARABLE_SLOT_DEFAULTS.get(
            slot, WEARABLE_SLOT_DEFAULTS["custom"]
        )
        submeshes.append(
            {
                "name": slot,
                "vertex_offset": 0,
                "index_start": int(f_off * 3),
                "index_count": int(f_cnt * 3),
                "material_index": int(mat_i),
            }
        )
        materials.append(build_material_descriptor_for_slot(slot, part_normals=p["normals"]))
        if "part_meta_override" in p:
            manifest_parts.append(p["part_meta_override"])
        else:
            manifest_parts.append(
                {
                    "partId": f"{slot}_{mat_i}",
                    "slot": slot,
                    "layer": int(layer),
                    "attachmentMode": mode,
                    "materialCategory": int(mat_cat),
                    "minClearanceMm": float(clearance),
                    "occlusionRegions": [],
                    "occlusionMaskUri": "",
                    "provenance": p["provenance"],
                }
            )

    manifest_parts.extend(small_meta_unmerged)

    return {
        "vertices": merged_verts,
        "faces": merged_faces,
        "normals": merged_norms,
        "uvs": merged_uvs,
        "bone_indices": np.rint(merged_joints).astype(np.int32),
        "bone_weights": merged_weights,
        "submeshes": submeshes,
        "materials": materials,
        "wearable_manifest": {
            "schema_version": 1,
            "asset_id": "composable_human",
            "parts": manifest_parts,
        },
        "face_labels": np.asarray(seg_res.get("face_labels", []), dtype=np.int32),
    }


def extract_human_parsing_priors(
    frames: np.ndarray,
    *,
    precomputed: dict[str, Any] | None = None,
    require_serving: bool = False,
) -> dict[str, Any]:
    """Obtain 15-class semantic priors via Foundary ``human_parsing``, optional ``unveil-ai``, or explicit fail-closed error."""
    if precomputed is not None:
        return precomputed

    import os

    from synapse.bridge.foundary_client import (
        FoundaryClient,
        HttpFoundaryTransport,
        decode_foundary_ndarray,
        encode_foundary_ndarray,
    )

    if (
        os.environ.get("FOUNDARY_URL", "").strip()
        or os.environ.get("DERVGEN_SERVING_URL", "").strip()
    ):
        allow_lb = os.environ.get("SYNAPSE_ALLOW_LOOPBACK", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        client = FoundaryClient(HttpFoundaryTransport(allow_loopback=allow_lb))
        resp = client.infer(
            "human_parsing",
            inputs={"frames": encode_foundary_ndarray(np.asarray(frames, dtype=np.uint8))},
            params={"return_probs": False},
        )
        lmaps = decode_foundary_ndarray(resp.outputs["label_maps"], dtype=np.int64)
        return {
            "label_maps": lmaps,
            "roi_boxes": resp.outputs.get("roi_boxes") or [],
            "dwpose_keypoints": resp.outputs.get("dwpose_keypoints") or {},
            "source": "foundary_human_parsing",
        }

    if not require_serving:
        try:
            import importlib

            priors_mod = importlib.import_module("unveil.priors")
            parser = priors_mod.HumanApparelParser()
            parsed = parser.parse_sequence(frames)
            label_maps = np.stack([np.asarray(p.label_map, dtype=np.int64) for p in parsed], axis=0)
            rois = (
                [
                    {
                        "label": r.label_name,
                        "label_id": int(r.label),
                        "bbox": [
                            float(r.bbox.x),
                            float(r.bbox.y),
                            float(r.bbox.x2),
                            float(r.bbox.y2),
                        ],
                        "score": float(r.confidence),
                        "short_side_px": float(r.short_side_px),
                        "resolved_slot": r.resolved_slot,
                    }
                    for r in parsed[0].rois
                ]
                if parsed
                else []
            )
            dwpose = parsed[0].dwpose_priors.to_dict() if parsed else {}
            return {
                "label_maps": label_maps,
                "roi_boxes": rois,
                "dwpose_keypoints": dwpose,
                "source": "unveil_ai_priors",
            }
        except ImportError:
            pass

    raise BackendUnavailableError(
        "Neither FOUNDARY_URL/DERVGEN_SERVING_URL nor unveil-ai priors are configured for human_parsing.",
        agent_fix_hint=(
            "Start dervgen_serving / set FOUNDARY_URL or DERVGEN_SERVING_URL, "
            "or provide --priors-json / install unveil-ai."
        ),
    )


def _build_views_from_camera_trajectory(
    camera_trajectory: Any,
    lmaps: np.ndarray,
    w: int,
    h: int,
) -> list[dict[str, Any]]:
    """Build multi-view MRF camera projections from reconstructed `camera_trajectory` (or fallback)."""
    n_views = int(lmaps.shape[0])
    extrinsics = (
        getattr(camera_trajectory, "extrinsics", None) if camera_trajectory is not None else None
    )
    if extrinsics is not None and len(extrinsics) >= 1:
        ext_arr = np.asarray(extrinsics, dtype=np.float64)
        sample_count = min(4, len(ext_arr))
        idxs = np.linspace(0, len(ext_arr) - 1, sample_count, dtype=np.int64).tolist()
        intr = getattr(camera_trajectory, "intrinsics", None)
        fx = (
            float(intr[0, 0])
            if intr is not None and np.asarray(intr).shape == (3, 3)
            else float(max(w, h))
        )
        fy = (
            float(intr[1, 1])
            if intr is not None and np.asarray(intr).shape == (3, 3)
            else float(max(w, h))
        )
        proj = np.array(
            [
                [2.0 * fx / max(float(w), 1.0), 0.0, 0.0, 0.0],
                [0.0, 2.0 * fy / max(float(h), 1.0), 0.0, 0.0],
                [0.0, 0.0, -1.002, -0.2],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        views: list[dict[str, Any]] = []
        for fi in idxs:
            c2w = np.asarray(ext_arr[fi], dtype=np.float64).reshape(4, 4)
            w2c = np.linalg.inv(c2w)
            vp_col = (proj @ w2c).T.reshape(-1).tolist()
            cam_orig = c2w[:3, 3].tolist()
            views.append(
                {
                    "width": w,
                    "height": h,
                    "view_proj": [float(v) for v in vp_col],
                    "camera_origin": [float(v) for v in cam_orig],
                    "label_map": lmaps[fi % n_views],
                }
            )
        return views

    views = []
    for vi in range(min(4, max(1, n_views))):
        angle = 0.5 * np.pi * vi
        c, s = float(np.cos(angle)), float(np.sin(angle))
        vp = [c, 0.0, s, 0.0, 0.0, 1.0, 0.0, 0.0, -s, 0.0, c, 0.0, 0.0, -0.8, 0.0, 1.0]
        views.append(
            {
                "width": w,
                "height": h,
                "view_proj": vp,
                "camera_origin": [2.0 * s, 0.9, 2.0 * c],
                "label_map": lmaps[vi % n_views],
            }
        )
    return views


def run_composable_human_video_pipeline(
    *,
    frames: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    glb_path: Path,
    manifest_path: Path | None = None,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    kinematics: MocapKinematics | None = None,
    camera_trajectory: Any = None,
    texture_paths: dict[str, Path] | None = None,
    fps: float = 30.0,
    precomputed_priors: dict[str, Any] | None = None,
    require_serving: bool = False,
) -> ComposableHumanExportReport:
    """End-to-end thin composable human video-to-GLB decomposition & export pipeline."""
    priors = extract_human_parsing_priors(
        frames,
        precomputed=precomputed_priors,
        require_serving=require_serving,
    )
    lmaps = np.asarray(priors["label_maps"], dtype=np.int64)
    h, w = int(lmaps.shape[1]), int(lmaps.shape[2])
    views = _build_views_from_camera_trajectory(camera_trajectory, lmaps, w, h)

    decomp = decompose_human_mesh_mrf(
        vertices,
        faces,
        views,
        normals=normals,
        uvs=uvs,
        roi_boxes=priors.get("roi_boxes"),
        dwpose_keypoints=priors.get("dwpose_keypoints"),
        complete_body_skin=True,
        push_out_shells=True,
    )

    return export_composable_human_glb(
        glb_path=glb_path,
        manifest_path=manifest_path,
        vertices=decomp["vertices"],
        faces=decomp["faces"],
        normals=decomp["normals"],
        uvs=decomp["uvs"],
        submeshes=decomp["submeshes"],
        materials=decomp["materials"],
        joints=build_default_humanoid_skeleton(),
        bone_indices=decomp["bone_indices"],
        bone_weights=decomp["bone_weights"],
        kinematics=kinematics,
        wearable_manifest=decomp["wearable_manifest"],
        texture_paths=texture_paths,
        fps=fps,
        require_skinning=True,
        embed_textures=bool(texture_paths),
        auto_synth_skinning=False,
    )
