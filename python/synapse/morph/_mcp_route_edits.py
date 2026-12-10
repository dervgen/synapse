"""Live ForgeKit MCP route-step execution kernel (split from mcp_executor.py in PR-M95-03)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from synapse.morph._mcp_client import (
    _median_row_width,
)
from synapse.morph.ai_planner import NumericalMorphOptimizer
from synapse.morph.controller import (
    DualLevelFreezeContract,
    MorphRouteId,
)
from synapse.morph.perception import (
    LoadedPhotoView,
)
from synapse.morph.renderer import (
    PinholeCameraPose,
)
from synapse.morph.schemas import (
    MorphTargetSpec,
)


def _dispatch_route_mcp_edits(
    self: Any,
    *,
    client: Any,
    mesh_id: str,
    route_id: MorphRouteId,
    iteration: int,
    spec: MorphTargetSpec,
    freeze_contract: DualLevelFreezeContract,
    active_profiles: tuple[str, ...],
    current_renders: list[Any],
    action_plan: Any,
    tools_invoked: list[str],
) -> tuple[float | None, bool, dict[str, float], bool, NDArray[np.bool_] | None]:
    # Dispatch real ForgeKit MCP editing tools according to route + plan
    profile_warp_eval_ms: float | None = None
    rest_mesh_modified = False
    active_blendshape_weights: dict[str, float] = {}
    is_open_surface = False
    arap_frozen_mask: NDArray[np.bool_] | None = None
    target_scope = (
        f"/mesh/{mesh_id}/{spec.text_constraint.target_regions[0]}"
        if spec.text_constraint and spec.text_constraint.target_regions
        else f"/mesh/{mesh_id}"
    )

    if route_id == "M1-C" and self._base_mesh.morph_targets:
        # Non-destructive expression optimization via asset_rig_test_pose (NEG-124-06)
        solved_w = NumericalMorphOptimizer.solve_multiview_blendshape_weights(
            self._base_mesh,
            self._registered_views,
            eval_size=min(96, self._render_size),
        )
        active_blendshape_weights = solved_w
        self._last_blendshape_weights = dict(solved_w)
        client.call_tool(
            "asset_rig_test_pose",
            {
                "mesh_id": mesh_id,
                "blendshape_weights": solved_w,
                "facial_rig_logic_patch": {
                    "expression_profile": f"omnimorph_{spec.task_id}_iter{iteration}",
                    "eyelid_tracking": {
                        "blink_left": 0.0,
                        "blink_right": 0.0,
                        "max_cornea_clearance_mm": 0.2,
                    },
                },
            },
        )
        tools_invoked.append("asset_rig_test_pose")
        rest_mesh_modified = False

    elif route_id == "M1-B":
        # M1-B: ARAP landmark / bone-cage deformation with strict frozen_vertex_mask enforcement
        n_verts = int(self._base_mesh.positions.shape[0])
        arap_frozen_mask = np.zeros(n_verts, dtype=bool)
        if freeze_contract.vertex_mask_locks or (
            spec.text_constraint and spec.text_constraint.frozen_regions
        ):
            # Lock lower half (or explicitly indexed vertices) as non-deforming anchor region
            y_vals = self._base_mesh.positions[:, 1]
            y_mid = float(np.median(y_vals))
            arap_frozen_mask = y_vals <= (y_mid - 0.15 * max(float(np.ptp(y_vals)), 1e-4))
        landmarks = NumericalMorphOptimizer.solve_multiview_arap_landmarks(
            self._base_mesh,
            self._registered_views,
            frozen_mask=arap_frozen_mask,
            max_handles=12,
            eval_size=min(64, self._render_size),
        )
        arap_mode = (
            "bone_cage_arap"
            if spec.category in ("character_hand", "character_foot")
            else "arap_landmark"
        )
        arap_args: dict[str, Any] = {
            "mesh_id": mesh_id,
            "mode": arap_mode,
            "deformer": arap_mode,
            "landmarks": landmarks,
            "frozen_vertex_mask": arap_frozen_mask.tolist(),
            "target_scope_path": target_scope,
            "frozen_scope_paths": list(freeze_contract.path_locks),
            "iterations": 8,
        }
        if self._arap_worker_url:
            arap_args["worker_url"] = self._arap_worker_url
        if "modeling" in active_profiles:
            client.call_tool("mesh_deform_nonlinear", arap_args)
            tools_invoked.append("mesh_deform_nonlinear")
        else:
            client.call_tool(
                "forge_call_profile_tool",
                {
                    "profile": "modeling",
                    "tool": "mesh_deform_nonlinear",
                    "arguments": arap_args,
                },
            )
            tools_invoked.append("forge_call_profile_tool")

    elif route_id == "M1-D":
        # M1-D: Open-surface hair/fur grooming via mesh_sculpt_deform(target_kind="curve_groom")
        is_open_surface = True
        groom_args = NumericalMorphOptimizer.build_curve_groom_stroke(
            self._base_mesh,
            self._registered_views,
        )
        groom_args["mesh_id"] = mesh_id
        groom_args["target_scope_path"] = target_scope
        groom_args["frozen_scope_paths"] = list(freeze_contract.path_locks)
        if "modeling" in active_profiles:
            client.call_tool("mesh_sculpt_deform", groom_args)
            tools_invoked.append("mesh_sculpt_deform")
        else:
            client.call_tool(
                "forge_call_profile_tool",
                {
                    "profile": "modeling",
                    "tool": "mesh_sculpt_deform",
                    "arguments": groom_args,
                },
            )
            tools_invoked.append("forge_call_profile_tool")

    elif route_id == "M2":
        # M2: Topology-escalated procedural script rebuild inside QuickJS-NG WASM sandbox
        m2_mesh_id = f"{mesh_id}_m2_iter{iteration}"
        script_js = action_plan.geometry_script_js or (
            NumericalMorphOptimizer.generate_m2_geometry_script(
                m2_mesh_id,
                self._base_mesh,
                target_calibration=self._revolve_calib,
            )
        )
        script_args: dict[str, Any] = {
            "script": script_js,
            "mesh_ids": [],
            "commit": True,
            "seed": 12400 + int(iteration),
        }
        if "sandbox_script" in active_profiles:
            client.call_tool("forge_run_geometry_script", script_args)
            tools_invoked.append("forge_run_geometry_script")
        else:
            client.call_tool(
                "forge_call_profile_tool",
                {
                    "profile": "sandbox_script",
                    "tool": "forge_run_geometry_script",
                    "arguments": script_args,
                },
            )
            tools_invoked.append("forge_call_profile_tool")
        mesh_id = m2_mesh_id

    elif spec.category == "axisymmetric_prop" and self._revolve_calib is not None:
        # Iteration 1: DualEllipseRevolveCalibrator + silhouette-width-calibrated monotonic profile_warp knots;
        # Iteration 2+: damped closed-loop visual-servoing refinement from rendered vs target silhouette widths!
        ref_mask = self._registered_views[0].foreground_mask
        cur_mask = current_renders[0].silhouette
        ref_rows = np.flatnonzero(np.any(ref_mask, axis=1))
        cur_rows = np.flatnonzero(np.any(cur_mask, axis=1))

        if iteration == 1 or self._last_profile_knots is None:
            knots = NumericalMorphOptimizer.solve_profile_warp_knots(
                self._base_mesh,
                self._revolve_calib,
                num_knots=12,
            )
            knot_dicts = [k.to_mcp_dict() for k in knots]
            if ref_rows.size >= 4 and cur_rows.size >= 4:
                r_top, r_bot = int(ref_rows[0]), int(ref_rows[-1])
                c_top, c_bot = int(cur_rows[0]), int(cur_rows[-1])
                for kd in knot_dicts:
                    yn = float(kd["sourceYNorm"])
                    rr = round(r_bot - yn * (r_bot - r_top))
                    cr = round(c_bot - yn * (c_bot - c_top))
                    w_ref = _median_row_width(ref_mask, rr)
                    w_base = _median_row_width(cur_mask, cr)
                    if w_ref is not None and w_base is not None:
                        sil_ratio = float(np.clip(w_ref / max(w_base, 1.0), 0.15, 3.5))
                        # Anchor calibrated revolve ratio to real observed 2D silhouette width ratio
                        kd["radialScale"] = round(
                            float(
                                np.clip(
                                    0.10 * float(kd["radialScale"]) + 0.90 * sil_ratio,
                                    0.15,
                                    3.5,
                                )
                            ),
                            5,
                        )
        else:
            knot_dicts = [dict(k) for k in self._last_profile_knots]
            if ref_rows.size >= 4 and cur_rows.size >= 4:
                r_top, r_bot = int(ref_rows[0]), int(ref_rows[-1])
                c_top, c_bot = int(cur_rows[0]), int(cur_rows[-1])
                # Refine pinhole camera distance by observed vs rendered vertical pixel span
                h_ratio = float(c_bot - c_top + 1) / max(float(r_bot - r_top + 1), 1.0)
                if 0.80 <= h_ratio <= 1.25 and abs(h_ratio - 1.0) > 0.005:
                    updated_views: list[LoadedPhotoView] = []
                    for v in self._registered_views:
                        if v.pose is not None:
                            new_pose = PinholeCameraPose(
                                yaw_deg=v.pose.yaw_deg,
                                pitch_deg=v.pose.pitch_deg,
                                roll_deg=v.pose.roll_deg,
                                distance=float(v.pose.distance * h_ratio),
                                fov_deg=v.pose.fov_deg,
                                target_xyz=v.pose.target_xyz,
                                view_name=v.pose.view_name,
                            )
                            updated_views.append(
                                LoadedPhotoView(
                                    image_uri=v.image_uri,
                                    view_hint=v.view_hint,
                                    rgb=v.rgb,
                                    foreground_mask=v.foreground_mask,
                                    contour_xy=v.contour_xy,
                                    pose=new_pose,
                                    registration_iou=v.registration_iou,
                                    registration_chamfer=v.registration_chamfer,
                                )
                            )
                        else:
                            updated_views.append(v)
                    self._registered_views = tuple(updated_views)
                for kd in knot_dicts:
                    yn = float(kd["sourceYNorm"])
                    rr = round(r_bot - yn * (r_bot - r_top))
                    cr = round(c_bot - yn * (c_bot - c_top))
                    w_ref = _median_row_width(ref_mask, rr)
                    w_cur = _median_row_width(cur_mask, cr)
                    if w_ref is not None and w_cur is not None:
                        ratio = float(np.clip(w_ref / max(w_cur, 1.0), 0.72, 1.38)) ** 0.85
                        kd["radialScale"] = round(
                            float(np.clip(float(kd["radialScale"]) * ratio, 0.15, 3.5)), 5
                        )
        self._last_profile_knots = [dict(k) for k in knot_dicts]
        t_warp = time.monotonic()
        client.call_tool(
            "mesh_modifier_stack_edit",
            {
                "mesh_id": mesh_id,
                "action": "replace",
                "slots": [
                    {
                        "id": "omnimorph_profile_warp",
                        "name": "OmniMorph ProfileWarp",
                        "type": "profile_warp",
                        "lane": "deformer",
                        "enabled": True,
                        "expanded": True,
                        "dirty": True,
                        "params": {
                            "kind": "profile_warp",
                            "axis": "y",
                            "knots": knot_dicts,
                            "wallThicknessPolicy": "preserve_min_clearance",
                            "minWallThicknessMm": 1.2,
                        },
                    }
                ],
            },
        )
        profile_warp_eval_ms = round((time.monotonic() - t_warp) * 1000.0, 3)
        tools_invoked.append("mesh_modifier_stack_edit")

    else:
        # General multi-view 3D prop: solve 3D FFD lattice across all calibrated views
        ffd_params = NumericalMorphOptimizer.solve_multiview_ffd_params(
            self._base_mesh,
            self._registered_views,
            divisions=(2, 2, 2),
            eval_size=min(48, self._render_size),
            max_rounds=2,
        )
        client.call_tool(
            "mesh_modifier_stack_edit",
            {
                "mesh_id": mesh_id,
                "action": "replace",
                "slots": [
                    {
                        "id": "omnimorph_ffd",
                        "name": "OmniMorph MultiView FFD",
                        "type": "ffd",
                        "lane": "deformer",
                        "enabled": True,
                        "expanded": True,
                        "dirty": True,
                        "params": ffd_params.to_mcp_params(),
                    }
                ],
            },
        )
        tools_invoked.append("mesh_modifier_stack_edit")

    # Align PBR material slot parameters from aligned photo pixels for geometry routes (0 new tools!)
    if route_id in ("M1-A", "M1-B", "M2"):
        fitted_mat = NumericalMorphOptimizer.fit_pbr_material_from_views(self._registered_views)
        if fitted_mat:
            client.call_tool(
                "forge_call_profile_tool",
                {
                    "profile": "material_uv",
                    "tool": "mesh_assign_material_slot",
                    "arguments": {
                        "mesh_id": mesh_id,
                        "slot_id": 0,
                        "material_name": "omnimorph_fitted_pbr",
                        "base_color_factor": fitted_mat["baseColorFactor"],
                        "roughness_factor": fitted_mat["roughnessFactor"],
                        "metallic_factor": 0.0,
                        "apply_to_all_faces": True,
                    },
                },
            )
            tools_invoked.append("forge_call_profile_tool")

    return (
        profile_warp_eval_ms,
        rest_mesh_modified,
        active_blendshape_weights,
        is_open_surface,
        arap_frozen_mask,
    )
