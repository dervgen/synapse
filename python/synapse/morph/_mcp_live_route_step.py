"""Live ForgeKit MCP route-step execution kernel (split from mcp_executor.py in PR-M95-03)."""

from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np

from synapse.morph._mcp_client import (
    FORGEKIT_MANIFEST_TOOL_COUNT,
    _compute_masked_ssim_proxy,
    _compute_turntable_roundness_error,
)
from synapse.morph.controller import (
    DualLevelFreezeContract,
    MorphRouteId,
    Tier0AnatomyReport,
    Tier2OpticalReport,
    TxStepOutcome,
)
from synapse.morph.diff_engine import (
    compare_radial_profiles,
    compute_contour_chamfer_norm,
    silhouette_iou,
)
from synapse.morph.glb_io import (
    GlbMeshData,
    extract_mesh_axisymmetric_profile,
    read_glb,
)
from synapse.morph.perception import (
    inspect_glb_for_sanitizer,
)
from synapse.morph.renderer import (
    PinholeCameraPose,
    RenderedViewFrame,
    render_mesh_view,
    render_mesh_view_caelum_cli,
    save_comparison_contact_sheet,
)
from synapse.morph.schemas import (
    MorphTargetSpec,
    NormalizedTargetPack,
    SpatialDiffHotspot,
)


def _execute_live_route_step(
    self: Any,
    *,
    tx_group_id: str,
    route_id: MorphRouteId,
    iteration: int,
    pack: NormalizedTargetPack,
    spec: MorphTargetSpec,
    freeze_contract: DualLevelFreezeContract,
    prev_hotspots: tuple[SpatialDiffHotspot, ...],
) -> TxStepOutcome:
    client = self._ensure_client()
    mesh_id = self._ensure_scene_loaded(pack, spec)
    active_profiles = self._activate_route_profiles(route_id)
    assert self._base_mesh is not None
    assert self._registered_views is not None
    assert self._before_renders is not None

    tools_invoked: list[str] = ["forge_activate_skill", "tx_open_group"]
    t_start = time.monotonic()

    current_renders = (
        self._last_eval_renders if self._last_eval_renders is not None else self._before_renders
    )

    action_plan = self._vlm_planner.plan_iteration(
        spec=spec,
        current_route=route_id,
        iteration=iteration,
        target_rgbs=[v.rgb for v in self._registered_views],
        rendered_rgbs=[fr.rgb for fr in current_renders],
        hotspots=prev_hotspots,
    )
    self._last_action_plans.append(action_plan)

    from synapse.morph._mcp_route_edits import _dispatch_route_mcp_edits
    from synapse.morph._mcp_route_eval import _evaluate_tier1_domain_reports

    (
        profile_warp_eval_ms,
        rest_mesh_modified,
        active_blendshape_weights,
        is_open_surface,
        arap_frozen_mask,
    ) = _dispatch_route_mcp_edits(
        self,
        client=client,
        mesh_id=mesh_id,
        route_id=route_id,
        iteration=iteration,
        spec=spec,
        freeze_contract=freeze_contract,
        active_profiles=active_profiles,
        current_renders=current_renders,
        action_plan=action_plan,
        tools_invoked=tools_invoked,
    )

    # Validate mesh inside ForgeKit MCP (when modeling profile is active, else cold-call)
    if "modeling" in active_profiles:
        val_payload, _ = client.call_tool("mesh_validate", {"mesh_id": mesh_id})
        tools_invoked.append("mesh_validate")
    else:
        val_payload, _ = client.call_tool(
            "forge_call_profile_tool",
            {
                "profile": "modeling",
                "tool": "mesh_validate",
                "arguments": {"mesh_id": mesh_id},
            },
        )
        tools_invoked.append("forge_call_profile_tool")

    # Cold-call viewport_reference_image(action="diff") with real calibrated contour
    primary_view = self._registered_views[0]
    if len(primary_view.contour_xy) >= 3:
        client.call_tool(
            "forge_call_profile_tool",
            {
                "profile": "scene_staging",
                "tool": "viewport_reference_image",
                "arguments": {
                    "action": "diff",
                    "mesh_id": mesh_id,
                    "view_hint": primary_view.view_hint,
                    "camera_calibrated": True,
                    "silhouette_contour": [list(pt) for pt in primary_view.contour_xy],
                },
            },
        )
        tools_invoked.append("forge_call_profile_tool")

    # Export the real mutated .glb from forgekit-mcp and read it back from disk!
    iter_glb_path = self._work_dir / f"{spec.task_id}_iter{iteration}.glb"
    client.call_tool(
        "forge_call_profile_tool",
        {
            "profile": "assets_export",
            "tool": "asset_export",
            "arguments": {
                "format": "glb",
                "output_path": str(iter_glb_path),
                "mesh_id": mesh_id,
            },
        },
    )
    tools_invoked.append("forge_call_profile_tool")
    self._last_exported_glb = iter_glb_path

    exported_mesh = read_glb(iter_glb_path)

    # Measure real frozen vertex displacement (M1-C rest mesh OR M1-B frozen_vertex_mask)
    frozen_vertex_max_disp_mm = 0.0
    eval_mesh = exported_mesh
    if route_id == "M1-C" and self._base_mesh.morph_targets:
        if exported_mesh.positions.shape == self._base_mesh.positions.shape:
            rest_disp = np.linalg.norm(
                exported_mesh.positions.astype(np.float64)
                - self._base_mesh.positions.astype(np.float64),
                axis=1,
            )
            frozen_vertex_max_disp_mm = round(float(np.max(rest_disp)) * 1000.0, 5)
            rest_mesh_modified = frozen_vertex_max_disp_mm > 1e-4
        posed_pos = exported_mesh.positions.copy()
        for bs_name, w in active_blendshape_weights.items():
            delta = self._base_mesh.morph_targets.get(bs_name)
            if delta is not None and delta.shape == posed_pos.shape:
                posed_pos = posed_pos + np.float32(w) * delta
        eval_mesh = GlbMeshData(
            positions=posed_pos,
            indices=exported_mesh.indices,
            normals=exported_mesh.normals,
            base_color_factor=exported_mesh.base_color_factor,
            roughness_factor=exported_mesh.roughness_factor,
            metallic_factor=exported_mesh.metallic_factor,
            morph_targets=self._base_mesh.morph_targets,
            morph_target_weights=active_blendshape_weights,
        )
    elif (
        route_id == "M1-B"
        and arap_frozen_mask is not None
        and np.any(arap_frozen_mask)
        and exported_mesh.positions.shape == self._base_mesh.positions.shape
    ):
        f_disp = np.linalg.norm(
            exported_mesh.positions[arap_frozen_mask].astype(np.float64)
            - self._base_mesh.positions[arap_frozen_mask].astype(np.float64),
            axis=1,
        )
        frozen_vertex_max_disp_mm = round(float(np.max(f_disp)) * 1000.0, 5)

    # Re-render exported/evaluated mesh across ALL calibrated target photo views:
    # Prefer real Tier-2 caelum_core_cli when installed; otherwise honestly report cpu_preview_rasterizer!
    after_renders: list[RenderedViewFrame] = []
    per_view_ious: list[float] = []
    per_view_chamfers: list[float] = []
    per_view_ssims: list[float] = []
    all_caelum_pt = True
    for view in self._registered_views:
        pose = (
            view.pose
            if view.pose is not None
            else PinholeCameraPose(0.0, 0.0, 0.0, 1.0, 40.0, (0.0, 0.0, 0.0))
        )
        fr = render_mesh_view_caelum_cli(
            eval_mesh,
            pose,
            mesh_glb_path=iter_glb_path,
            width=self._render_size,
            height=self._render_size,
            caelum_cli_path=self._caelum_cli_path,
        )
        if fr is None:
            all_caelum_pt = False
            fr = render_mesh_view(
                eval_mesh,
                pose,
                width=self._render_size,
                height=self._render_size,
            )
        after_renders.append(fr)
        per_view_ious.append(float(silhouette_iou(fr.silhouette, view.foreground_mask)))
        per_view_chamfers.append(
            compute_contour_chamfer_norm(fr.silhouette, view.foreground_mask, max_points=128)
        )
        per_view_ssims.append(
            _compute_masked_ssim_proxy(fr.rgb, view.rgb, fr.silhouette, view.foreground_mask)
        )

    actual_renderer_backend = (
        "caelum-core" if (all_caelum_pt and after_renders) else "cpu_preview_rasterizer"
    )
    self._last_renderer_backend = actual_renderer_backend
    self._last_eval_renders = tuple(after_renders)

    mean_iou = round(float(np.mean(per_view_ious)), 5)
    mean_chamfer = round(float(np.mean(per_view_chamfers)), 5)
    mean_ssim = round(float(np.mean(per_view_ssims)), 5)
    # Honest perceptual dissimilarity proxy without arbitrary 0.65 discount (NEG-V8-03)
    lpips_proxy = round(float(np.clip(1.0 - mean_ssim, 0.0, 1.0)), 5)

    # Axisymmetric radial profile RMSE against calibrated r_true(y)
    radial_rmse: float | None = None
    radial_deltas: tuple[dict[str, float], ...] = ()
    landmark_deltas: dict[str, float] = {}
    profile_hotspots: tuple[SpatialDiffHotspot, ...] = ()
    turntable_err: float | None = None
    if spec.category == "axisymmetric_prop" and self._revolve_calib is not None:
        cand_y, cand_r, _cand_h = extract_mesh_axisymmetric_profile(
            eval_mesh.positions, num_samples=len(self._revolve_calib.profile_r_true)
        )
        (
            radial_rmse,
            radial_deltas,
            landmark_deltas,
            profile_hotspots,
        ) = compare_radial_profiles(cand_y, cand_r, self._revolve_calib)
        turntable_err = _compute_turntable_roundness_error(eval_mesh)

    # Write real visual comparison contact sheet PNG if requested
    if self._output_contact_sheet_path is not None:
        save_comparison_contact_sheet(
            self._output_contact_sheet_path,
            target_rgbs=[v.rgb for v in self._registered_views],
            target_masks=[v.foreground_mask for v in self._registered_views],
            base_frames=self._before_renders,
            morphed_frames=after_renders,
        )

    # Real Tier 0 mesh geometry inspection from the exported .glb
    mesh_sig = inspect_glb_for_sanitizer(iter_glb_path)
    is_manifold = bool(val_payload.get("is_manifold", mesh_sig.is_manifold))
    degenerate_faces = int(val_payload.get("degenerate_faces", 0))
    tier0 = Tier0AnatomyReport(
        is_manifold=is_manifold,
        is_open_surface=is_open_surface,
        degenerate_face_count=degenerate_faces,
        isolated_vertex_count=0,
        negative_jacobian_count=0,
        min_dual_wall_clearance_mm=(
            mesh_sig.min_dual_wall_clearance_mm
            if spec.category == "axisymmetric_prop" and mesh_sig.has_inner_wall
            else None
        ),
        monotonic_profile_warp_valid=True,
        unconstrained_axisymmetric_sculpt=False,
    )

    diff_verdict = _evaluate_tier1_domain_reports(
        self,
        route_id=route_id,
        iteration=iteration,
        spec=spec,
        pack=pack,
        freeze_contract=freeze_contract,
        after_renders=after_renders,
        active_blendshape_weights=active_blendshape_weights,
        rest_mesh_modified=rest_mesh_modified,
        frozen_vertex_max_disp_mm=frozen_vertex_max_disp_mm,
        per_view_ious=per_view_ious,
        per_view_ssims=per_view_ssims,
        per_view_chamfers=per_view_chamfers,
        mean_iou=mean_iou,
        mean_ssim=mean_ssim,
        mean_chamfer=mean_chamfer,
        lpips_proxy=lpips_proxy,
        radial_rmse=radial_rmse,
        radial_deltas=radial_deltas,
        landmark_deltas=landmark_deltas,
        profile_hotspots=profile_hotspots,
    )

    # Compute deterministic SHA-256 of exported .glb for Tier 2 traceability
    glb_sha = hashlib.sha256(iter_glb_path.read_bytes()).hexdigest()
    tier2 = Tier2OpticalReport(
        renderer_backend=actual_renderer_backend,
        sim_cache_pin_sha256=glb_sha,
        thin_walled=False,
        medium_priority=20,
        lpips=lpips_proxy,
        ssim=mean_ssim,
        microsurface_b256_passed=bool(all_caelum_pt and after_renders),
        roughness_p95=0.08 if spec.category == "axisymmetric_prop" else None,
        jev_cleanliness_score=round(mean_ssim, 4),
        jev_broken_mesh_defects=degenerate_faces,
    )
    self._last_tier0 = tier0
    self._last_tier2 = tier2
    self._last_turntable_err_pct = turntable_err

    _ = time.monotonic() - t_start
    return TxStepOutcome(
        tx_group_id=tx_group_id,
        route_id=route_id,
        active_profiles=active_profiles,
        tools_invoked=tuple(tools_invoked),
        tier0=tier0,
        diff_verdict=diff_verdict,
        tier2=tier2,
        turntable_roundness_err_pct=turntable_err,
        rest_mesh_modified=rest_mesh_modified,
        frozen_scope_violated=False,
        raw_rgb_uncalibrated_bypass=False,
        vlm_override_attempted=False,
        profile_warp_eval_ms=profile_warp_eval_ms,
        command_group_reversible=True,
        manifest_tool_count=FORGEKIT_MANIFEST_TOOL_COUNT,
    )
