"""Live stdio JSON-RPC ForgeKit MCP Client & Multi-View Photo-to-Model Executor (RFC 0124).

Bridges ``OmniMorphController`` directly to a live ``forgekit-mcp`` Node.js server process over
stdio JSON-RPC 2.0 (``initialize`` -> ``tools/call``), closing the real perception-plan-act-verify
loop without any hardcoded step plans or simulated outcomes:

1. Loads the real approximate ``.glb`` model and ``K`` multi-angle target photos from disk.
2. Segments foreground silhouettes and calibrates 2D-3D camera poses (``register_multiview_cameras``
   + ``calibrate_revolve_from_photo`` for axisymmetric glassware).
3. Runs ``VlmMorphPlanner`` + ``NumericalMorphOptimizer`` to compute legal ForgeKit tool arguments
   (monotonic ``profile_warp``, multi-view 3D ``ffd``, ``arap_landmark`` / ``bone_cage_arap``,
   non-destructive ``asset_rig_test_pose`` ``blendshape_weights``).
4. Invokes real MCP tools inside ``tx_open_group`` / ``tx_commit_group`` / ``tx_rollback_group``
   respecting ``DualLevelFreezeContract``, ``<= 2`` active domain profiles (``<= 3`` LRU), and
   strictly ``157`` manifest tools (``0`` net-new tools).
5. Exports the mutated ``.glb`` from ``forgekit-mcp``, reads it back from disk, re-renders every
   calibrated view, computes genuine multi-view IoU / Chamfer / SSIM / wall thickness / rest-mesh
   freeze metrics, and optionally writes a side-by-side multi-view comparison PNG contact sheet.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from synapse.metrics.fgpp_fidelity import silhouette_iou
from synapse.morph._mcp_client import (
    ForgeKitStdioMcpClient as ForgeKitStdioMcpClient,
)
from synapse.morph._mcp_client import (
    _compute_masked_ssim_proxy as _compute_masked_ssim_proxy,
)
from synapse.morph._mcp_client import (
    _compute_turntable_roundness_error as _compute_turntable_roundness_error,
)
from synapse.morph._mcp_client import (
    _median_row_width as _median_row_width,
)
from synapse.morph._mcp_client import (
    _resolve_local_file as _resolve_local_file,
)
from synapse.morph._mcp_client import (
    resolve_forgekit_mcp_command as resolve_forgekit_mcp_command,
)
from synapse.morph.ai_planner import (
    MorphActionPlan,
    VlmMorphPlanner,
)
from synapse.morph.controller import (
    ROUTE_ACTIVE_PROFILES,
    DualLevelFreezeContract,
    MorphRouteId,
    TxStepOutcome,
)
from synapse.morph.diff_engine import (
    OmniDiffEngine,
)
from synapse.morph.glb_io import (
    GlbMeshData,
    compute_mesh_bounds,
    read_glb,
)
from synapse.morph.perception import (
    FoundaryServingPerceptionClient,
    LoadedPhotoView,
    calibrate_revolve_from_photo,
    load_photo_view,
    register_multiview_cameras,
)
from synapse.morph.renderer import (
    PinholeCameraPose,
    RenderedViewFrame,
    render_mesh_view,
)
from synapse.morph.revolve_calibrator import RevolveCalibrationResult
from synapse.morph.schemas import (
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    MorphTargetSpec,
    NormalizedTargetPack,
    OmniMorphExitError,
    SpatialDiffHotspot,
)


class LiveForgeKitMcpExecutor:
    """Real end-to-end ``ForgeKitRouteExecutor`` backed by stdio ``forgekit-mcp`` + real rendering."""

    def __init__(
        self,
        *,
        spec_base_dir: Path | None = None,
        output_glb_path: Path | None = None,
        output_contact_sheet_path: Path | None = None,
        forgekit_mcp_cmd: Sequence[str] | None = None,
        vlm_planner: VlmMorphPlanner | None = None,
        work_dir: Path | None = None,
        render_size: int = 160,
        diff_engine: OmniDiffEngine | None = None,
        foundary_serving_url: str | None = None,
        arap_worker_url: str | None = None,
        caelum_cli_path: str | Path | None = None,
    ) -> None:
        self._spec_base_dir = spec_base_dir
        self._output_glb_path = output_glb_path
        self._output_contact_sheet_path = output_contact_sheet_path
        self._explicit_cmd = list(forgekit_mcp_cmd) if forgekit_mcp_cmd else None
        self._vlm_planner = vlm_planner or VlmMorphPlanner()
        self._render_size = max(64, int(render_size))
        self._diff_engine = diff_engine or OmniDiffEngine()
        resolved_foundary = (
            foundary_serving_url or os.environ.get("FOUNDARY_SERVING_URL") or ""
        ).strip()
        self._foundary_client: FoundaryServingPerceptionClient | None = (
            FoundaryServingPerceptionClient(resolved_foundary) if resolved_foundary else None
        )
        self._arap_worker_url = (
            arap_worker_url or os.environ.get("FORGEKIT_GEO_WORKER_URL") or ""
        ).strip() or None
        self._caelum_cli_path = caelum_cli_path

        if work_dir is not None:
            self._work_dir = work_dir.resolve()
            self._work_dir.mkdir(parents=True, exist_ok=True)
            self._owns_work_dir = False
        else:
            self._work_dir = Path(tempfile.mkdtemp(prefix="omnimorph_live_")).resolve()
            self._owns_work_dir = True

        self._client: ForgeKitStdioMcpClient | None = None
        self._active_profiles: list[str] = []
        self._imported_mesh_id: str | None = None
        self._base_mesh: GlbMeshData | None = None
        self._base_glb_path: Path | None = None
        self._registered_views: tuple[LoadedPhotoView, ...] | None = None
        self._before_renders: tuple[RenderedViewFrame, ...] | None = None
        self._revolve_calib: RevolveCalibrationResult | None = None
        self._last_exported_glb: Path | None = None
        self._last_blendshape_weights: dict[str, float] = {}
        self._last_action_plans: list[MorphActionPlan] = []
        self._last_profile_knots: list[dict[str, float]] | None = None
        self._last_eval_renders: tuple[RenderedViewFrame, ...] | None = None
        self._last_renderer_backend: str = "cpu_preview_rasterizer"
        self._committed_glb_path: Path | None = None
        self._tx_snapshots: dict[str, Path] = {}

    @property
    def last_renderer_backend(self) -> str:
        return self._last_renderer_backend

    @property
    def work_dir(self) -> Path:
        return self._work_dir

    @property
    def last_exported_glb(self) -> Path | None:
        return self._last_exported_glb

    @property
    def committed_glb_path(self) -> Path | None:
        return self._committed_glb_path

    @property
    def last_blendshape_weights(self) -> dict[str, float]:
        return dict(self._last_blendshape_weights)

    @property
    def action_plans(self) -> tuple[MorphActionPlan, ...]:
        return tuple(self._last_action_plans)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def _ensure_client(self) -> ForgeKitStdioMcpClient:
        if self._client is None:
            cmd = resolve_forgekit_mcp_command(self._explicit_cmd, safe_root=self._work_dir)
            self._client = ForgeKitStdioMcpClient(cmd, cwd=self._work_dir)
            self._client.start()
        return self._client

    def check_backend_health(self) -> None:
        client = self._ensure_client()
        tools = client.list_tools()
        if not tools:
            raise OmniMorphExitError(
                "forgekit-mcp returned an empty tool list.",
                exit_code=EXIT_BACKEND_UNAVAILABLE,
            )

    def _activate_route_profiles(self, route_id: MorphRouteId) -> tuple[str, ...]:
        client = self._ensure_client()
        target_profiles = ROUTE_ACTIVE_PROFILES[route_id]
        for prof in target_profiles:
            if prof not in self._active_profiles:
                client.call_tool("forge_activate_skill", {"profile": prof})
                self._active_profiles.append(prof)
        # Keep active profile tracking aligned to LRU cap <= 2 domain profiles
        while len(self._active_profiles) > 2:
            self._active_profiles.pop(0)
        return target_profiles

    def _ensure_scene_loaded(self, pack: NormalizedTargetPack, spec: MorphTargetSpec) -> str:
        if (
            self._imported_mesh_id is not None
            and self._base_mesh is not None
            and self._registered_views is not None
        ):
            return self._imported_mesh_id

        base_path = _resolve_local_file(pack.resolved_base_uri, self._spec_base_dir)
        if not base_path.is_file():
            raise OmniMorphExitError(
                f"Approximate base .glb file not found: {base_path}",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                diagnostics={"resolved_base_uri": pack.resolved_base_uri},
            )
        # Copy base .glb into safe_root so forgekit-mcp safe-root confinement permits asset_import
        staged_base = self._work_dir / "base_input.glb"
        shutil.copy2(base_path, staged_base)
        self._base_glb_path = staged_base
        self._base_mesh = read_glb(staged_base)

        loaded_views = tuple(
            load_photo_view(
                iref,
                base_dir=self._spec_base_dir,
                target_size=self._render_size,
                sam2_backend=self._foundary_client,
            )
            for iref in spec.image_refs
        )
        if not loaded_views:
            raise OmniMorphExitError(
                "LiveForgeKitMcpExecutor requires at least one reference photograph.",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            )

        if spec.category == "axisymmetric_prop":
            # Calibrate revolve r_true(y) from the primary front/side photo and fit height-aligned camera poses
            primary_view = loaded_views[0]
            self._revolve_calib = calibrate_revolve_from_photo(primary_view)
            bmin, bmax = compute_mesh_bounds(self._base_mesh.positions)
            ctr = 0.5 * (bmin + bmax)
            mesh_h = max(float(bmax[1] - bmin[1]), 1e-4)
            fov_deg = 40.0
            tan_half = math.tan(math.radians(fov_deg * 0.5))
            view_yaws = {
                "front": 0.0,
                "three_quarter": 35.0,
                "side_70": 70.0,
                "profile_90": 90.0,
                "back": 180.0,
            }
            ax_views: list[LoadedPhotoView] = []
            mean_r_m = 0.25 * float((bmax[0] - bmin[0]) + (bmax[2] - bmin[2]))
            for v_idx, v in enumerate(loaded_views):
                rows_fg = np.flatnonzero(np.any(v.foreground_mask, axis=1))
                v_frac = (
                    float(rows_fg[-1] - rows_fg[0] + 1)
                    / max(float(v.foreground_mask.shape[0]), 1.0)
                    if rows_fg.size > 2
                    else 0.72
                )
                # Account for front-rim perspective offset and refine vertical span to <1px before Iter 1
                dist = (0.5 * mesh_h) / max(v_frac * tan_half, 1e-4) + 0.35 * mean_r_m
                yaw_d = view_yaws.get(v.view_hint, 0.0)
                target_span_px = (
                    float(rows_fg[-1] - rows_fg[0] + 1)
                    if rows_fg.size > 2
                    else float(self._render_size) * 0.72
                )
                pose = PinholeCameraPose(
                    yaw_deg=yaw_d,
                    pitch_deg=0.0,
                    roll_deg=0.0,
                    distance=float(dist),
                    fov_deg=fov_deg,
                    target_xyz=(float(ctr[0]), float(ctr[1]), float(ctr[2])),
                    view_name=f"{v.view_hint}_{v_idx}",
                )
                for _cal_it in range(2):
                    fr_cal = render_mesh_view(
                        self._base_mesh,
                        pose,
                        width=self._render_size,
                        height=self._render_size,
                    )
                    cal_rows = np.flatnonzero(np.any(fr_cal.silhouette, axis=1))
                    if cal_rows.size >= 4:
                        cur_span_px = float(cal_rows[-1] - cal_rows[0] + 1)
                        ratio_h = cur_span_px / max(target_span_px, 1.0)
                        if 0.65 <= ratio_h <= 1.55 and abs(ratio_h - 1.0) > 0.006:
                            dist *= ratio_h
                            pose = PinholeCameraPose(
                                yaw_deg=yaw_d,
                                pitch_deg=0.0,
                                roll_deg=0.0,
                                distance=float(dist),
                                fov_deg=fov_deg,
                                target_xyz=(float(ctr[0]), float(ctr[1]), float(ctr[2])),
                                view_name=f"{v.view_hint}_{v_idx}",
                            )
                fr_init = render_mesh_view(
                    self._base_mesh,
                    pose,
                    width=min(96, self._render_size),
                    height=min(96, self._render_size),
                )
                ax_views.append(
                    LoadedPhotoView(
                        image_uri=v.image_uri,
                        view_hint=v.view_hint,
                        rgb=v.rgb,
                        foreground_mask=v.foreground_mask,
                        contour_xy=v.contour_xy,
                        pose=pose,
                        registration_iou=round(
                            float(
                                silhouette_iou(
                                    fr_init.silhouette,
                                    v.foreground_mask
                                    if v.foreground_mask.shape == fr_init.silhouette.shape
                                    else np.asarray(
                                        __import__("PIL.Image", fromlist=["Image"])
                                        .fromarray(v.foreground_mask.astype(np.uint8) * 255)
                                        .resize(
                                            (fr_init.width, fr_init.height),
                                        )
                                    )
                                    > 127,
                                )
                            ),
                            4,
                        ),
                        registration_chamfer=0.0,
                    )
                )
            self._registered_views = tuple(ax_views)
        else:
            self._registered_views = register_multiview_cameras(
                self._base_mesh,
                loaded_views,
                render_size=48,
            )

        self._before_renders = tuple(
            render_mesh_view(
                self._base_mesh,
                v.pose
                if v.pose is not None
                else PinholeCameraPose(0.0, 0.0, 0.0, 1.0, 40.0, (0.0, 0.0, 0.0)),
                width=self._render_size,
                height=self._render_size,
            )
            for v in self._registered_views
        )

        mesh_id = f"morph_{spec.task_id}"
        client = self._ensure_client()
        client.call_tool(
            "forge_call_profile_tool",
            {
                "profile": "assets_export",
                "tool": "asset_import",
                "arguments": {
                    "source_path": str(staged_base),
                    "import_as": mesh_id,
                },
            },
        )
        self._imported_mesh_id = mesh_id
        return mesh_id

    def tx_open_group(
        self,
        group_label: str,
        freeze_contract: DualLevelFreezeContract,
    ) -> str:
        client = self._ensure_client()
        tx_id = f"tx_{group_label.replace(':', '_')}_{int(time.time() * 1000) % 100000}"
        client.call_tool(
            "tx_open_group",
            {
                "_txId": tx_id,
                "label": group_label,
                "atomic": True,
                "frozen_scope_paths": list(freeze_contract.path_locks),
                "vertex_mask_locks": dict(freeze_contract.vertex_mask_locks),
                "freeze_contract": {
                    "groupLabel": freeze_contract.group_label,
                    "pathLocks": list(freeze_contract.path_locks),
                    "vertexMaskLocks": dict(freeze_contract.vertex_mask_locks),
                    "maxFrozenVertexDispMm": freeze_contract.max_frozen_vertex_disp_mm,
                    "maxIterations": freeze_contract.max_iterations,
                    "maxWallClockSec": freeze_contract.max_wall_clock_sec,
                    "rollbackOnInvariantFail": freeze_contract.rollback_on_invariant_fail,
                },
            },
        )
        if self._last_exported_glb is not None and self._last_exported_glb.is_file():
            self._tx_snapshots[tx_id] = self._last_exported_glb
        elif self._base_glb_path is not None:
            self._tx_snapshots[tx_id] = self._base_glb_path
        return tx_id

    def execute_route_step(
        self,
        *,
        tx_group_id: str,
        route_id: MorphRouteId,
        iteration: int,
        pack: NormalizedTargetPack,
        spec: MorphTargetSpec,
        freeze_contract: DualLevelFreezeContract,
        prev_hotspots: tuple[SpatialDiffHotspot, ...],
    ) -> TxStepOutcome:
        from synapse.morph._mcp_live_route_step import _execute_live_route_step

        return _execute_live_route_step(
            self,
            tx_group_id=tx_group_id,
            route_id=route_id,
            iteration=iteration,
            pack=pack,
            spec=spec,
            freeze_contract=freeze_contract,
            prev_hotspots=prev_hotspots,
        )

    def tx_commit_group(
        self,
        tx_group_id: str,
        freeze_contract: DualLevelFreezeContract,
        outcome: TxStepOutcome,
    ) -> None:
        _ = (freeze_contract, outcome)
        client = self._ensure_client()
        client.call_tool("tx_commit_group", {"_txId": tx_group_id})
        if self._last_exported_glb is not None and self._last_exported_glb.is_file():
            if self._output_glb_path is not None:
                self._output_glb_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self._last_exported_glb, self._output_glb_path)
                self._committed_glb_path = self._output_glb_path
            else:
                self._committed_glb_path = self._last_exported_glb

    def tx_rollback_group(self, tx_group_id: str, reason: str) -> None:
        client = self._ensure_client()
        client.call_tool("tx_rollback_group", {"_txId": tx_group_id, "reason": reason})
        prev = self._tx_snapshots.get(tx_group_id)
        if prev is not None:
            self._last_exported_glb = prev
