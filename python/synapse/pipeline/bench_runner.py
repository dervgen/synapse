"""BenchPipelineRunner — end-to-end benchmark evaluation orchestrator.

Provides :class:`BenchPipelineRunner` for running Synapse-Bench scenarios
through a :class:`~synapse.adapters.base.VideoModelAdapter`, computing
fidelity metrics, and evaluating quality gates.

Also exposes :func:`evaluate_bundle` for offline evaluation of a
pre-rendered ``InspectionBundle`` directory.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError
from synapse.observability import get_probe, traceboard_stage
from synapse.pipeline._bench_bundle_eval import (
    _compute_metrics as _compute_metrics,
)
from synapse.pipeline._bench_bundle_eval import (
    _elapsed_ms as _elapsed_ms,
)
from synapse.pipeline._bench_bundle_eval import (
    _load_array_dir as _load_array_dir,
)
from synapse.pipeline._bench_bundle_eval import (
    _try_load_exr_sequence as _try_load_exr_sequence,
)
from synapse.pipeline._bench_bundle_eval import (
    _try_load_npy as _try_load_npy,
)
from synapse.pipeline._bench_bundle_eval import (
    evaluate_bundle as evaluate_bundle,
)
from synapse.pipeline._bench_raster_helpers import (
    _build_rasterizer_kwargs as _build_rasterizer_kwargs,
)
from synapse.pipeline._bench_raster_helpers import (
    _build_scene_mesh as _build_scene_mesh,
)
from synapse.pipeline._bench_raster_helpers import (
    _compute_vertex_normals as _compute_vertex_normals,
)
from synapse.pipeline._bench_raster_helpers import (
    _deform_vertices as _deform_vertices,
)

__all__ = [
    "BenchPipelineRunner",
    "ScenarioRunReport",
    "evaluate_bundle",
]

logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Report data class
# -------------------------------------------------------------------


@dataclass
class ScenarioRunReport:
    """Result report from running a single benchmark scenario.

    Attributes:
        scenario_name: Identifier of the evaluated scenario.
        adapter_id: Identifier of the adapter that produced the output.
        metrics: All measured metric values (up to 16 metrics).
        gate_verdict: Quality gate evaluation result, if a gate profile
            was specified.
        timings: Per-phase wall-clock timing in milliseconds.
        num_frames: Number of frames in the generated video.
        resolution: ``(width, height)`` of the output frames.
        seed: RNG seed used for the run.
        error: ``None`` if successful; error message string on failure.
    """

    scenario_name: str
    adapter_id: str
    metrics: dict[str, float] = field(default_factory=dict)
    gate_verdict: Any | None = None  # GateVerdict | None
    timings: dict[str, float] = field(default_factory=dict)
    num_frames: int = 0
    resolution: tuple[int, int] = (0, 0)
    seed: int = 42
    error: str | None = None
    external_dataset_meta: dict[str, Any] = field(default_factory=dict)
    condition_hooks: dict[str, dict[str, Any]] = field(default_factory=dict)
    required_keys: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the report to a JSON-friendly dict."""
        metrics_dict: dict[str, Any] = dict(self.metrics)
        if "depth_rmse_m" not in metrics_dict:
            metrics_dict["depth_rmse_m"] = "N/A (not_produced)"
        if "normal_angular_error_deg" not in metrics_dict:
            metrics_dict["normal_angular_error_deg"] = "N/A (not_produced)"

        d: dict[str, Any] = {
            "scenario_name": self.scenario_name,
            "adapter_id": self.adapter_id,
            "metrics": metrics_dict,
            "timings": self.timings,
            "num_frames": self.num_frames,
            "resolution": list(self.resolution),
            "seed": self.seed,
            "error": self.error,
        }
        if self.external_dataset_meta:
            d["external_dataset_meta"] = dict(self.external_dataset_meta)
        if self.condition_hooks:
            d["condition_hooks"] = {k: dict(v) for k, v in self.condition_hooks.items()}
        if self.required_keys:
            d["required_keys"] = list(self.required_keys)
        if self.gate_verdict is not None:
            d["gate_verdict"] = {
                "passed": self.gate_verdict.passed,
                "profile": self.gate_verdict.profile,
                "violations": [
                    {
                        "metric_name": v.metric_name,
                        "measured": v.measured,
                        "threshold": v.threshold,
                        "direction": v.direction,
                    }
                    for v in self.gate_verdict.violations
                ],
            }
        return d


# -------------------------------------------------------------------
# BenchPipelineRunner
# -------------------------------------------------------------------


class BenchPipelineRunner:
    """End-to-end benchmark pipeline runner.

    Orchestrates the full evaluation loop:
    scenario load -> FGPP rasterisation -> adapter generation ->
    metric computation -> quality gate evaluation.

    Parameters
    ----------
    adapter:
        A ``VideoModelAdapter`` instance to generate video from.
    gate_profile:
        Optional quality gate profile name.  When set, the runner
        evaluates measured metrics against the profile thresholds.
    """

    def __init__(
        self,
        adapter: Any,  # VideoModelAdapter
        gate_profile: str | None = None,
        rasterizer_cache: dict[str, Any] | None = None,
        *,
        log_images: bool = False,
        log_histograms: bool = False,
        media_max_dim: int = 512,
        max_keyframe_images: int = 2,
        strict_neural_features: bool = False,
        vace_adapter: Any | None = None,
        sam2_backend: Any | None = None,
        inverse_backend: Any | None = None,
        route_vace: bool = False,
    ) -> None:
        self._adapter = adapter
        self._gate_profile = gate_profile
        self._rasterizer_cache = rasterizer_cache
        self._log_images = bool(log_images)
        self._log_histograms = bool(log_histograms)
        self._media_max_dim = max(1, int(media_max_dim))
        self._max_keyframe_images = max(1, int(max_keyframe_images))
        self._strict_neural_features = bool(strict_neural_features)
        self._vace_adapter = vace_adapter
        self._sam2_backend = sam2_backend
        self._inverse_backend = inverse_backend
        self._route_vace = bool(route_vace)

    # ── single scenario ──────────────────────────────────────────────

    def run_scenario(
        self,
        scenario_name: str,
        seed: int = 42,
        resolution: tuple[int, int] = (512, 512),
        num_frames: int | None = None,
    ) -> ScenarioRunReport:
        """Run a single benchmark scenario end-to-end.

        Parameters
        ----------
        scenario_name:
            Scenario identifier (must match a built-in scenario ID).
        seed:
            RNG seed for reproducible generation.
        resolution:
            ``(width, height)`` of the rendered / generated frames.
        num_frames:
            Optional frame count override. When omitted, uses scenario default.

        Returns
        -------
        ScenarioRunReport
            Populated report with metrics, timings, and optional gate
            verdict.
        """
        report = ScenarioRunReport(
            scenario_name=scenario_name,
            adapter_id=self._adapter.adapter_id,
            seed=seed,
            resolution=resolution,
        )

        t_total_start = time.perf_counter()
        with traceboard_stage(
            f"bench/{scenario_name}",
            adapter=self._adapter.adapter_id,
            seed=str(seed),
            resolution=f"{resolution[0]}x{resolution[1]}",
        ) as stage:
            try:
                report = self._run_scenario_inner(
                    scenario_name,
                    seed,
                    resolution,
                    report,
                    t_total_start,
                    num_frames=num_frames,
                )
            except Exception as exc:
                logger.warning("Benchmark scenario '%s' failed: %s", scenario_name, exc)
                report.error = str(exc)
                report.timings["total_ms"] = _elapsed_ms(t_total_start)

            # Log metrics and timings to Traceboard (finite values only)
            import math

            from synapse.observability import safe_log_scalar, safe_log_text

            probe = get_probe()
            if probe is not None and probe.active:
                prefix = f"bench/scenario/{scenario_name}"
                passed = report.error is None and (
                    report.gate_verdict is None or report.gate_verdict.passed
                )
                safe_log_scalar(f"{prefix}/passed", 1.0 if passed else 0.0)
                for k, v in report.metrics.items():
                    if math.isfinite(float(v)):
                        safe_log_scalar(f"{prefix}/metrics/{k}", float(v))
                for k, v in report.timings.items():
                    if math.isfinite(float(v)):
                        safe_log_scalar(f"{prefix}/timing/{k}", float(v))
                if report.num_frames > 0:
                    safe_log_scalar(
                        f"{prefix}/num_frames",
                        float(report.num_frames),
                    )
                if report.error is not None:
                    safe_log_text(f"{prefix}/error", report.error)

            # Set stage verdict
            if stage is not None:
                if report.error is not None:
                    stage.set_fail(report.error)
                elif report.gate_verdict is not None and not report.gate_verdict.passed:
                    stage.set_fail("gate_failed")
                else:
                    stage.set_pass()

        return report

    def _run_scenario_inner(
        self,
        scenario_name: str,
        seed: int,
        resolution: tuple[int, int],
        report: ScenarioRunReport,
        t_total_start: float,
        num_frames: int | None = None,
    ) -> ScenarioRunReport:
        """Core logic extracted for cleaner error handling."""
        from synapse.adapters.base import VideoGenerationConfig
        from synapse.bench.model_loader import load_mesh
        from synapse.bench.scenario import load_scenario
        from synapse.fgpp.frame import FGPPFrame, FGPPSequence
        from synapse.render_core.camera import generate_cameras
        from synapse.render_core.rasterizer import SoftwareRasterizer

        width, height = resolution

        # --- Phase 1: Load scenario ------------------------------------
        t0 = time.perf_counter()
        scenario = load_scenario(scenario_name)
        report.timings["scenario_load_ms"] = _elapsed_ms(t0)

        # --- Phase 2: Generate FGPP conditions -------------------------
        t0 = time.perf_counter()

        actual_num_frames = (
            num_frames if num_frames is not None else scenario.camera_params.get("num_frames", 97)
        )
        cameras = generate_cameras(
            scenario,
            num_frames=actual_num_frames,
            width=width,
            height=height,
        )

        from synapse.bench.registry import AssetRegistry, filter_stage0_quality

        registry = AssetRegistry()

        def _load_asset_mesh(asset_obj: Any) -> Any:
            if not isinstance(asset_obj, str):
                ap, meta = registry.resolve_with_metadata(asset_obj)
                report.external_dataset_meta = meta
                loaded = load_mesh(str(ap), normalize=True)
                ok_s0, reasons = filter_stage0_quality(loaded.vertices, loaded.faces)
                report.external_dataset_meta["stage0_passed"] = ok_s0
                if reasons:
                    report.external_dataset_meta["stage0_reasons"] = reasons
                return loaded
            try:
                ap = registry.resolve(asset_obj)
                return load_mesh(str(ap), normalize=True)
            except (AssetNotFoundError, KeyError, OSError, ValueError) as exc:
                logger.debug(
                    "AssetRegistry miss for '%s' (%s); loading directly as mesh path.",
                    asset_obj,
                    exc,
                )
                return load_mesh(asset_obj, normalize=True)

        mesh = _load_asset_mesh(scenario.asset)
        mesh, entity_slices = _build_scene_mesh(scenario, mesh, _load_asset_mesh)

        # Drive physical rasterizer params from scenario.conditions (T1/T4 lighting)
        rasterizer_kwargs = _build_rasterizer_kwargs(scenario.conditions, width, height)
        multi_light_count = int(scenario.conditions.get("light_directions", 0) or 0)

        def _get_rasterizer(kwargs: dict[str, Any]) -> Any:
            ambient_val = kwargs.get("ambient", 0.1)
            light_dir_val = tuple(kwargs.get("light_dir", (0.0, 1.0, 0.0)))
            light_col_val = tuple(kwargs.get("light_color", (1.0, 1.0, 1.0)))
            ckey = f"{width}x{height}_a{ambient_val}_ld{light_dir_val}_lc{light_col_val}"
            if self._rasterizer_cache is not None and ckey in self._rasterizer_cache:
                return self._rasterizer_cache[ckey]
            rast = SoftwareRasterizer(**kwargs)
            if self._rasterizer_cache is not None:
                self._rasterizer_cache[ckey] = rast
            return rast

        base_rasterizer = _get_rasterizer(rasterizer_kwargs)
        fps = float(scenario.camera_params.get("fps", 24.0))
        has_motion = bool(scenario.conditions.get("animation")) or (
            scenario.tier in ("T2", "T3") or getattr(scenario.tier, "value", "") in ("T2", "T3")
        )

        fgpp_frames: list[FGPPFrame] = []
        prev_verts: np.ndarray | None = None
        for i, cam in enumerate(cameras):
            curr_verts = _deform_vertices(
                mesh.vertices,
                i,
                len(cameras),
                scenario.tier,
                conditions=scenario.conditions,
                fps=fps,
                entity_slices=entity_slices,
            )
            curr_normals = (
                _compute_vertex_normals(curr_verts, mesh.faces) if has_motion else mesh.normals
            )
            if multi_light_count > 1:
                az = 2.0 * np.pi * (i % multi_light_count) / float(multi_light_count)
                frame_kwargs = dict(rasterizer_kwargs)
                frame_kwargs["light_dir"] = np.array(
                    [np.cos(0.6) * np.sin(az), np.sin(0.6), np.cos(0.6) * np.cos(az)],
                    dtype=np.float64,
                )
                frame_rasterizer = _get_rasterizer(frame_kwargs)
            else:
                frame_rasterizer = base_rasterizer

            frame = frame_rasterizer.render(
                vertices=curr_verts,
                faces=mesh.faces,
                normals=curr_normals,
                camera=cam,
                base_color=mesh.base_color,
                entity_name=scenario.asset.id,
                prev_camera=cameras[i - 1] if i > 0 else None,
                prev_vertices=prev_verts,
            )
            prev_verts = curr_verts
            fgpp_frames.append(frame)

        fgpp_sequence = FGPPSequence(
            frames=fgpp_frames,
            fps=scenario.camera_params.get("fps", 24),
            scene_id=scenario.id,
        )
        report.timings["fgpp_load_ms"] = _elapsed_ms(t0)

        # --- Phase 3: Wire scenario conditions & Generate via adapter --
        t0 = time.perf_counter()
        config_extra: dict[str, Any] = dict(scenario.conditions)
        if scenario.expected is not None:
            config_extra["expected"] = scenario.expected.to_dict()

        active_adapter = self._adapter
        conditions = scenario.conditions or {}

        # Condition Hook 1: vace_mode (r2v / v2v / mv2v)
        vace_mode_raw = conditions.get("vace_mode")
        if vace_mode_raw is not None:
            from synapse.adapters.vace import (
                ConditionMode,
                MockVaceBackend,
                VaceAdapter,
                VaceTaskMode,
            )
            from synapse.errors import ContractValidationError

            try:
                vace_task_mode = VaceTaskMode(str(vace_mode_raw).strip().lower())
            except ValueError as exc:
                raise ContractValidationError(
                    f"Unknown scenario vace_mode: {vace_mode_raw!r}",
                    agent_fix_hint="Use one of: 'r2v', 'v2v', 'mv2v'.",
                ) from exc

            cond_mode_raw = str(conditions.get("condition_mode", "vcu_unified")).strip().lower()
            try:
                vace_cond_mode = ConditionMode(cond_mode_raw)
            except ValueError as exc:
                raise ContractValidationError(
                    f"Unknown scenario condition_mode: {cond_mode_raw!r}",
                    agent_fix_hint="Use one of: 'vcu_unified', 'fgpp_7ch'.",
                ) from exc

            config_extra["vace_mode"] = vace_task_mode.value
            config_extra["task_mode"] = vace_task_mode.value
            config_extra["condition_mode"] = vace_cond_mode.value

            if self._vace_adapter is not None:
                active_adapter = self._vace_adapter
            elif self._route_vace and not isinstance(self._adapter, VaceAdapter):
                active_adapter = VaceAdapter(
                    backend=MockVaceBackend(),
                    task_mode=vace_task_mode,
                    condition_mode=vace_cond_mode,
                )

            report.condition_hooks["vace_mode"] = {
                "active": True,
                "vace_mode": vace_task_mode.value,
                "condition_mode": vace_cond_mode.value,
                "routed_adapter": active_adapter.adapter_id,
                "adapter_is_vace": isinstance(active_adapter, VaceAdapter),
            }

        # Condition Hook 2 (pre-gen): spatial_memory
        spatial_mem_requested = bool(
            conditions.get("spatial_memory") or conditions.get("enable_spatial_memory")
        )
        if spatial_mem_requested:
            config_extra["spatial_memory"] = True
            config_extra["enable_spatial_memory"] = True

        config = VideoGenerationConfig(
            seed=seed,
            width=width,
            height=height,
            num_frames=actual_num_frames,
            fps=scenario.camera_params.get("fps", 24.0),
            guidance_scale=float(conditions.get("guidance_scale", 7.5)),
            num_inference_steps=int(conditions.get("num_inference_steps", 50)),
            extra=config_extra,
        )

        payload = active_adapter.prepare_conditions(fgpp_sequence, config)
        video_result = active_adapter.generate(payload, config)
        report.timings["generate_ms"] = _elapsed_ms(t0)

        report.num_frames = video_result.frames_srgb_u8.shape[0]
        if video_result.frames_srgb_u8.ndim >= 3:
            report.resolution = (
                video_result.frames_srgb_u8.shape[2],
                video_result.frames_srgb_u8.shape[1],
            )

        # --- Phase 4: Compute metrics & execute post-gen condition hooks
        t0 = time.perf_counter()
        metrics = _compute_metrics(
            fgpp_frames,
            video_result,
            mesh=mesh,
            tier=scenario.tier,
            strict_neural_features=self._strict_neural_features,
        )

        # Post-gen Condition Hook 2: spatial_memory consistency verification
        if spatial_mem_requested:
            frames_f = video_result.frames_srgb_u8.astype(np.float32) / 255.0
            endpoint_l1 = (
                float(np.mean(np.abs(frames_f[-1] - frames_f[0])))
                if frames_f.shape[0] >= 2
                else 0.0
            )
            target_frames = int(scenario.camera_params.get("num_frames", actual_num_frames))
            res_meta = video_result.metadata if isinstance(video_result.metadata, dict) else {}
            report.condition_hooks["spatial_memory"] = {
                "active": True,
                "requested": True,
                "num_frames_evaluated": int(report.num_frames),
                "target_num_frames": target_frames,
                "full_horizon_201f": bool(report.num_frames >= 201),
                "endpoint_mean_l1_drift": endpoint_l1,
                "adapter_metadata_windows": res_meta.get("num_windows"),
                "consistency_checked": True,
            }

        # Post-gen Condition Hook 3: sam2_vos foreground mask & cut re-anchoring
        if conditions.get("sam2_vos"):
            from synapse.bridge.sam2_transport import FoundarySAM2Backend, MockSAM2Backend

            sam2_backend = self._sam2_backend
            if sam2_backend is None:
                foundary_url = conditions.get("foundary_url")
                if foundary_url:
                    sam2_backend = FoundarySAM2Backend(foundary_url=str(foundary_url))
                else:
                    sam2_backend = MockSAM2Backend()

            sam2_res = sam2_backend.segment_video(video_result.frames_srgb_u8)
            frame_results = getattr(sam2_res, "frames", [])
            nonzero_frames = 0
            fg_ratios: list[float] = []
            for f_res in frame_results:
                insts = getattr(f_res, "instances", [])
                frame_fg = False
                best_ratio = 0.0
                for inst in insts:
                    m = np.asarray(inst.mask, dtype=bool)
                    ratio = float(np.mean(m)) if m.size > 0 else 0.0
                    if ratio > 0.0:
                        frame_fg = True
                        best_ratio = max(best_ratio, ratio)
                if frame_fg:
                    nonzero_frames += 1
                fg_ratios.append(best_ratio)

            scene_cuts = [int(c) for c in (conditions.get("scene_cuts") or [])]
            active_cuts = [c for c in scene_cuts if 0 <= c < len(frame_results)]
            cut_reanchor_ok = all(
                any(
                    np.any(np.asarray(inst.mask, dtype=bool)) for inst in frame_results[c].instances
                )
                for c in active_cuts
            )
            report.condition_hooks["sam2_vos"] = {
                "active": True,
                "backend": type(sam2_backend).__name__,
                "cryptomatte_available": bool(conditions.get("cryptomatte_available", True)),
                "flf2v_cut_anchor": bool(conditions.get("flf2v_cut_anchor", False)),
                "num_frames_tracked": len(frame_results),
                "nonzero_mask_frames": nonzero_frames,
                "all_frames_nonempty": bool(
                    len(frame_results) > 0 and nonzero_frames == len(frame_results)
                ),
                "mean_fg_ratio": float(np.mean(fg_ratios)) if fg_ratios else 0.0,
                "scene_cuts": scene_cuts,
                "active_scene_cuts": active_cuts,
                "cut_reanchor_verified": cut_reanchor_ok,
            }

        # Post-gen Condition Hook 4: inverse_backend (diffusion_renderer / dual_track)
        inv_mode_raw = conditions.get("inverse_backend")
        if inv_mode_raw is not None:
            from synapse.bridge.diffusion_renderer import (
                FoundaryDiffusionRendererBackend,
                MockDiffusionRendererBackend,
            )
            from synapse.errors import ContractValidationError
            from synapse.metrics.roundtrip import albedo_delta_e00

            inv_mode = str(inv_mode_raw).strip().lower()
            if inv_mode not in ("diffusion_renderer", "dual_track", "classical"):
                raise ContractValidationError(
                    f"Unknown scenario inverse_backend: {inv_mode_raw!r}",
                    agent_fix_hint="Use one of: 'diffusion_renderer', 'dual_track', 'classical'.",
                )

            inv_backend = self._inverse_backend
            if inv_backend is None:
                foundary_url = conditions.get("foundary_url")
                if foundary_url:
                    inv_backend = FoundaryDiffusionRendererBackend(foundary_url=str(foundary_url))
                else:
                    inv_backend = MockDiffusionRendererBackend()

            gbuffer = inv_backend.inverse_render(video_result.frames_srgb_u8)
            inv_albedo = np.asarray(gbuffer.albedo, dtype=np.float32)
            inv_alb_errors: list[float] = []
            n_alb_check = min(len(fgpp_frames), int(inv_albedo.shape[0]))
            for fi in range(n_alb_check):
                gt_bc = getattr(fgpp_frames[fi], "base_color", None)
                if gt_bc is None:
                    continue
                gt_bc_arr = np.asarray(gt_bc, dtype=np.float32)
                if inv_albedo[fi].shape == gt_bc_arr.shape:
                    cid_i = fgpp_frames[fi].cryptomatte_id
                    fg_m: np.ndarray | None = (
                        np.asarray(cid_i > 0, dtype=bool)
                        if cid_i is not None and bool(np.any(cid_i > 0))
                        else None
                    )
                    inv_alb_errors.append(
                        float(
                            albedo_delta_e00(
                                inv_albedo[fi],
                                gt_bc_arr,
                                mask=fg_m,
                                input_space="linear",
                            )
                        )
                    )
            inv_albedo_de = float(np.mean(inv_alb_errors)) if inv_alb_errors else None
            if inv_albedo_de is not None and "albedo_delta_e00" not in metrics:
                metrics["albedo_delta_e00"] = inv_albedo_de

            dual_track_delta: float | None = None
            if inv_mode == "dual_track" and n_alb_check > 0:
                # Compare neural inverse albedo against classical linear sRGB estimate
                classical_albedo = np.clip(
                    video_result.frames_srgb_u8[:n_alb_check].astype(np.float32) / 255.0,
                    0.0,
                    1.0,
                )
                dual_deltas = [
                    float(
                        albedo_delta_e00(inv_albedo[fi], classical_albedo[fi], input_space="linear")
                    )
                    for fi in range(n_alb_check)
                    if inv_albedo[fi].shape == classical_albedo[fi].shape
                ]
                dual_track_delta = float(np.mean(dual_deltas)) if dual_deltas else 0.0

            report.condition_hooks["inverse_backend"] = {
                "active": True,
                "requested_backend": inv_mode,
                "backend_class": type(inv_backend).__name__,
                "dual_track": inv_mode == "dual_track",
                "dual_track_agreement_de00": dual_track_delta,
                "gbuffer_albedo_shape": list(inv_albedo.shape),
                "albedo_delta_e00": inv_albedo_de,
            }

        report.metrics = metrics
        report.timings["metrics_ms"] = _elapsed_ms(t0)

        # Optional rich-media telemetry (bounded keyframe images & depth residual histograms)
        if self._log_images or self._log_histograms:
            self._log_rich_media(scenario_name, fgpp_frames, video_result)

        # --- Phase 5: Gate evaluation ----------------------------------
        if self._gate_profile is not None:
            from typing import cast

            from synapse.metrics.profiles import (
                _PROFILES,
                METRIC_ALIASES,
                GateProfileName,
                _normalize_profile_name,
                evaluate_gate,
            )

            norm_prof = _normalize_profile_name(cast(GateProfileName, self._gate_profile))
            profile_keys = set(_PROFILES[norm_prof].keys())

            # Constrain profile-derived required_keys to evaluated modalities,
            # while NEVER dropping any metric explicitly declared in scenario.expected.
            applicable_keys = {
                "temporal_warp_error",
                "flicker_score",
                "silhouette_iou",
            }
            for metric_key in (
                "depth_rmse_m",
                "scale_invariant_depth_error",
                "normal_angular_error_deg",
                "flow_endpoint_error_px",
                "border_ring_ciede2000",
                "light_dir_error_deg",
                "albedo_delta_e00",
                "psnr_db",
                "ssim",
                "ciede2000",
                "lpips",
                "dino_cosine_sim",
                "lpips_vgg",
                "fvd",
                "chamfer_mm",
                "f_score_1mm",
                "f_score_5mm",
                "uv_area_distortion_ratio",
                "volume_breathing_pct",
            ):
                if metric_key in metrics:
                    applicable_keys.add(metric_key)
            if "watertight_pct" in metrics or "is_watertight" in metrics:
                applicable_keys.update({"watertight_pct", "non_manifold_edges"})

            tier_str = (
                scenario.tier.value if hasattr(scenario.tier, "value") else str(scenario.tier)
            )
            if tier_str in ("T1", "T2", "T3") and (
                "foot_sliding_cm" in metrics or "bone_length_drift_pct" in metrics
            ):
                applicable_keys.update({"foot_sliding_cm", "bone_length_drift_pct"})

            required_set: set[str] = {k for k in profile_keys if k in applicable_keys}

            # Always enforce ALL keys explicitly declared in scenario.expected
            # (including dino_cosine_sim, lpips_vgg, psnr_db, ssim, chamfer_mm, etc.).
            if scenario.expected:
                for exp_key in scenario.expected.to_dict():
                    canonical = METRIC_ALIASES.get(exp_key, exp_key)
                    required_set.add(canonical if canonical in profile_keys else exp_key)

            required_keys = sorted(required_set)
            report.required_keys = list(required_keys)
            scenario_overrides = scenario.expected.to_dict() if scenario.expected else None
            report.gate_verdict = evaluate_gate(
                measured=metrics,
                profile=norm_prof,
                required_keys=required_keys,
                scenario_overrides=scenario_overrides,
            )

        report.timings["total_ms"] = _elapsed_ms(t_total_start)
        return report

    def _log_rich_media(
        self,
        scenario_name: str,
        fgpp_frames: list[Any],
        video_result: Any,
    ) -> None:
        """Emit bounded-resolution keyframes and depth residual histograms when active."""
        from synapse.observability import safe_log_histogram, safe_log_image

        probe = get_probe()
        if probe is None or not probe.active:
            return

        if self._log_images:
            frames_u8 = np.asarray(video_result.frames_srgb_u8)
            n_frames = int(frames_u8.shape[0]) if frames_u8.ndim >= 3 else 0
            if n_frames > 0:
                if self._max_keyframe_images == 1 or n_frames == 1:
                    indices = [0]
                else:
                    raw_idxs = np.linspace(
                        0, n_frames - 1, num=min(self._max_keyframe_images, n_frames), dtype=int
                    )
                    indices = sorted({int(x) for x in raw_idxs})
                for idx in indices:
                    safe_log_image(
                        f"bench/scenario/{scenario_name}/keyframe",
                        frames_u8[idx],
                        max_dim=self._media_max_dim,
                        step=idx,
                    )

        if self._log_histograms:
            pred_depth_seq = getattr(video_result, "depth", None)
            if pred_depth_seq is None and isinstance(video_result.metadata, dict):
                pred_depth_seq = video_result.metadata.get("depth")
            if pred_depth_seq is not None:
                residuals: list[np.ndarray] = []
                n_check = min(len(fgpp_frames), len(pred_depth_seq))
                for i in range(n_check):
                    gt_d = getattr(fgpp_frames[i], "depth", None)
                    if gt_d is None:
                        continue
                    gt_arr = np.asarray(gt_d, dtype=np.float32)
                    pred_arr = np.asarray(pred_depth_seq[i], dtype=np.float32)
                    if gt_arr.shape != pred_arr.shape:
                        continue
                    valid = (gt_arr > 0) & np.isfinite(gt_arr) & np.isfinite(pred_arr)
                    if getattr(fgpp_frames[i], "cryptomatte_id", None) is not None:
                        valid = valid & (fgpp_frames[i].cryptomatte_id > 0)
                    if np.any(valid):
                        residuals.append(np.abs(pred_arr[valid] - gt_arr[valid]))
                if residuals:
                    merged = np.concatenate(residuals)
                    counts, edges = np.histogram(merged, bins=16)
                    safe_log_histogram(
                        f"bench/scenario/{scenario_name}/depth_residual_hist",
                        edges.astype(np.float64),
                        counts.astype(np.float64),
                        step=0,
                    )

    # ── run all scenarios ─────────────────────────────────────────────

    def run_all(
        self,
        scenarios: list[str] | None = None,
        seed: int = 42,
        resolution: tuple[int, int] = (512, 512),
        num_frames: int | None = None,
    ) -> list[ScenarioRunReport]:
        """Run multiple (or all) benchmark scenarios.

        Parameters
        ----------
        scenarios:
            List of scenario IDs.  ``None`` runs all available.
        seed:
            RNG seed forwarded to each scenario run.
        resolution:
            ``(width, height)`` for rendering and generation.
        num_frames:
            Optional frame count override for each scenario run.

        Returns
        -------
        list[ScenarioRunReport]
            One report per scenario.  Errors are captured in the
            report's ``error`` field; iteration continues on failure.
        """
        if scenarios is None:
            from synapse.bench.scenario import list_scenarios

            all_scenarios = list_scenarios()
            scenarios = [s.id for s in all_scenarios]

        reports: list[ScenarioRunReport] = []
        with traceboard_stage(
            "bench/run_all",
            count=str(len(scenarios)),
        ) as all_stage:
            for name in scenarios:
                report = self.run_scenario(
                    scenario_name=name,
                    seed=seed,
                    resolution=resolution,
                    num_frames=num_frames,
                )
                reports.append(report)
            if all_stage is not None:
                from synapse.bench.report import compute_pillar_scores
                from synapse.observability import safe_log_scalar

                n_pass = sum(
                    1
                    for r in reports
                    if r.error is None and (r.gate_verdict is None or r.gate_verdict.passed)
                )
                n_fail = len(reports) - n_pass
                safe_log_scalar("bench/summary/total_scenarios", float(len(reports)))
                safe_log_scalar("bench/summary/passed", float(n_pass))
                safe_log_scalar("bench/summary/failed", float(n_fail))
                safe_log_scalar("bench/summary/pass_rate", float(n_pass) / max(len(reports), 1))
                for pillar, score in sorted(compute_pillar_scores(reports).items()):
                    safe_log_scalar(f"bench/pillar/{pillar}", float(score))
                if n_fail > 0:
                    all_stage.set_fail("one_or_more_scenarios_failed")
                else:
                    all_stage.set_pass()

        return reports
