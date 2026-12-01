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
    ) -> None:
        self._adapter = adapter
        self._gate_profile = gate_profile
        self._rasterizer_cache = rasterizer_cache
        self._log_images = bool(log_images)
        self._log_histograms = bool(log_histograms)
        self._media_max_dim = max(1, int(media_max_dim))
        self._max_keyframe_images = max(1, int(max_keyframe_images))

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
                elif (
                    report.gate_verdict is not None
                    and not report.gate_verdict.passed
                ):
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
            scenario.tier in ("T2", "T3")
            or getattr(scenario.tier, "value", "") in ("T2", "T3")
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
                _compute_vertex_normals(curr_verts, mesh.faces)
                if has_motion
                else mesh.normals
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

        # --- Phase 3: Prepare & Generate via adapter -------------------
        t0 = time.perf_counter()
        config_extra: dict[str, Any] = dict(scenario.conditions)
        if scenario.expected is not None:
            config_extra["expected"] = scenario.expected.to_dict()

        config = VideoGenerationConfig(
            seed=seed,
            width=width,
            height=height,
            num_frames=actual_num_frames,
            fps=scenario.camera_params.get("fps", 24.0),
            guidance_scale=float(scenario.conditions.get("guidance_scale", 7.5)),
            num_inference_steps=int(scenario.conditions.get("num_inference_steps", 50)),
            extra=config_extra,
        )

        payload = self._adapter.prepare_conditions(fgpp_sequence, config)
        video_result = self._adapter.generate(payload, config)
        report.timings["generate_ms"] = _elapsed_ms(t0)

        report.num_frames = video_result.frames_srgb_u8.shape[0]
        if video_result.frames_srgb_u8.ndim >= 3:
            report.resolution = (
                video_result.frames_srgb_u8.shape[2],
                video_result.frames_srgb_u8.shape[1],
            )

        # --- Phase 4: Compute metrics ----------------------------------
        t0 = time.perf_counter()
        metrics = _compute_metrics(fgpp_frames, video_result, mesh=mesh, tier=scenario.tier)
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

            # Constrain required_keys to the modality and tier evaluated
            applicable_keys = {
                "temporal_warp_error",
                "flicker_score",
                "silhouette_iou",
            }
            if "depth_rmse_m" in metrics:
                applicable_keys.add("depth_rmse_m")
            if "normal_angular_error_deg" in metrics:
                applicable_keys.add("normal_angular_error_deg")
            if "border_ring_ciede2000" in metrics:
                applicable_keys.add("border_ring_ciede2000")
            if "light_dir_error_deg" in metrics:
                applicable_keys.add("light_dir_error_deg")
            if "psnr_db" in metrics:
                applicable_keys.add("psnr_db")
            if "ssim" in metrics:
                applicable_keys.add("ssim")
            if "ciede2000" in metrics:
                applicable_keys.add("ciede2000")
            if "lpips" in metrics:
                applicable_keys.add("lpips")
            if "watertight_pct" in metrics:
                applicable_keys.update({"watertight_pct", "non_manifold_edges"})

            tier_str = (
                scenario.tier.value if hasattr(scenario.tier, "value") else str(scenario.tier)
            )
            if tier_str in ("T1", "T2", "T3") and "foot_sliding_cm" in metrics:
                applicable_keys.update({"foot_sliding_cm", "bone_length_drift_pct"})

            # Include any keys explicitly specified in scenario.expected,
            # resolving aliases so e.g. "style_color_de" also adds
            # "border_ring_ciede2000" and vice versa.
            if scenario.expected:
                for exp_key in scenario.expected.to_dict().keys():
                    applicable_keys.add(exp_key)
                    # Forward alias: alias -> canonical
                    if exp_key in METRIC_ALIASES:
                        applicable_keys.add(METRIC_ALIASES[exp_key])
                    # Reverse alias: canonical -> alias
                    for alias, canonical in METRIC_ALIASES.items():
                        if canonical == exp_key:
                            applicable_keys.add(alias)

            required_keys = [k for k in profile_keys if k in applicable_keys]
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
                safe_log_scalar(
                    "bench/summary/pass_rate", float(n_pass) / max(len(reports), 1)
                )
                for pillar, score in sorted(compute_pillar_scores(reports).items()):
                    safe_log_scalar(f"bench/pillar/{pillar}", float(score))
                if n_fail > 0:
                    all_stage.set_fail("one_or_more_scenarios_failed")
                else:
                    all_stage.set_pass()

        return reports

