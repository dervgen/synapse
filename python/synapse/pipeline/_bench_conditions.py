"""Scenario condition hooks, gate key resolution & telemetry helpers for BenchPipelineRunner."""

from __future__ import annotations

from typing import Any, cast

import numpy as np


def _apply_pre_gen_conditions(
    conditions: dict[str, Any],
    config_extra: dict[str, Any],
    base_adapter: Any,
    report: Any,
    *,
    vace_adapter: Any | None = None,
    route_vace: bool = False,
) -> tuple[Any, bool]:
    """Wire pre-generation scenario condition hooks (``vace_mode``, ``spatial_memory``).

    Returns ``(active_adapter, spatial_mem_requested)``.
    """
    active_adapter = base_adapter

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

        if vace_adapter is not None:
            active_adapter = vace_adapter
        elif route_vace and not isinstance(base_adapter, VaceAdapter):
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

    return active_adapter, spatial_mem_requested


def _apply_post_gen_conditions(
    *,
    conditions: dict[str, Any],
    scenario: Any,
    fgpp_frames: list[Any],
    video_result: Any,
    metrics: dict[str, float],
    report: Any,
    actual_num_frames: int,
    spatial_mem_requested: bool,
    sam2_backend: Any | None = None,
    inverse_backend: Any | None = None,
) -> None:
    """Execute post-generation condition hooks (``spatial_memory``, ``sam2_vos``, ``inverse_backend``)."""
    # Post-gen Condition Hook 2: spatial_memory consistency verification
    if spatial_mem_requested:
        frames_f = video_result.frames_srgb_u8.astype(np.float32) / 255.0
        endpoint_l1 = (
            float(np.mean(np.abs(frames_f[-1] - frames_f[0]))) if frames_f.shape[0] >= 2 else 0.0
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

        active_sam2 = sam2_backend
        if active_sam2 is None:
            foundary_url = conditions.get("foundary_url")
            if foundary_url:
                active_sam2 = FoundarySAM2Backend(foundary_url=str(foundary_url))
            else:
                active_sam2 = MockSAM2Backend()

        sam2_res = active_sam2.segment_video(video_result.frames_srgb_u8)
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
            any(np.any(np.asarray(inst.mask, dtype=bool)) for inst in frame_results[c].instances)
            for c in active_cuts
        )
        report.condition_hooks["sam2_vos"] = {
            "active": True,
            "backend": type(active_sam2).__name__,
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

        active_inv = inverse_backend
        if active_inv is None:
            foundary_url = conditions.get("foundary_url")
            if foundary_url:
                active_inv = FoundaryDiffusionRendererBackend(foundary_url=str(foundary_url))
            else:
                active_inv = MockDiffusionRendererBackend()

        gbuffer = active_inv.inverse_render(video_result.frames_srgb_u8)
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
            classical_albedo = np.clip(
                video_result.frames_srgb_u8[:n_alb_check].astype(np.float32) / 255.0,
                0.0,
                1.0,
            )
            dual_deltas = [
                float(albedo_delta_e00(inv_albedo[fi], classical_albedo[fi], input_space="linear"))
                for fi in range(n_alb_check)
                if inv_albedo[fi].shape == classical_albedo[fi].shape
            ]
            dual_track_delta = float(np.mean(dual_deltas)) if dual_deltas else 0.0

        report.condition_hooks["inverse_backend"] = {
            "active": True,
            "requested_backend": inv_mode,
            "backend_class": type(active_inv).__name__,
            "dual_track": inv_mode == "dual_track",
            "dual_track_agreement_de00": dual_track_delta,
            "gbuffer_albedo_shape": list(inv_albedo.shape),
            "albedo_delta_e00": inv_albedo_de,
        }


def _evaluate_scenario_gate(
    gate_profile: str,
    scenario: Any,
    metrics: dict[str, float],
    report: Any,
) -> None:
    """Resolve required keys (preserving all ``scenario.expected`` keys) and evaluate quality gate."""
    from synapse.metrics.profiles import (
        _PROFILES,
        METRIC_ALIASES,
        GateProfileName,
        _normalize_profile_name,
        evaluate_gate,
    )

    norm_prof = _normalize_profile_name(cast(GateProfileName, gate_profile))
    profile_keys = set(_PROFILES[norm_prof].keys())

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

    tier_str = scenario.tier.value if hasattr(scenario.tier, "value") else str(scenario.tier)
    if tier_str in ("T1", "T2", "T3") and (
        "foot_sliding_cm" in metrics or "bone_length_drift_pct" in metrics
    ):
        applicable_keys.update({"foot_sliding_cm", "bone_length_drift_pct"})

    required_set: set[str] = {k for k in profile_keys if k in applicable_keys}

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


def _log_rich_media_telemetry(
    scenario_name: str,
    fgpp_frames: list[Any],
    video_result: Any,
    *,
    log_images: bool,
    log_histograms: bool,
    media_max_dim: int,
    max_keyframe_images: int,
) -> None:
    """Emit bounded-resolution keyframes and depth residual histograms when Traceboard is active."""
    from synapse.observability import get_probe, safe_log_histogram, safe_log_image

    probe = get_probe()
    if probe is None or not probe.active:
        return

    if log_images:
        frames_u8 = np.asarray(video_result.frames_srgb_u8)
        n_frames = int(frames_u8.shape[0]) if frames_u8.ndim >= 3 else 0
        if n_frames > 0:
            if max_keyframe_images == 1 or n_frames == 1:
                indices = [0]
            else:
                raw_idxs = np.linspace(
                    0, n_frames - 1, num=min(max_keyframe_images, n_frames), dtype=int
                )
                indices = sorted({int(x) for x in raw_idxs})
            for idx in indices:
                safe_log_image(
                    f"bench/scenario/{scenario_name}/keyframe",
                    frames_u8[idx],
                    max_dim=media_max_dim,
                    step=idx,
                )

    if log_histograms:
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
