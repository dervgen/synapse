"""Offline InspectionBundle evaluator and re-export facade for BenchPipelineRunner."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, cast

import numpy as np

from synapse.pipeline._bench_bundle_io import (
    _EXR_CHANNEL_ATTR_MAP as _EXR_CHANNEL_ATTR_MAP,
)
from synapse.pipeline._bench_bundle_io import (
    _elapsed_ms as _elapsed_ms,
)
from synapse.pipeline._bench_bundle_io import (
    _extract_mesh_parts as _extract_mesh_parts,
)
from synapse.pipeline._bench_bundle_io import (
    _get_result_field as _get_result_field,
)
from synapse.pipeline._bench_bundle_io import (
    _load_array_dir as _load_array_dir,
)
from synapse.pipeline._bench_bundle_io import (
    _load_bundle_channels,
)
from synapse.pipeline._bench_bundle_io import (
    _load_optional_npz_mesh as _load_optional_npz_mesh,
)
from synapse.pipeline._bench_bundle_io import (
    _split_video_into_clips as _split_video_into_clips,
)
from synapse.pipeline._bench_bundle_io import (
    _try_load_exr_sequence as _try_load_exr_sequence,
)
from synapse.pipeline._bench_bundle_io import (
    _try_load_npy as _try_load_npy,
)
from synapse.pipeline._bench_bundle_metrics import (
    _compute_bundle_style_metrics,
    _compute_perceptual_and_fvd_metrics,
)
from synapse.pipeline._bench_bundle_metrics import (
    _compute_kinematic_metrics as _compute_kinematic_metrics,
)
from synapse.pipeline._bench_bundle_metrics import (
    _compute_mesh_metrics as _compute_mesh_metrics,
)
from synapse.pipeline._bench_bundle_metrics import (
    _compute_metrics as _compute_metrics,
)

logger = logging.getLogger(__name__)


def evaluate_bundle(
    bundle_dir: Path,
    profile: str = "track_b_video",
    *,
    strict_coverage: bool = True,
    allow_partial_metrics: bool = False,
    strict_neural_features: bool = False,
) -> dict[str, Any]:
    """Evaluate a pre-rendered InspectionBundle directory.

    Expected directory structure::

        bundle_dir/
            frames/ or generated/video_frames/  -- generated video frames (PNG or .npy)
            fgpp/      -- ground truth FGPP EXR sequence or .npy channels
            metadata.json

    Parameters
    ----------
    bundle_dir:
        Path to the bundle directory.
    profile:
        Quality gate profile name (default ``"track_b_video"``).
    strict_coverage:
        When ``True`` (default) and ``allow_partial_metrics=False``, requires
        ALL metrics defined in *profile* to be measured; missing any required
        profile metric fails the gate (``passed=False``, ``gate_passed=0.0``).
    allow_partial_metrics:
        Explicit opt-in to evaluate only measured metrics present in *bundle_dir*
        without failing for absent profile keys.  Still reports accurate
        ``coverage_ratio`` and ``missing_required_metrics``.
    strict_neural_features:
        When ``True``, requires pretrained neural backbones (VGG16 LPIPS,
        DINOv2, torchvision R3D-18) and raises
        :class:`~synapse.errors.BackendUnavailableError` (exit 30) if missing.

    Returns
    -------
    dict[str, Any]
        Measured metrics plus ``coverage_ratio``, ``missing_required_metrics``,
        ``gate_passed`` (float ``1.0``/``0.0``), and ``passed`` (bool).
        Also writes ``metrics/reeval_comparison.json`` into *bundle_dir*.
    """
    bundle_dir = Path(bundle_dir)
    ch = _load_bundle_channels(bundle_dir)

    metrics: dict[str, float] = {}
    gen_float: np.ndarray | None = None

    if ch.gen_frames is not None and ch.gen_frames.ndim == 4:
        from synapse.metrics.temporal import flicker_score, temporal_warp_error

        gen_float = (
            ch.gen_frames.astype(np.float32) / 255.0
            if np.issubdtype(ch.gen_frames.dtype, np.integer)
            else np.clip(ch.gen_frames.astype(np.float32), 0.0, 1.0)
        )
        metrics["flicker_score"] = float(flicker_score(gen_float))

        n_gen = int(gen_float.shape[0])
        if n_gen >= 2:
            if (
                ch.gt_mv_seq is not None
                and ch.gt_mv_seq.ndim == 4
                and ch.gt_mv_seq.shape[0] >= n_gen - 1
            ):
                mvs_for_warp = (
                    ch.gt_mv_seq[1:n_gen]
                    if ch.gt_mv_seq.shape[0] >= n_gen
                    else ch.gt_mv_seq[: n_gen - 1]
                )
                metrics["temporal_warp_error"] = float(temporal_warp_error(gen_float, mvs_for_warp))
            else:
                zero_mvs = np.zeros(
                    (n_gen - 1, gen_float.shape[1], gen_float.shape[2], 2),
                    dtype=np.float32,
                )
                metrics["temporal_warp_error"] = float(temporal_warp_error(gen_float, zero_mvs))
        else:
            metrics["temporal_warp_error"] = 0.0

        # Image-quality, perceptual (with proxy metadata) & FVD when GT RGB exists
        if ch.gt_rgb_seq is not None and ch.gt_rgb_seq.ndim == 4:
            from synapse.metrics.image_quality import ciede2000, lpips, psnr_db, ssim
            from synapse.metrics.style_consistency import border_ring_ciede2000

            n_rgb = min(n_gen, int(ch.gt_rgb_seq.shape[0]))
            psnr_vals: list[float] = []
            ssim_vals: list[float] = []
            de00_vals: list[float] = []
            border_de_vals: list[float] = []
            lpips_vals: list[float] = []
            matched_gen: list[np.ndarray] = []
            matched_gt: list[np.ndarray] = []

            for fi in range(n_rgb):
                g_f = gen_float[fi]
                r_f = ch.gt_rgb_seq[fi]
                if g_f.shape != r_f.shape:
                    continue
                matched_gen.append(g_f)
                matched_gt.append(r_f)
                psnr_vals.append(float(psnr_db(g_f, r_f)))
                ssim_vals.append(float(ssim(g_f, r_f)))
                de00_vals.append(float(ciede2000(g_f, r_f)))
                lpips_vals.append(float(lpips(g_f, r_f)))
                if ch.gt_mask_seq is not None:
                    gt_m = (
                        ch.gt_mask_seq[min(fi, ch.gt_mask_seq.shape[0] - 1)]
                        if ch.gt_mask_seq.ndim == 3
                        else ch.gt_mask_seq
                    )
                    gt_m_bool = gt_m.astype(bool)
                    if gt_m_bool.shape == g_f.shape[:2]:
                        border_de_vals.append(
                            float(
                                border_ring_ciede2000(
                                    g_f,
                                    r_f,
                                    mask=gt_m_bool,
                                    ring_width=16,
                                    input_space="srgb",
                                )
                            )
                        )

            if psnr_vals:
                metrics["psnr_db"] = float(np.mean(psnr_vals))
            if ssim_vals:
                metrics["ssim"] = float(np.mean(ssim_vals))
            if de00_vals:
                metrics["ciede2000"] = float(np.mean(de00_vals))
            if border_de_vals:
                metrics["border_ring_ciede2000"] = float(np.mean(border_de_vals))
                metrics["style_color_de"] = metrics["border_ring_ciede2000"]
            elif de00_vals:
                metrics["border_ring_ciede2000"] = float(np.mean(de00_vals))
                metrics["style_color_de"] = metrics["border_ring_ciede2000"]
            if lpips_vals:
                metrics["lpips"] = float(np.mean(lpips_vals))

            if matched_gen:
                _compute_perceptual_and_fvd_metrics(
                    np.stack(matched_gen, axis=0),
                    np.stack(matched_gt, axis=0),
                    metrics,
                    strict_neural_features=strict_neural_features,
                )

        # Style color temperature & key-light angular error (light_dir_error_deg)
        _compute_bundle_style_metrics(gen_float, ch, metrics)

    # --- Depth, normal, optical flow, albedo & silhouette fidelity ----
    if ch.gt_depth_seq is not None and ch.pred_depth is not None:
        from synapse.metrics.fgpp_fidelity import depth_rmse_m, scale_invariant_depth_error

        n_depth = min(
            ch.gt_depth_seq.shape[0] if ch.gt_depth_seq.ndim == 3 else 1,
            ch.pred_depth.shape[0] if ch.pred_depth.ndim == 3 else 1,
        )
        depth_errors: list[float] = []
        si_errors: list[float] = []
        for fi in range(n_depth):
            gt_d = ch.gt_depth_seq[fi] if ch.gt_depth_seq.ndim == 3 else ch.gt_depth_seq
            p_d = ch.pred_depth[fi] if ch.pred_depth.ndim == 3 else ch.pred_depth
            if gt_d.shape == p_d.shape:
                depth_errors.append(float(depth_rmse_m(p_d, gt_d)))
                si_errors.append(float(scale_invariant_depth_error(p_d, gt_d)))
        if depth_errors:
            metrics["depth_rmse_m"] = float(np.mean(depth_errors))
        if si_errors:
            metrics["scale_invariant_depth_error"] = float(np.mean(si_errors))

    if ch.gt_normals_seq is not None and ch.pred_normals is not None:
        from synapse.metrics.fgpp_fidelity import normal_angular_error_deg

        n_norm = min(
            ch.gt_normals_seq.shape[0] if ch.gt_normals_seq.ndim == 4 else 1,
            ch.pred_normals.shape[0] if ch.pred_normals.ndim == 4 else 1,
        )
        normal_errors: list[float] = []
        for fi in range(n_norm):
            gt_n = ch.gt_normals_seq[fi] if ch.gt_normals_seq.ndim == 4 else ch.gt_normals_seq
            p_n = ch.pred_normals[fi] if ch.pred_normals.ndim == 4 else ch.pred_normals
            if p_n.shape == gt_n.shape:
                normal_errors.append(float(normal_angular_error_deg(p_n, gt_n)))
        if normal_errors:
            metrics["normal_angular_error_deg"] = float(np.mean(normal_errors))

    if ch.gt_mv_seq is not None and ch.pred_flow is not None:
        from synapse.metrics.fgpp_fidelity import flow_endpoint_error_px

        n_flow = min(
            ch.gt_mv_seq.shape[0] if ch.gt_mv_seq.ndim == 4 else 1,
            ch.pred_flow.shape[0] if ch.pred_flow.ndim == 4 else 1,
        )
        flow_errors: list[float] = []
        for fi in range(n_flow):
            gt_f = ch.gt_mv_seq[fi] if ch.gt_mv_seq.ndim == 4 else ch.gt_mv_seq
            p_f = ch.pred_flow[fi] if ch.pred_flow.ndim == 4 else ch.pred_flow
            if p_f.shape == gt_f.shape:
                flow_errors.append(float(flow_endpoint_error_px(p_f, gt_f)))
        if flow_errors:
            metrics["flow_endpoint_error_px"] = float(np.mean(flow_errors))

    if ch.gt_albedo_seq is not None and ch.pred_albedo is not None:
        from synapse.metrics.roundtrip import albedo_delta_e00

        n_alb = min(
            ch.gt_albedo_seq.shape[0] if ch.gt_albedo_seq.ndim == 4 else 1,
            ch.pred_albedo.shape[0] if ch.pred_albedo.ndim == 4 else 1,
        )
        alb_errors: list[float] = []
        for fi in range(n_alb):
            gt_a = ch.gt_albedo_seq[fi] if ch.gt_albedo_seq.ndim == 4 else ch.gt_albedo_seq
            p_a = ch.pred_albedo[fi] if ch.pred_albedo.ndim == 4 else ch.pred_albedo
            if p_a.shape == gt_a.shape:
                alb_errors.append(float(albedo_delta_e00(p_a, gt_a, input_space="linear")))
        if alb_errors:
            metrics["albedo_delta_e00"] = float(np.mean(alb_errors))

    # Normalized float32 [0, 1] silhouette check (matching _compute_metrics > 0.08)
    if ch.gt_mask_seq is not None and gen_float is not None:
        from synapse.metrics.fgpp_fidelity import silhouette_iou

        n_mask = min(
            ch.gt_mask_seq.shape[0] if ch.gt_mask_seq.ndim == 3 else 1,
            gen_float.shape[0] if gen_float.ndim == 4 else 0,
        )
        iou_scores: list[float] = []
        for fi in range(n_mask):
            gt_m = ch.gt_mask_seq[fi] if ch.gt_mask_seq.ndim == 3 else ch.gt_mask_seq
            pred_mask = np.mean(gen_float[fi], axis=-1) > 0.08
            gt_m_bool = gt_m.astype(bool)
            if pred_mask.shape == gt_m_bool.shape:
                iou_scores.append(silhouette_iou(pred_mask, gt_m_bool))
        if iou_scores:
            metrics["silhouette_iou"] = float(np.mean(iou_scores))

    # Optional 3D mesh & kinematic bundle artifacts
    pred_mesh_npz = _load_optional_npz_mesh(bundle_dir / "pred_mesh.npz")
    if pred_mesh_npz is None:
        pred_mesh_npz = _load_optional_npz_mesh(bundle_dir / "mesh.npz")
    gt_mesh_npz = _load_optional_npz_mesh(bundle_dir / "gt_mesh.npz")
    if pred_mesh_npz is not None:
        mesh_meta: dict[str, Any] = {}
        if "vertices_per_frame" in pred_mesh_npz and "faces" in pred_mesh_npz:
            vpf = pred_mesh_npz["vertices_per_frame"]
            f_arr = pred_mesh_npz["faces"]
            mesh_meta["meshes_per_frame"] = [(vpf[i], f_arr) for i in range(vpf.shape[0])]
        mesh_holder = type("_BundleMeshHolder", (), {"metadata": mesh_meta})()
        _compute_mesh_metrics(pred_mesh_npz, gt_mesh_npz, mesh_holder, metrics)

    kin_npz = _load_optional_npz_mesh(bundle_dir / "kinematics.npz")
    if kin_npz is not None:
        kin_holder = type("_BundleKinHolder", (), {"metadata": kin_npz})()
        _compute_kinematic_metrics(kin_holder, metrics)

    # --- Gate evaluation (strict fail-closed coverage by default) -----
    from synapse.metrics.profiles import (
        _PROFILES,
        GateProfileName,
        _normalize_profile_name,
        evaluate_gate,
        normalize_metric_dict,
    )

    norm_profile = _normalize_profile_name(cast(GateProfileName, profile))
    profile_keys = list(_PROFILES[norm_profile].keys())
    normalized_metrics = normalize_metric_dict(metrics)
    resolved_metrics = set(normalized_metrics.keys())

    present_profile_keys = [k for k in profile_keys if k in resolved_metrics]
    missing_required_metrics = [k for k in profile_keys if k not in resolved_metrics]
    coverage_ratio = (
        float(len(present_profile_keys)) / float(len(profile_keys)) if profile_keys else 0.0
    )

    enforce_full_coverage = bool(strict_coverage and not allow_partial_metrics)
    required_keys = list(profile_keys) if enforce_full_coverage else list(present_profile_keys)
    gate = evaluate_gate(
        measured=metrics,
        profile=norm_profile,
        required_keys=required_keys,
    )
    gate_passed = bool(
        gate.passed
        and len(metrics) > 0
        and (not enforce_full_coverage or len(missing_required_metrics) == 0)
    )

    result: dict[str, Any] = dict(metrics)
    result["coverage_ratio"] = coverage_ratio
    result["missing_required_metrics"] = missing_required_metrics
    result["gate_passed"] = float(gate_passed)
    result["passed"] = gate_passed

    # --- Write non-destructive reeval_comparison.json & comparison.json ---
    metrics_dir = bundle_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reeval_path = metrics_dir / "reeval_comparison.json"
    reeval_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    comparison_path = metrics_dir / "comparison.json"
    if not comparison_path.is_file():
        comparison_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    return result
