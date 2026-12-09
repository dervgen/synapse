"""4-track fidelity, geometry, kinematics, perceptual & style metric helpers."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import numpy as np

from synapse.pipeline._bench_bundle_io import (
    BundleChannels,
    _build_bundle_fgpp_sequence,
    _extract_mesh_parts,
    _get_result_field,
    _split_video_into_clips,
)

logger = logging.getLogger(__name__)


def _compute_mesh_metrics(
    out_mesh: Any,
    gt_mesh: Any | None,
    video_result: Any,
    metrics: dict[str, float],
) -> None:
    """Populate 3D geometry, topology, UV distortion, and volume stability metrics."""
    from synapse.metrics.roundtrip import (
        _is_mesh_watertight,
        compute_chamfer_distance_mm,
        compute_uv_area_distortion_ratio,
        f_score_1mm,
        f_score_5mm,
        volume_breathing_pct,
    )

    out_verts, out_faces, out_uvs, out_uv_faces = _extract_mesh_parts(out_mesh)
    if out_uvs is None and video_result is not None:
        raw_uvs = _get_result_field(video_result, "uvs", "reconstructed_uvs", "uv", "texcoords")
        if raw_uvs is not None:
            out_uvs = np.asarray(raw_uvs, dtype=np.float64)
        if out_uv_faces is None:
            out_uv_faces = _get_result_field(video_result, "uv_faces", "reconstructed_uv_faces")

    if out_faces is not None and len(out_faces) > 0:
        is_wt = (
            _is_mesh_watertight(out_verts, out_faces)
            if out_verts is not None
            else _is_mesh_watertight(out_faces)
        )
        metrics["watertight_pct"] = 100.0 if is_wt else 0.0
        metrics["is_watertight"] = 1.0 if is_wt else 0.0

        edges_count: dict[tuple[int, int], int] = defaultdict(int)
        for poly in out_faces:
            n_v = len(poly)
            for vi in range(n_v):
                u, w_idx = int(poly[vi]), int(poly[(vi + 1) % n_v])
                k = (min(u, w_idx), max(u, w_idx))
                edges_count[k] += 1
        non_manifold = sum(1 for c in edges_count.values() if c != 2)
        metrics["non_manifold_edges"] = float(non_manifold)

    gt_verts, gt_faces, _, _ = _extract_mesh_parts(gt_mesh)
    if out_verts is not None and len(out_verts) > 0 and gt_verts is not None and len(gt_verts) > 0:
        pred_geom: Any = (
            (out_verts, out_faces) if out_faces is not None and len(out_faces) > 0 else out_verts
        )
        gt_geom: Any = (
            (gt_verts, gt_faces) if gt_faces is not None and len(gt_faces) > 0 else gt_verts
        )
        metrics["chamfer_mm"] = float(compute_chamfer_distance_mm(pred_geom, gt_geom))
        metrics["f_score_1mm"] = float(f_score_1mm(pred_geom, gt_geom))
        metrics["f_score_5mm"] = float(f_score_5mm(pred_geom, gt_geom))

    if (
        out_verts is not None
        and out_faces is not None
        and len(out_faces) > 0
        and out_uvs is not None
    ):
        uv_ratio = float(
            compute_uv_area_distortion_ratio(
                out_verts,
                out_faces,
                out_uvs,
                uv_faces=out_uv_faces,
            )
        )
        metrics["uv_area_distortion_ratio"] = uv_ratio
        metrics["uv_stretch"] = uv_ratio

    # Multi-frame volume breathing stability
    mesh_seq = (
        _get_result_field(
            video_result,
            "meshes_per_frame",
            "mesh_sequence",
            "reconstructed_meshes",
        )
        if video_result is not None
        else None
    )
    if mesh_seq is not None and len(mesh_seq) >= 2:
        mesh_tuples: list[tuple[np.ndarray, np.ndarray]] = []
        for entry in mesh_seq:
            ev, ef, _, _ = _extract_mesh_parts(entry)
            if ev is not None and ef is not None and len(ef) > 0:
                mesh_tuples.append((ev, np.asarray(ef, dtype=np.int64)))
        if len(mesh_tuples) >= 2:
            metrics["volume_breathing_pct"] = float(volume_breathing_pct(mesh_tuples))
    elif video_result is not None:
        vols = _get_result_field(video_result, "volumes_per_frame", "mesh_volumes")
        if vols is not None:
            vol_arr = np.abs(np.asarray(vols, dtype=np.float64)).ravel()
            if vol_arr.size >= 2:
                mean_vol = float(vol_arr.mean())
                if mean_vol >= 1e-15:
                    metrics["volume_breathing_pct"] = float(
                        np.max(np.abs(vol_arr - mean_vol)) / mean_vol * 100.0
                    )
                else:
                    metrics["volume_breathing_pct"] = 0.0


def _compute_kinematic_metrics(
    video_result: Any,
    metrics: dict[str, float],
) -> None:
    """Populate skeletal kinematics metrics (``foot_sliding_cm``, ``bone_length_drift_pct``)."""
    from synapse.metrics.roundtrip import bone_length_drift_pct, foot_sliding_cm

    skeleton = _get_result_field(video_result, "skeleton")

    def _get_skel_field(*names: str) -> Any:
        val = _get_result_field(video_result, *names)
        if val is not None:
            return val
        if isinstance(skeleton, dict):
            for name in names:
                if name in skeleton and skeleton[name] is not None:
                    return skeleton[name]
        elif skeleton is not None:
            for name in names:
                attr = getattr(skeleton, name, None)
                if attr is not None:
                    return attr
        return None

    joints_raw = _get_skel_field("joints", "joint_positions", "positions")
    foot_pos_raw = _get_skel_field("foot_positions")
    contacts_raw = _get_skel_field("foot_contacts", "contact_phases")
    foot_indices_raw = _get_skel_field("foot_indices")

    if contacts_raw is not None:
        contacts = np.asarray(contacts_raw, dtype=bool)
        foot_pos: np.ndarray | None = None
        if foot_pos_raw is not None:
            foot_pos = np.asarray(foot_pos_raw, dtype=np.float64)
        elif joints_raw is not None:
            joints = np.asarray(joints_raw, dtype=np.float64)
            if joints.ndim == 3 and joints.shape[-1] == 3:
                if foot_indices_raw is not None:
                    idx = [int(i) for i in foot_indices_raw]
                    foot_pos = joints[:, idx, :]
                elif contacts.ndim == 2 and contacts.shape[1] == joints.shape[1]:
                    foot_pos = joints
                elif contacts.ndim == 2 and 0 < contacts.shape[1] <= joints.shape[1]:
                    mean_y = joints.mean(axis=0)[:, 1]
                    lowest_idx = np.argsort(mean_y)[: contacts.shape[1]]
                    foot_pos = joints[:, lowest_idx, :]
        if (
            foot_pos is not None
            and foot_pos.ndim == 3
            and contacts.ndim == 2
            and foot_pos.shape[:2] == contacts.shape
        ):
            metrics["foot_sliding_cm"] = float(foot_sliding_cm(foot_pos, contacts))

    bone_lengths_raw = _get_skel_field("bone_lengths", "bone_lengths_per_frame")
    if bone_lengths_raw is not None:
        bl = np.asarray(bone_lengths_raw, dtype=np.float64)
        if bl.size > 0:
            metrics["bone_length_drift_pct"] = float(bone_length_drift_pct(bl))
    elif joints_raw is not None:
        joints = np.asarray(joints_raw, dtype=np.float64)
        if joints.ndim == 3 and joints.shape[-1] == 3 and joints.shape[1] >= 2:
            edges_raw = _get_skel_field("bone_edges", "bones", "edges")
            parents_raw = _get_skel_field("parents", "parent_indices")
            pairs: list[tuple[int, int]] = []
            if edges_raw is not None:
                for edge in edges_raw:
                    if len(edge) >= 2:
                        p_i, c_i = int(edge[0]), int(edge[1])
                        if 0 <= p_i < joints.shape[1] and 0 <= c_i < joints.shape[1]:
                            pairs.append((p_i, c_i))
            elif parents_raw is not None:
                for child_i, parent_i in enumerate(parents_raw):
                    p_i = int(parent_i)
                    if 0 <= p_i < joints.shape[1] and child_i < joints.shape[1] and p_i != child_i:
                        pairs.append((p_i, child_i))
            else:
                pairs = [(j, j + 1) for j in range(joints.shape[1] - 1)]

            if pairs:
                lengths = np.stack(
                    [
                        np.linalg.norm(joints[:, c_i, :] - joints[:, p_i, :], axis=-1)
                        for p_i, c_i in pairs
                    ],
                    axis=-1,
                )
                metrics["bone_length_drift_pct"] = float(bone_length_drift_pct(lengths))


def _compute_perceptual_and_fvd_metrics(
    gen_arr: np.ndarray,
    gt_arr: np.ndarray,
    metrics: dict[str, float],
    *,
    strict_neural_features: bool = False,
) -> None:
    """Compute DINOv2, LPIPS-VGG (with proxy metadata), and FVD on matched RGB sequences."""
    from synapse.metrics.perceptual import dino_cosine_sim_with_meta, lpips_vgg_with_meta
    from synapse.metrics.temporal import MIN_NEURAL_FVD_FRAMES, compute_fvd_from_videos

    dino_res = dino_cosine_sim_with_meta(
        gen_arr,
        gt_arr,
        strict_neural_features=strict_neural_features,
    )
    metrics["dino_cosine_sim"] = float(dino_res.value)
    metrics["dino_is_proxy"] = 1.0 if dino_res.is_proxy_metric else 0.0

    lpips_res = lpips_vgg_with_meta(
        gen_arr,
        gt_arr,
        strict_neural_features=strict_neural_features,
    )
    metrics["lpips_vgg"] = float(lpips_res.value)
    metrics["lpips_vgg_is_proxy"] = 1.0 if lpips_res.is_proxy_metric else 0.0

    if gen_arr.shape[0] >= 2:
        real_clips = _split_video_into_clips(gt_arr)
        gen_clips = _split_video_into_clips(gen_arr)
        if len(real_clips) >= 2 and len(gen_clips) >= 2:
            fvd_res = compute_fvd_from_videos(
                real_clips,
                gen_clips,
                strict_neural_features=strict_neural_features,
            )
            insufficient_clip_len = (
                int(gen_arr.shape[0]) < MIN_NEURAL_FVD_FRAMES
                or int(gt_arr.shape[0]) < MIN_NEURAL_FVD_FRAMES
                or any(int(c.shape[0]) < MIN_NEURAL_FVD_FRAMES for c in real_clips)
                or any(int(c.shape[0]) < MIN_NEURAL_FVD_FRAMES for c in gen_clips)
            )
            metrics["fvd"] = float(fvd_res.value)
            metrics["fvd_is_proxy"] = (
                1.0 if (fvd_res.is_proxy_metric or insufficient_clip_len) else 0.0
            )


def _compute_bundle_style_metrics(
    gen_float: np.ndarray,
    channels: BundleChannels,
    metrics: dict[str, float],
) -> None:
    """Compute ``style_color_temp`` and ``light_dir_error_deg`` for offline bundle evaluation."""
    pred_opt: Any | None = None
    try:
        from synapse.style import extract_style_optical

        pred_opt = extract_style_optical(gen_float)
        if hasattr(pred_opt, "color_temp_kelvin"):
            metrics["style_color_temp"] = float(pred_opt.color_temp_kelvin)
    except (ImportError, ValueError, TypeError, RuntimeError) as exc:
        logger.debug("extract_style_optical unavailable or failed in bundle eval: %s", exc)

    if channels.gt_rgb_seq is None or channels.gt_rgb_seq.ndim != 4:
        return

    try:
        from synapse.metrics.style_consistency import light_dir_error_deg
        from synapse.style import extract_style_fgpp_intrinsic, extract_style_optical

        n_style = min(int(gen_float.shape[0]), int(channels.gt_rgb_seq.shape[0]), 8)
        if n_style <= 0:
            return
        gen_slice = gen_float[:n_style].astype(np.float32)
        gt_slice = channels.gt_rgb_seq[:n_style].astype(np.float32)

        fgpp_seq = _build_bundle_fgpp_sequence(channels, max_frames=n_style)
        if fgpp_seq is not None and getattr(fgpp_seq, "num_frames", 0) > 0:
            gt_style = extract_style_fgpp_intrinsic(gt_slice, fgpp_seq)
            pred_style = extract_style_fgpp_intrinsic(gen_slice, fgpp_seq)
            gt_ld = np.asarray(gt_style.key_light_dir_world, dtype=np.float64)
            pred_ld = np.asarray(pred_style.key_light_dir_world, dtype=np.float64)
            metrics["light_dir_error_deg"] = float(light_dir_error_deg(pred_ld, gt_ld))
        elif pred_opt is not None:
            gt_opt = extract_style_optical(gt_slice)
            gt_ld = np.asarray(gt_opt.key_light_dir_world, dtype=np.float64)
            pred_ld = np.asarray(pred_opt.key_light_dir_world, dtype=np.float64)
            metrics["light_dir_error_deg"] = float(light_dir_error_deg(pred_ld, gt_ld))
    except (ImportError, ValueError, TypeError, RuntimeError) as exc:
        logger.debug("light_dir_error_deg computation failed in bundle eval: %s", exc)


def _compute_metrics(
    fgpp_frames: list[Any],
    video_result: Any,
    mesh: Any | None = None,
    tier: Any | None = None,
    *,
    strict_neural_features: bool = False,
) -> dict[str, float]:
    """Compute all available fidelity metrics across all 4 benchmark tracks."""
    from synapse.metrics.fgpp_fidelity import (
        depth_rmse_m,
        flow_endpoint_error_px,
        normal_angular_error_deg,
        scale_invariant_depth_error,
        silhouette_iou,
    )
    from synapse.metrics.image_quality import ciede2000, lpips, psnr_db, ssim
    from synapse.metrics.roundtrip import albedo_delta_e00
    from synapse.metrics.temporal import flicker_score, temporal_warp_error
    from synapse.style.aces_color import linear_to_srgb

    tier_label = str(getattr(tier, "value", tier)).upper() if tier is not None else ""
    metrics: dict[str, float] = {}
    gen_frames = video_result.frames_srgb_u8  # [T, H, W, 3] uint8

    n_frames = min(len(fgpp_frames), gen_frames.shape[0])
    if n_frames == 0:
        return metrics

    # --- Temporal: flicker score & warp error (needs float32 [0,1]) ---
    gen_float = np.clip(gen_frames[:n_frames].astype(np.float32) / 255.0, 0.0, 1.0)
    metrics["flicker_score"] = flicker_score(gen_float)

    if n_frames >= 2:
        mvs_list = [
            mv
            for f in fgpp_frames[1:n_frames]
            if (mv := getattr(f, "motion_vector", None)) is not None
        ]
        if len(mvs_list) == n_frames - 1:
            mvs_arr = np.stack(mvs_list, axis=0)
            metrics["temporal_warp_error"] = float(temporal_warp_error(gen_float, mvs_arr))
        else:
            fallback_mvs = np.zeros(
                (n_frames - 1, gen_float.shape[1], gen_float.shape[2], 2),
                dtype=np.float32,
            )
            metrics["temporal_warp_error"] = float(temporal_warp_error(gen_float, fallback_mvs))
    else:
        metrics["temporal_warp_error"] = 0.0

    # --- Per-frame FGPP fidelity & image quality metrics --------------
    depth_errors: list[float] = []
    si_depth_errors: list[float] = []
    normal_errors: list[float] = []
    flow_errors: list[float] = []
    albedo_errors: list[float] = []
    iou_scores: list[float] = []
    psnr_scores: list[float] = []
    ssim_scores: list[float] = []
    de00_scores: list[float] = []
    lpips_scores: list[float] = []
    border_de_scores: list[float] = []
    matched_gen_rgb: list[np.ndarray] = []
    matched_gt_rgb: list[np.ndarray] = []

    pred_depth_seq = _get_result_field(video_result, "depth")
    pred_normal_seq = _get_result_field(video_result, "world_normal", "normals")
    pred_albedo_seq = _get_result_field(video_result, "albedo", "pred_albedo", "base_color")
    pred_flow_seq = _get_result_field(
        video_result,
        "motion_vectors",
        "motion_vector",
        "optical_flow",
        "flow",
        "pred_flow",
    )

    for i in range(n_frames):
        gt = fgpp_frames[i]
        gen_f = gen_float[i]

        if gt.depth is not None and pred_depth_seq is not None:
            gt_depth = gt.depth.astype(np.float32)
            pred_d = np.asarray(
                pred_depth_seq[i] if np.asarray(pred_depth_seq).ndim == 3 else pred_depth_seq,
                dtype=np.float32,
            )
            if gt_depth.shape == pred_d.shape:
                depth_mask = gt_depth > 0
                if gt.cryptomatte_id is not None:
                    depth_mask = depth_mask & (gt.cryptomatte_id > 0)
                depth_errors.append(depth_rmse_m(pred_d, gt_depth, valid_mask=depth_mask))
                si_depth_errors.append(scale_invariant_depth_error(pred_d, gt_depth))

        if gt.world_normal is not None and pred_normal_seq is not None:
            gt_n = gt.world_normal.astype(np.float32)
            pred_n = np.asarray(
                pred_normal_seq[i] if np.asarray(pred_normal_seq).ndim == 4 else pred_normal_seq,
                dtype=np.float32,
            )
            if gt_n.shape == pred_n.shape:
                norm_mask = np.linalg.norm(gt_n, axis=-1) > 1e-4
                if gt.cryptomatte_id is not None:
                    norm_mask = norm_mask & (gt.cryptomatte_id > 0)
                normal_errors.append(normal_angular_error_deg(pred_n, gt_n, valid_mask=norm_mask))

        if getattr(gt, "base_color", None) is not None and pred_albedo_seq is not None:
            gt_alb = np.asarray(gt.base_color, dtype=np.float32)
            pred_alb_arr = np.asarray(pred_albedo_seq)
            pred_alb = (
                pred_alb_arr[i]
                if pred_alb_arr.ndim == 4 and i < pred_alb_arr.shape[0]
                else (pred_alb_arr if pred_alb_arr.ndim == 3 else None)
            )
            if pred_alb is not None and pred_alb.shape == gt_alb.shape:
                alb_mask = (
                    gt.cryptomatte_id > 0
                    if gt.cryptomatte_id is not None and np.any(gt.cryptomatte_id > 0)
                    else None
                )
                albedo_errors.append(
                    float(albedo_delta_e00(pred_alb, gt_alb, mask=alb_mask, input_space="linear"))
                )

        if gt.cryptomatte_id is not None:
            gt_mask = gt.cryptomatte_id > 0
            pred_mask = np.mean(gen_f, axis=-1) > 0.08
            if gt_mask.shape == pred_mask.shape:
                iou_scores.append(silhouette_iou(pred_mask, gt_mask))

        if gt.direct_radiance is not None:
            rad = np.asarray(gt.direct_radiance, dtype=np.float32)
            gt_srgb = np.clip(linear_to_srgb(rad), 0.0, 1.0)
            if gt_srgb.shape == gen_f.shape:
                matched_gen_rgb.append(gen_f)
                matched_gt_rgb.append(gt_srgb)
                psnr_scores.append(psnr_db(gen_f, gt_srgb))
                ssim_scores.append(ssim(gen_f, gt_srgb))
                de00_scores.append(ciede2000(gen_f, gt_srgb))
                lpips_scores.append(lpips(gen_f, gt_srgb))
                if gt.cryptomatte_id is not None:
                    from synapse.metrics.style_consistency import border_ring_ciede2000

                    m_fg = gt.cryptomatte_id > 0
                    if m_fg.shape == gen_f.shape[:2]:
                        border_de_scores.append(
                            border_ring_ciede2000(
                                gen_f, gt_srgb, mask=m_fg, ring_width=16, input_space="srgb"
                            )
                        )

    if pred_flow_seq is not None:
        pred_flow_arr = np.asarray(pred_flow_seq, dtype=np.float32)
        if pred_flow_arr.ndim == 3:
            pred_flow_arr = pred_flow_arr[np.newaxis, ...]
        if pred_flow_arr.ndim == 4:
            gt_flow_frames = (
                fgpp_frames[1:n_frames]
                if pred_flow_arr.shape[0] == n_frames - 1 and n_frames >= 2
                else fgpp_frames[: min(n_frames, pred_flow_arr.shape[0])]
            )
            for fi, gt_f in enumerate(gt_flow_frames):
                gt_mv = getattr(gt_f, "motion_vector", None)
                if gt_mv is None or fi >= pred_flow_arr.shape[0]:
                    continue
                gt_mv_arr = np.asarray(gt_mv, dtype=np.float32)
                p_mv_arr = pred_flow_arr[fi]
                if gt_mv_arr.shape == p_mv_arr.shape:
                    f_mask = (
                        gt_f.cryptomatte_id > 0
                        if gt_f.cryptomatte_id is not None and np.any(gt_f.cryptomatte_id > 0)
                        else None
                    )
                    flow_errors.append(
                        float(flow_endpoint_error_px(p_mv_arr, gt_mv_arr, valid_mask=f_mask))
                    )

    for key, vals in (
        ("depth_rmse_m", depth_errors),
        ("scale_invariant_depth_error", si_depth_errors),
        ("normal_angular_error_deg", normal_errors),
        ("flow_endpoint_error_px", flow_errors),
        ("albedo_delta_e00", albedo_errors),
        ("silhouette_iou", iou_scores),
        ("psnr_db", psnr_scores),
        ("ssim", ssim_scores),
        ("ciede2000", de00_scores),
        ("lpips", lpips_scores),
    ):
        if vals:
            metrics[key] = float(np.mean(vals))

    if border_de_scores:
        metrics["border_ring_ciede2000"] = float(np.mean(border_de_scores))
        metrics["style_color_de"] = metrics["border_ring_ciede2000"]
    elif de00_scores:
        mean_de = float(np.mean(de00_scores))
        metrics["border_ring_ciede2000"] = mean_de
        metrics["style_color_de"] = mean_de

    if matched_gen_rgb:
        _compute_perceptual_and_fvd_metrics(
            np.stack(matched_gen_rgb, axis=0),
            np.stack(matched_gt_rgb, axis=0),
            metrics,
            strict_neural_features=strict_neural_features,
        )

    # --- Style / light direction estimation (consistent float32 [0,1] scale) ---
    pred_style: Any | None = None
    try:
        from synapse.style import extract_style_optical

        pred_style = extract_style_optical(gen_float)
        if hasattr(pred_style, "color_temp_kelvin"):
            metrics["style_color_temp"] = float(pred_style.color_temp_kelvin)
    except (ImportError, ValueError, TypeError, RuntimeError) as exc:
        logger.debug("extract_style_optical unavailable or failed: %s", exc)

    try:
        from synapse.metrics.style_consistency import light_dir_error_deg

        gt_ld: np.ndarray | None = None
        if n_frames > 0 and fgpp_frames[0].direct_radiance is not None:
            try:
                from synapse.fgpp.frame import FGPPSequence
                from synapse.style import extract_style_fgpp_intrinsic

                fgpp_seq_for_style = FGPPSequence(frames=fgpp_frames[:n_frames], fps=24)
                gt_srgb_frames_for_style = [
                    np.clip(
                        linear_to_srgb(np.asarray(f_gt.direct_radiance, dtype=np.float32)),
                        0.0,
                        1.0,
                    ).astype(np.float32)
                    for f_gt in fgpp_frames[: min(n_frames, 8)]
                    if f_gt.direct_radiance is not None
                ]
                if gt_srgb_frames_for_style:
                    gt_srgb_arr = np.stack(gt_srgb_frames_for_style, axis=0)
                    gt_style = extract_style_fgpp_intrinsic(gt_srgb_arr, fgpp_seq_for_style)
                    gt_ld = np.asarray(gt_style.key_light_dir_world, dtype=np.float64)
            except (ImportError, ValueError, TypeError, RuntimeError) as exc:
                logger.warning("GT light direction extraction failed: %s", exc)

        if gt_ld is not None and pred_style is not None:
            pred_ld = np.asarray(pred_style.key_light_dir_world, dtype=np.float64)
            metrics["light_dir_error_deg"] = float(light_dir_error_deg(pred_ld, gt_ld))
    except (ImportError, ValueError, TypeError, RuntimeError) as exc:
        logger.debug("light_dir_error_deg computation failed: %s", exc)

    # --- Geometry, Topology, UV Distortion & Volume Stability ---------
    out_mesh = _get_result_field(video_result, "reconstructed_mesh", "mesh")
    if (
        out_mesh is not None
        or _get_result_field(
            video_result,
            "meshes_per_frame",
            "mesh_sequence",
            "reconstructed_meshes",
            "volumes_per_frame",
        )
        is not None
    ):
        _compute_mesh_metrics(out_mesh, mesh, video_result, metrics)

    # --- Skeletal Kinematics (foot sliding & bone length drift) -------
    _compute_kinematic_metrics(video_result, metrics)
    if tier_label:
        logger.debug("Computed %d metrics for tier %s", len(metrics), tier_label)

    return metrics
