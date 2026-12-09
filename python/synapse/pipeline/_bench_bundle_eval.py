"""Bundle evaluation and metric computation helpers for BenchPipelineRunner."""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

import numpy as np

logger = logging.getLogger(__name__)


def _get_result_field(video_result: Any, *names: str) -> Any:
    """Fetch the first non-None attribute or metadata entry from *video_result*."""
    for name in names:
        val = getattr(video_result, name, None)
        if val is not None:
            return val
    meta = getattr(video_result, "metadata", None)
    if isinstance(meta, dict):
        for name in names:
            if name in meta and meta[name] is not None:
                return meta[name]
    return None


def _extract_mesh_parts(
    mesh_obj: Any,
) -> tuple[np.ndarray | None, Any | None, np.ndarray | None, Any | None]:
    """Extract ``(vertices, faces, uvs, uv_faces)`` from a mesh object, dict, or tuple."""
    if mesh_obj is None:
        return None, None, None, None
    if isinstance(mesh_obj, dict):
        verts = mesh_obj.get("vertices")
        faces = mesh_obj.get("faces")
        uvs = mesh_obj.get("uvs")
        if uvs is None:
            uvs = mesh_obj.get("uv")
        if uvs is None:
            uvs = mesh_obj.get("texcoords")
        uv_faces = mesh_obj.get("uv_faces")
        return (
            np.asarray(verts, dtype=np.float64) if verts is not None else None,
            faces,
            np.asarray(uvs, dtype=np.float64) if uvs is not None else None,
            uv_faces,
        )
    if isinstance(mesh_obj, (tuple, list)) and len(mesh_obj) >= 2:
        verts = np.asarray(mesh_obj[0], dtype=np.float64)
        faces = mesh_obj[1]
        uvs = (
            np.asarray(mesh_obj[2], dtype=np.float64)
            if len(mesh_obj) >= 3 and mesh_obj[2] is not None
            else None
        )
        return verts, faces, uvs, None
    verts_attr = getattr(mesh_obj, "vertices", None)
    faces_attr = getattr(mesh_obj, "faces", None)
    uvs_attr = getattr(mesh_obj, "uvs", None)
    if uvs_attr is None:
        uvs_attr = getattr(mesh_obj, "uv", None)
    if uvs_attr is None:
        uvs_attr = getattr(mesh_obj, "texcoords", None)
    uv_faces_attr = getattr(mesh_obj, "uv_faces", None)
    return (
        np.asarray(verts_attr, dtype=np.float64) if verts_attr is not None else None,
        faces_attr,
        np.asarray(uvs_attr, dtype=np.float64) if uvs_attr is not None else None,
        uv_faces_attr,
    )


def _split_video_into_clips(video: np.ndarray) -> list[np.ndarray]:
    """Split a ``[T, H, W, 3]`` sequence (``T >= 2``) into >= 2 sub-clips for FVD."""
    t_len = int(video.shape[0])
    if t_len < 2:
        return []
    if t_len < 4:
        return [video[: t_len - 1], video[1:]]
    clip_len = max(2, t_len // 2)
    stride = max(1, clip_len // 2)
    clips: list[np.ndarray] = []
    start = 0
    while start + clip_len <= t_len:
        clips.append(video[start : start + clip_len])
        start += stride
    if len(clips) < 2:
        mid = t_len // 2
        clips = [video[:mid], video[mid:]]
    return clips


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
                    # Select lowest-Y joints as feet when explicit indices are absent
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


def _load_optional_npz_mesh(path: Path) -> dict[str, Any] | None:
    """Load a mesh ``.npz`` bundle artifact if present."""
    if not path.is_file():
        return None
    with np.load(str(path), allow_pickle=False) as data:
        out: dict[str, Any] = {}
        for key in data.files:
            out[key] = np.asarray(data[key])
    return out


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
    frames_dir = bundle_dir / "frames"
    if not frames_dir.is_dir():
        alt_frames = bundle_dir / "generated" / "video_frames"
        if alt_frames.is_dir():
            frames_dir = alt_frames
    fgpp_dir = bundle_dir / "fgpp"

    # --- Load generated frames ----------------------------------------
    gen_frames = _load_array_dir(frames_dir)

    # --- Load GT FGPP channels ----------------------------------------
    # Try loading full sequence from EXR files first, then fall back to .npy
    gt_depth_seq = _try_load_exr_sequence(fgpp_dir, "depth")
    gt_normals_seq = _try_load_exr_sequence(fgpp_dir, "normals")
    gt_mask_seq = _try_load_exr_sequence(fgpp_dir, "mask")
    gt_mv_seq = _try_load_exr_sequence(fgpp_dir, "motion_vector")
    gt_rad_seq = _try_load_exr_sequence(fgpp_dir, "direct_radiance")
    gt_albedo_seq = _try_load_exr_sequence(fgpp_dir, "base_color")

    # Fall back to single .npy files
    if gt_depth_seq is None:
        gt_depth_single = _try_load_npy(fgpp_dir / "depth.npy")
        gt_depth_seq = (
            gt_depth_single[np.newaxis]
            if gt_depth_single is not None and gt_depth_single.ndim == 2
            else gt_depth_single
        )
    if gt_normals_seq is None:
        gt_normals_single = _try_load_npy(fgpp_dir / "normals.npy")
        gt_normals_seq = (
            gt_normals_single[np.newaxis]
            if gt_normals_single is not None and gt_normals_single.ndim == 3
            else gt_normals_single
        )
    if gt_mask_seq is None:
        gt_mask_single = _try_load_npy(fgpp_dir / "mask.npy")
        gt_mask_seq = (
            gt_mask_single[np.newaxis]
            if gt_mask_single is not None and gt_mask_single.ndim == 2
            else gt_mask_single
        )
    if gt_mv_seq is None:
        gt_mv_single = _try_load_npy(fgpp_dir / "motion_vector.npy")
        if gt_mv_single is None:
            gt_mv_single = _try_load_npy(fgpp_dir / "motion_vectors.npy")
        gt_mv_seq = (
            gt_mv_single[np.newaxis]
            if gt_mv_single is not None and gt_mv_single.ndim == 3
            else gt_mv_single
        )
    if gt_rad_seq is None:
        gt_rad_single = _try_load_npy(fgpp_dir / "direct_radiance.npy")
        gt_rad_seq = (
            gt_rad_single[np.newaxis]
            if gt_rad_single is not None and gt_rad_single.ndim == 3
            else gt_rad_single
        )
    if gt_albedo_seq is None:
        gt_alb_single = _try_load_npy(fgpp_dir / "base_color.npy")
        if gt_alb_single is None:
            gt_alb_single = _try_load_npy(fgpp_dir / "albedo.npy")
        gt_albedo_seq = (
            gt_alb_single[np.newaxis]
            if gt_alb_single is not None and gt_alb_single.ndim == 3
            else gt_alb_single
        )

    # Optional GT sRGB frames (from direct_radiance or gt_frames/ directory)
    gt_rgb_seq: np.ndarray | None = None
    if gt_rad_seq is not None and gt_rad_seq.ndim == 4:
        from synapse.style.aces_color import linear_to_srgb

        gt_rgb_seq = np.clip(linear_to_srgb(gt_rad_seq.astype(np.float32)), 0.0, 1.0)
    else:
        for cand_dir in (
            bundle_dir / "gt_frames",
            bundle_dir / "reference_frames",
            fgpp_dir / "rgb",
        ):
            loaded_gt = _load_array_dir(cand_dir)
            if loaded_gt is not None and loaded_gt.ndim == 4:
                gt_rgb_seq = (
                    loaded_gt.astype(np.float32) / 255.0
                    if loaded_gt.dtype == np.uint8
                    else np.clip(loaded_gt.astype(np.float32), 0.0, 1.0)
                )
                break

    # --- Compute available metrics ------------------------------------
    metrics: dict[str, float] = {}
    gen_float: np.ndarray | None = None

    if gen_frames is not None and gen_frames.ndim == 4:
        from synapse.metrics.temporal import (
            compute_fvd_from_videos,
            flicker_score,
            temporal_warp_error,
        )

        gen_float = (
            gen_frames.astype(np.float32) / 255.0
            if np.issubdtype(gen_frames.dtype, np.integer)
            else np.clip(gen_frames.astype(np.float32), 0.0, 1.0)
        )
        metrics["flicker_score"] = float(flicker_score(gen_float))

        n_gen = int(gen_float.shape[0])
        if n_gen >= 2:
            if gt_mv_seq is not None and gt_mv_seq.ndim == 4 and gt_mv_seq.shape[0] >= n_gen - 1:
                mvs_for_warp = (
                    gt_mv_seq[1:n_gen] if gt_mv_seq.shape[0] >= n_gen else gt_mv_seq[: n_gen - 1]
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

        # Image-quality, perceptual & FVD metrics when GT RGB frames exist
        if gt_rgb_seq is not None and gt_rgb_seq.ndim == 4:
            from synapse.metrics.image_quality import ciede2000, lpips, psnr_db, ssim
            from synapse.metrics.perceptual import dino_cosine_sim, lpips_vgg
            from synapse.metrics.style_consistency import border_ring_ciede2000

            n_rgb = min(n_gen, int(gt_rgb_seq.shape[0]))
            psnr_vals: list[float] = []
            ssim_vals: list[float] = []
            de00_vals: list[float] = []
            border_de_vals: list[float] = []
            lpips_vals: list[float] = []
            matched_gen: list[np.ndarray] = []
            matched_gt: list[np.ndarray] = []

            for fi in range(n_rgb):
                g_f = gen_float[fi]
                r_f = gt_rgb_seq[fi]
                if g_f.shape != r_f.shape:
                    continue
                matched_gen.append(g_f)
                matched_gt.append(r_f)
                psnr_vals.append(float(psnr_db(g_f, r_f)))
                ssim_vals.append(float(ssim(g_f, r_f)))
                de00_vals.append(float(ciede2000(g_f, r_f)))
                lpips_vals.append(float(lpips(g_f, r_f)))
                if gt_mask_seq is not None:
                    gt_m = (
                        gt_mask_seq[min(fi, gt_mask_seq.shape[0] - 1)]
                        if gt_mask_seq.ndim == 3
                        else gt_mask_seq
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
                gen_arr = np.stack(matched_gen, axis=0)
                gt_arr = np.stack(matched_gt, axis=0)
                metrics["dino_cosine_sim"] = float(
                    dino_cosine_sim(
                        gen_arr,
                        gt_arr,
                        strict_neural_features=strict_neural_features,
                    )
                )
                metrics["lpips_vgg"] = float(
                    lpips_vgg(
                        gen_arr,
                        gt_arr,
                        strict_neural_features=strict_neural_features,
                    )
                )
                if gen_arr.shape[0] >= 2:
                    real_clips = _split_video_into_clips(gt_arr)
                    gen_clips = _split_video_into_clips(gen_arr)
                    if len(real_clips) >= 2 and len(gen_clips) >= 2:
                        fvd_res = compute_fvd_from_videos(
                            real_clips,
                            gen_clips,
                            strict_neural_features=strict_neural_features,
                        )
                        metrics["fvd"] = float(fvd_res.value)
                        metrics["fvd_is_proxy"] = 1.0 if fvd_res.is_proxy_metric else 0.0

    pred_depth = _try_load_npy(frames_dir / "depth.npy")
    if pred_depth is None:
        pred_depth = _try_load_npy(bundle_dir / "depth.npy")

    pred_normals = _try_load_npy(frames_dir / "normals.npy")
    if pred_normals is None:
        pred_normals = _try_load_npy(bundle_dir / "normals.npy")

    pred_flow = _try_load_npy(bundle_dir / "motion_vectors.npy")
    if pred_flow is None:
        pred_flow = _try_load_npy(bundle_dir / "flow.npy")

    pred_albedo = _try_load_npy(bundle_dir / "albedo.npy")

    # Process all frames for depth and normal metrics (not just first)
    if gt_depth_seq is not None and pred_depth is not None:
        from synapse.metrics.fgpp_fidelity import depth_rmse_m, scale_invariant_depth_error

        n_depth = min(
            gt_depth_seq.shape[0] if gt_depth_seq.ndim == 3 else 1,
            pred_depth.shape[0] if pred_depth.ndim == 3 else 1,
        )
        depth_errors: list[float] = []
        si_errors: list[float] = []
        for fi in range(n_depth):
            gt_d = gt_depth_seq[fi] if gt_depth_seq.ndim == 3 else gt_depth_seq
            p_d = pred_depth[fi] if pred_depth.ndim == 3 else pred_depth
            if gt_d.shape == p_d.shape:
                depth_errors.append(float(depth_rmse_m(p_d, gt_d)))
                si_errors.append(float(scale_invariant_depth_error(p_d, gt_d)))
        if depth_errors:
            metrics["depth_rmse_m"] = float(np.mean(depth_errors))
        if si_errors:
            metrics["scale_invariant_depth_error"] = float(np.mean(si_errors))

    if gt_normals_seq is not None and pred_normals is not None:
        from synapse.metrics.fgpp_fidelity import normal_angular_error_deg

        n_norm = min(
            gt_normals_seq.shape[0] if gt_normals_seq.ndim == 4 else 1,
            pred_normals.shape[0] if pred_normals.ndim == 4 else 1,
        )
        normal_errors: list[float] = []
        for fi in range(n_norm):
            gt_n = gt_normals_seq[fi] if gt_normals_seq.ndim == 4 else gt_normals_seq
            p_n = pred_normals[fi] if pred_normals.ndim == 4 else pred_normals
            if p_n.shape == gt_n.shape:
                normal_errors.append(float(normal_angular_error_deg(p_n, gt_n)))
        if normal_errors:
            metrics["normal_angular_error_deg"] = float(np.mean(normal_errors))

    if gt_mv_seq is not None and pred_flow is not None:
        from synapse.metrics.fgpp_fidelity import flow_endpoint_error_px

        n_flow = min(
            gt_mv_seq.shape[0] if gt_mv_seq.ndim == 4 else 1,
            pred_flow.shape[0] if pred_flow.ndim == 4 else 1,
        )
        flow_errors: list[float] = []
        for fi in range(n_flow):
            gt_f = gt_mv_seq[fi] if gt_mv_seq.ndim == 4 else gt_mv_seq
            p_f = pred_flow[fi] if pred_flow.ndim == 4 else pred_flow
            if p_f.shape == gt_f.shape:
                flow_errors.append(float(flow_endpoint_error_px(p_f, gt_f)))
        if flow_errors:
            metrics["flow_endpoint_error_px"] = float(np.mean(flow_errors))

    if gt_albedo_seq is not None and pred_albedo is not None:
        from synapse.metrics.roundtrip import albedo_delta_e00

        n_alb = min(
            gt_albedo_seq.shape[0] if gt_albedo_seq.ndim == 4 else 1,
            pred_albedo.shape[0] if pred_albedo.ndim == 4 else 1,
        )
        alb_errors: list[float] = []
        for fi in range(n_alb):
            gt_a = gt_albedo_seq[fi] if gt_albedo_seq.ndim == 4 else gt_albedo_seq
            p_a = pred_albedo[fi] if pred_albedo.ndim == 4 else pred_albedo
            if p_a.shape == gt_a.shape:
                alb_errors.append(float(albedo_delta_e00(p_a, gt_a, input_space="linear")))
        if alb_errors:
            metrics["albedo_delta_e00"] = float(np.mean(alb_errors))

    if gt_mask_seq is not None and gen_frames is not None:
        from synapse.metrics.fgpp_fidelity import silhouette_iou

        n_mask = min(
            gt_mask_seq.shape[0] if gt_mask_seq.ndim == 3 else 1,
            gen_frames.shape[0] if gen_frames.ndim == 4 else 0,
        )
        iou_scores: list[float] = []
        for fi in range(n_mask):
            gt_m = gt_mask_seq[fi] if gt_mask_seq.ndim == 3 else gt_mask_seq
            gen_f = gen_frames[fi]
            pred_mask = np.mean(gen_f, axis=-1) > 20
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
    # Fail-closed: gate passes only when metrics were measured, thresholds passed,
    # and (under strict coverage) zero required profile metrics are missing.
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
    reeval_path.write_text(
        json.dumps(result, indent=2, default=str),
        encoding="utf-8",
    )
    comparison_path = metrics_dir / "comparison.json"
    if not comparison_path.is_file():
        comparison_path.write_text(
            json.dumps(result, indent=2, default=str),
            encoding="utf-8",
        )

    return result


def _elapsed_ms(start: float) -> float:
    """Return elapsed milliseconds since *start*."""
    return (time.perf_counter() - start) * 1000.0


def _compute_metrics(
    fgpp_frames: list[Any],
    video_result: Any,
    mesh: Any | None = None,
    tier: Any | None = None,
    *,
    strict_neural_features: bool = False,
) -> dict[str, float]:
    """Compute all available fidelity metrics across all 4 benchmark tracks.

    Parameters
    ----------
    fgpp_frames:
        List of ``FGPPFrame`` ground truth frames.
    video_result:
        ``VideoResult`` from the adapter.
    mesh:
        Optional scenario GT 3D mesh for geometry roundtrip metrics
        (``chamfer_mm``, ``f_score_1mm``, ``f_score_5mm``).
    tier:
        Optional scenario tier (used for tier-aware kinematic/geometry context).
    strict_neural_features:
        When ``True``, requires pretrained neural backbones (DINOv2, VGG16 LPIPS,
        torchvision R3D-18 FVD) and raises
        :class:`~synapse.errors.BackendUnavailableError` (exit 30) if missing.

    Returns
    -------
    dict[str, float]
        Mapping of metric name to measured value.
    """
    from synapse.metrics.fgpp_fidelity import (
        depth_rmse_m,
        flow_endpoint_error_px,
        normal_angular_error_deg,
        scale_invariant_depth_error,
        silhouette_iou,
    )
    from synapse.metrics.image_quality import (
        ciede2000,
        lpips,
        psnr_db,
        ssim,
    )
    from synapse.metrics.perceptual import dino_cosine_sim, lpips_vgg
    from synapse.metrics.roundtrip import albedo_delta_e00
    from synapse.metrics.temporal import (
        compute_fvd_from_videos,
        flicker_score,
        temporal_warp_error,
    )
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
        mvs_list = []
        for f in fgpp_frames[1:n_frames]:
            mv = getattr(f, "motion_vector", None)
            if mv is not None:
                mvs_list.append(mv)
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

    border_de_scores: list[float] = []

    for i in range(n_frames):
        gt = fgpp_frames[i]
        gen_f = gen_float[i]  # [H, W, 3]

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
                normal_errors.append(
                    normal_angular_error_deg(pred_n, gt_n, valid_mask=norm_mask),
                )

        if getattr(gt, "base_color", None) is not None and pred_albedo_seq is not None:
            gt_alb = np.asarray(gt.base_color, dtype=np.float32)
            pred_alb_arr = np.asarray(pred_albedo_seq)
            pred_alb = (
                pred_alb_arr[i]
                if pred_alb_arr.ndim == 4 and i < pred_alb_arr.shape[0]
                else (pred_alb_arr if pred_alb_arr.ndim == 3 else None)
            )
            if pred_alb is not None and pred_alb.shape == gt_alb.shape:
                alb_mask = None
                if gt.cryptomatte_id is not None and np.any(gt.cryptomatte_id > 0):
                    alb_mask = gt.cryptomatte_id > 0
                albedo_errors.append(
                    float(
                        albedo_delta_e00(
                            pred_alb,
                            gt_alb,
                            mask=alb_mask,
                            input_space="linear",
                        )
                    )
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
                                gen_f,
                                gt_srgb,
                                mask=m_fg,
                                ring_width=16,
                                input_space="srgb",
                            )
                        )

    # Flow endpoint error alignment: support [T-1, H, W, 2] (frames 1..T-1) or [T, H, W, 2]
    if pred_flow_seq is not None:
        pred_flow_arr = np.asarray(pred_flow_seq, dtype=np.float32)
        if pred_flow_arr.ndim == 3:
            pred_flow_arr = pred_flow_arr[np.newaxis, ...]
        if pred_flow_arr.ndim == 4:
            if pred_flow_arr.shape[0] == n_frames - 1 and n_frames >= 2:
                gt_flow_frames = fgpp_frames[1:n_frames]
            else:
                gt_flow_frames = fgpp_frames[: min(n_frames, pred_flow_arr.shape[0])]
            for fi, gt_f in enumerate(gt_flow_frames):
                gt_mv = getattr(gt_f, "motion_vector", None)
                if gt_mv is None or fi >= pred_flow_arr.shape[0]:
                    continue
                gt_mv_arr = np.asarray(gt_mv, dtype=np.float32)
                p_mv_arr = pred_flow_arr[fi]
                if gt_mv_arr.shape == p_mv_arr.shape:
                    f_mask = None
                    if gt_f.cryptomatte_id is not None and np.any(gt_f.cryptomatte_id > 0):
                        f_mask = gt_f.cryptomatte_id > 0
                    flow_errors.append(
                        float(flow_endpoint_error_px(p_mv_arr, gt_mv_arr, valid_mask=f_mask))
                    )

    if depth_errors:
        metrics["depth_rmse_m"] = float(np.mean(depth_errors))
    if si_depth_errors:
        metrics["scale_invariant_depth_error"] = float(np.mean(si_depth_errors))
    if normal_errors:
        metrics["normal_angular_error_deg"] = float(np.mean(normal_errors))
    if flow_errors:
        metrics["flow_endpoint_error_px"] = float(np.mean(flow_errors))
    if albedo_errors:
        metrics["albedo_delta_e00"] = float(np.mean(albedo_errors))
    if iou_scores:
        metrics["silhouette_iou"] = float(np.mean(iou_scores))
    if psnr_scores:
        metrics["psnr_db"] = float(np.mean(psnr_scores))
    if ssim_scores:
        metrics["ssim"] = float(np.mean(ssim_scores))
    if de00_scores:
        metrics["ciede2000"] = float(np.mean(de00_scores))
    if border_de_scores:
        metrics["border_ring_ciede2000"] = float(np.mean(border_de_scores))
        metrics["style_color_de"] = metrics["border_ring_ciede2000"]
    elif de00_scores:
        mean_de = float(np.mean(de00_scores))
        metrics["border_ring_ciede2000"] = mean_de
        metrics["style_color_de"] = mean_de
    if lpips_scores:
        metrics["lpips"] = float(np.mean(lpips_scores))

    # --- Perceptual (DINOv2, LPIPS-VGG) & Video Distribution (FVD) ----
    if matched_gen_rgb:
        gen_rgb_arr = np.stack(matched_gen_rgb, axis=0)
        gt_rgb_arr = np.stack(matched_gt_rgb, axis=0)
        metrics["dino_cosine_sim"] = float(
            dino_cosine_sim(
                gen_rgb_arr,
                gt_rgb_arr,
                strict_neural_features=strict_neural_features,
            )
        )
        metrics["lpips_vgg"] = float(
            lpips_vgg(
                gen_rgb_arr,
                gt_rgb_arr,
                strict_neural_features=strict_neural_features,
            )
        )
        if gen_rgb_arr.shape[0] >= 2:
            real_clips = _split_video_into_clips(gt_rgb_arr)
            gen_clips = _split_video_into_clips(gen_rgb_arr)
            if len(real_clips) >= 2 and len(gen_clips) >= 2:
                fvd_res = compute_fvd_from_videos(
                    real_clips,
                    gen_clips,
                    strict_neural_features=strict_neural_features,
                )
                metrics["fvd"] = float(fvd_res.value)
                metrics["fvd_is_proxy"] = 1.0 if fvd_res.is_proxy_metric else 0.0

    # --- Style / light direction estimation (consistent float32 [0,1] scale) ---
    pred_style: Any | None = None
    try:
        from synapse.style import extract_style_optical

        # Always pass consistent float32 [0, 1] frames (avoid uint8 vs float mismatch)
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
                gt_srgb_frames_for_style = []
                for f_gt in fgpp_frames[: min(n_frames, 8)]:
                    if f_gt.direct_radiance is not None:
                        rad = np.asarray(f_gt.direct_radiance, dtype=np.float32)
                        srgb = np.clip(linear_to_srgb(rad), 0.0, 1.0)
                        gt_srgb_frames_for_style.append(srgb.astype(np.float32))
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


def _load_array_dir(dir_path: Path) -> np.ndarray | None:
    """Load frames from a directory of NPY or PNG files.

    Returns ``[T, H, W, 3]`` uint8 or ``None``.
    """
    if not dir_path.is_dir():
        return None

    npy_files = sorted(dir_path.glob("*.npy"))
    if npy_files:
        arrays = [np.load(str(f)) for f in npy_files]
        if arrays:
            return np.stack(arrays, axis=0)

    png_files = sorted(dir_path.glob("*.png"))
    if png_files:
        frames = []
        for p in png_files:
            try:
                from PIL import Image  # lazy import

                img = Image.open(str(p)).convert("RGB")
                frames.append(np.asarray(img, dtype=np.uint8))
            except ImportError:
                return None
        if frames:
            return np.stack(frames, axis=0)

    return None


def _try_load_npy(path: Path) -> np.ndarray | None:
    """Load a NumPy file if it exists, else ``None``."""
    if path.is_file():
        return np.asarray(np.load(str(path)))
    return None


_EXR_CHANNEL_ATTR_MAP: dict[str, str] = {
    "depth": "depth",
    "cameralineardepth.z": "depth",
    "world_normal": "world_normal",
    "normals": "world_normal",
    "normal": "world_normal",
    "worldnormal": "world_normal",
    "motion_vector": "motion_vector",
    "motion_vectors": "motion_vector",
    "motionvector": "motion_vector",
    "cryptomatte_id": "cryptomatte_id",
    "cryptomatte.id": "cryptomatte_id",
    "mask": "cryptomatte_id",
    "base_color": "base_color",
    "basecolor": "base_color",
    "direct_radiance": "direct_radiance",
    "directradiance": "direct_radiance",
    "roughness_metallic": "roughness_metallic",
    "roughnessmetallic": "roughness_metallic",
}


def _try_load_exr_sequence(fgpp_dir: Path, channel_prefix: str) -> np.ndarray | None:
    """Try loading a channel sequence from an FGPP directory.

    Checks for a real OpenEXR FGPP sequence (``*.exr`` + ``metadata.json``)
    first via :func:`synapse.fgpp.import_fgpp`, and falls back to ``.npy``
    slices ONLY when no ``.exr`` sequence exists in *fgpp_dir*.
    """
    if not fgpp_dir.is_dir():
        return None

    has_exr_seq = any(fgpp_dir.glob("*.exr")) and (fgpp_dir / "metadata.json").is_file()
    if has_exr_seq:
        channel_key = channel_prefix.strip().lower()
        attr_name = _EXR_CHANNEL_ATTR_MAP.get(channel_key)
        if attr_name is None:
            logger.debug("Unknown FGPP EXR channel alias '%s'", channel_prefix)
            return None

        try:
            from synapse.fgpp import FGPPSequence, import_fgpp

            loaded = import_fgpp(fgpp_dir, lazy=False)
            seq_frames = loaded.frames if isinstance(loaded, FGPPSequence) else list(loaded)
        except Exception as exc:
            logger.warning("Failed to load EXR FGPP sequence from '%s': %s", fgpp_dir, exc)
            return None

        exr_frames: list[np.ndarray] = []
        for frame in seq_frames:
            val = getattr(frame, attr_name, None)
            if val is None:
                continue
            arr = np.asarray(val)
            if channel_key == "mask":
                exr_frames.append(arr > 0)
            else:
                exr_frames.append(arr)

        if exr_frames:
            return np.stack(exr_frames, axis=0)
        return None

    npy_files = sorted(fgpp_dir.glob(f"{channel_prefix}_*.npy"))
    if not npy_files:
        sub_dir = fgpp_dir / channel_prefix
        if sub_dir.is_dir():
            npy_files = sorted(sub_dir.glob("*.npy"))

    if not npy_files:
        return None

    frames: list[np.ndarray] = []
    for npy_path in npy_files:
        try:
            data = np.load(str(npy_path))
            frames.append(np.asarray(data))
        except (OSError, ValueError) as exc:
            logger.warning("Skipping unreadable FGPP frame '%s': %s", npy_path, exc)
            continue

    if frames:
        return np.stack(frames, axis=0)
    return None
