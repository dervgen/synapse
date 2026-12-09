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


def evaluate_bundle(
    bundle_dir: Path,
    profile: str = "track_b_video",
) -> dict[str, Any]:
    """Evaluate a pre-rendered InspectionBundle directory.

    Expected directory structure::

        bundle_dir/
            frames/ or generated/video_frames/  -- generated video frames (PNG or .npy)
            fgpp/      -- ground truth FGPP depth/normal .npy files
            metadata.json

    Parameters
    ----------
    bundle_dir:
        Path to the bundle directory.
    profile:
        Quality gate profile name (default ``"track_b_video"``).

    Returns
    -------
    dict
        Measured metrics dictionary.  Also writes
        ``metrics/reeval_comparison.json`` into *bundle_dir*.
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

    # --- Compute available metrics ------------------------------------
    metrics: dict[str, float] = {}

    if gen_frames is not None and gen_frames.ndim == 4:
        from synapse.metrics.temporal import flicker_score

        gen_float = gen_frames.astype(np.float32) / 255.0
        metrics["flicker_score"] = flicker_score(gen_float)

    pred_depth = _try_load_npy(frames_dir / "depth.npy")
    if pred_depth is None:
        pred_depth = _try_load_npy(bundle_dir / "depth.npy")

    pred_normals = _try_load_npy(frames_dir / "normals.npy")
    if pred_normals is None:
        pred_normals = _try_load_npy(bundle_dir / "normals.npy")

    # Process all frames for depth and normal metrics (not just first)
    if gt_depth_seq is not None and pred_depth is not None:
        from synapse.metrics.fgpp_fidelity import depth_rmse_m

        n_depth = min(
            gt_depth_seq.shape[0] if gt_depth_seq.ndim == 3 else 1,
            pred_depth.shape[0] if pred_depth.ndim == 3 else 1,
        )
        depth_errors: list[float] = []
        for fi in range(n_depth):
            gt_d = gt_depth_seq[fi] if gt_depth_seq.ndim == 3 else gt_depth_seq
            p_d = pred_depth[fi] if pred_depth.ndim == 3 else pred_depth
            if gt_d.shape == p_d.shape:
                depth_errors.append(float(depth_rmse_m(p_d, gt_d)))
        if depth_errors:
            metrics["depth_rmse_m"] = float(np.mean(depth_errors))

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

    # --- Gate evaluation ----------------------------------------------
    from synapse.metrics.profiles import (
        _PROFILES,
        METRIC_ALIASES,
        GateProfileName,
        _normalize_profile_name,
        evaluate_gate,
    )

    norm_profile = _normalize_profile_name(cast(GateProfileName, profile))

    # Build required_keys from profile, resolving aliases so measured
    # metrics under alias names (e.g. "style_color_de") are matched.
    resolved_metrics = set(metrics.keys())
    for alias, canonical in METRIC_ALIASES.items():
        if alias in resolved_metrics:
            resolved_metrics.add(canonical)
        if canonical in resolved_metrics:
            resolved_metrics.add(alias)

    required_keys = [k for k in _PROFILES[norm_profile] if k in resolved_metrics]
    gate = evaluate_gate(
        measured=metrics,
        profile=norm_profile,
        required_keys=required_keys,
    )
    # Fail-closed: gate passes only when at least some metrics were measured
    gate_passed = gate.passed and len(metrics) > 0
    metrics["gate_passed"] = float(gate_passed)

    # --- Write non-destructive reeval_comparison.json & comparison.json ---
    metrics_dir = bundle_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reeval_path = metrics_dir / "reeval_comparison.json"
    reeval_path.write_text(
        json.dumps(metrics, indent=2, default=str),
        encoding="utf-8",
    )
    comparison_path = metrics_dir / "comparison.json"
    if not comparison_path.is_file():
        comparison_path.write_text(
            json.dumps(metrics, indent=2, default=str),
            encoding="utf-8",
        )

    return metrics


def _elapsed_ms(start: float) -> float:
    """Return elapsed milliseconds since *start*."""
    return (time.perf_counter() - start) * 1000.0


def _compute_metrics(
    fgpp_frames: list[Any],
    video_result: Any,
    mesh: Any | None = None,
    tier: Any | None = None,
) -> dict[str, float]:
    """Compute all available fidelity metrics.

    Parameters
    ----------
    fgpp_frames:
        List of ``FGPPFrame`` ground truth frames.
    video_result:
        ``VideoResult`` from the adapter.
    mesh:
        Optional scenario 3D mesh for geometry metrics.
    tier:
        Optional scenario tier.

    Returns
    -------
    dict[str, float]
        Mapping of metric name to measured value.
    """
    from synapse.metrics.fgpp_fidelity import (
        depth_rmse_m,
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
    from synapse.metrics.temporal import flicker_score, temporal_warp_error
    from synapse.style.aces_color import linear_to_srgb

    _ = (mesh, tier)
    metrics: dict[str, float] = {}
    gen_frames = video_result.frames_srgb_u8  # [T, H, W, 3] uint8

    n_frames = min(len(fgpp_frames), gen_frames.shape[0])
    if n_frames == 0:
        return metrics

    # --- Temporal: flicker score & warp error (needs float32 [0,1]) ---
    gen_float = gen_frames[:n_frames].astype(np.float32) / 255.0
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
    iou_scores: list[float] = []
    psnr_scores: list[float] = []
    ssim_scores: list[float] = []
    de00_scores: list[float] = []
    lpips_scores: list[float] = []

    pred_depth_seq = getattr(video_result, "depth", None)
    if pred_depth_seq is None and isinstance(video_result.metadata, dict):
        pred_depth_seq = video_result.metadata.get("depth")

    pred_normal_seq = getattr(video_result, "world_normal", None)
    if pred_normal_seq is None and isinstance(video_result.metadata, dict):
        pred_normal_seq = video_result.metadata.get("world_normal")
        if pred_normal_seq is None:
            pred_normal_seq = video_result.metadata.get("normals")

    border_de_scores: list[float] = []

    for i in range(n_frames):
        gt = fgpp_frames[i]
        gen_f = gen_float[i]  # [H, W, 3]

        if gt.depth is not None and pred_depth_seq is not None:
            gt_depth = gt.depth.astype(np.float32)
            pred_d = np.asarray(pred_depth_seq[i], dtype=np.float32)
            if gt_depth.shape == pred_d.shape:
                depth_mask = gt_depth > 0
                if gt.cryptomatte_id is not None:
                    depth_mask = depth_mask & (gt.cryptomatte_id > 0)
                depth_errors.append(depth_rmse_m(pred_d, gt_depth, valid_mask=depth_mask))
                si_depth_errors.append(scale_invariant_depth_error(pred_d, gt_depth))

        if gt.world_normal is not None and pred_normal_seq is not None:
            gt_n = gt.world_normal.astype(np.float32)
            pred_n = np.asarray(pred_normal_seq[i], dtype=np.float32)
            if gt_n.shape == pred_n.shape:
                norm_mask = np.linalg.norm(gt_n, axis=-1) > 1e-4
                if gt.cryptomatte_id is not None:
                    norm_mask = norm_mask & (gt.cryptomatte_id > 0)
                normal_errors.append(
                    normal_angular_error_deg(pred_n, gt_n, valid_mask=norm_mask),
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

    if depth_errors:
        metrics["depth_rmse_m"] = float(np.mean(depth_errors))
    if si_depth_errors:
        metrics["scale_invariant_depth_error"] = float(np.mean(si_depth_errors))
    if normal_errors:
        metrics["normal_angular_error_deg"] = float(np.mean(normal_errors))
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

    # --- Style / light direction estimation (real computation) ---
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
                        gt_srgb_frames_for_style.append((srgb * 255.0).astype(np.uint8))
                if gt_srgb_frames_for_style:
                    gt_srgb_arr = np.stack(gt_srgb_frames_for_style, axis=0)
                    gt_style = extract_style_fgpp_intrinsic(gt_srgb_arr, fgpp_seq_for_style)
                    gt_ld = np.asarray(gt_style.key_light_dir_world, dtype=np.float64)
            except (ImportError, ValueError, TypeError, RuntimeError) as exc:
                logger.warning("GT light direction extraction failed: %s", exc)

        if gt_ld is not None:
            pred_ld: np.ndarray | None = None
            try:
                from synapse.style import extract_style_optical

                gen_u8 = (np.clip(gen_float, 0.0, 1.0) * 255.0).astype(np.uint8)
                pred_style = extract_style_optical(gen_u8)
                pred_ld = np.asarray(pred_style.key_light_dir_world, dtype=np.float64)
            except (ValueError, TypeError, RuntimeError) as exc:
                logger.warning("Generated light direction extraction failed: %s", exc)
                pred_ld = None
            if pred_ld is not None:
                metrics["light_dir_error_deg"] = float(light_dir_error_deg(pred_ld, gt_ld))
            else:
                metrics["light_dir_error_deg"] = float("nan")
    except (ImportError, ValueError, TypeError, RuntimeError) as exc:
        logger.debug("light_dir_error_deg computation failed: %s", exc)

    try:
        from synapse.style import extract_style_optical

        style_desc = extract_style_optical(gen_float)
        if hasattr(style_desc, "color_temp_kelvin"):
            metrics["style_color_temp"] = float(style_desc.color_temp_kelvin)
    except (ImportError, ValueError, TypeError, RuntimeError) as exc:
        logger.debug("extract_style_optical unavailable or failed: %s", exc)

    # --- Geometry & Kinematic metrics (real computation only on output mesh) ---
    out_mesh = getattr(video_result, "reconstructed_mesh", None) or getattr(
        video_result, "mesh", None
    )
    if out_mesh is not None and hasattr(out_mesh, "faces") and len(out_mesh.faces) > 0:
        from synapse.metrics.roundtrip import _is_mesh_watertight

        is_wt = _is_mesh_watertight(out_mesh.faces)
        metrics["watertight_pct"] = 100.0 if is_wt else 0.0

        edges_count: dict[tuple[int, int], int] = defaultdict(int)
        for poly in out_mesh.faces:
            n_v = len(poly)
            for vi in range(n_v):
                u, w_idx = int(poly[vi]), int(poly[(vi + 1) % n_v])
                k = (min(u, w_idx), max(u, w_idx))
                edges_count[k] += 1
        non_manifold = sum(1 for c in edges_count.values() if c != 2)
        metrics["non_manifold_edges"] = float(non_manifold)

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
