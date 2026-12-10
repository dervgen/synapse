"""Pluggable classical & neural pre-processing stages for ReconBench-v1 (PR-RB07).

Tier-2 domain module defining ``ReconStageContext``, ``PreprocessStage``, and
``PREPROCESS_REGISTRY`` covering:

- **Classical CV (7 stages)**: ``alpha_crop_center`` (with exact pinhole intrinsics
  update), ``bg_chroma_flood``, ``d65_exposure_norm``, ``clahe_clay_enhance``,
  ``bilateral_denoise``, ``video_sharp_keyframe``, ``pose_noise_inject``.
- **Neural / Serving Adapters (5 stages)**: ``rembg_birefnet``, ``sam2_mask``,
  ``mv_expand_zero123``, ``sr_upscale_2x`` (fail-closed exit ``30`` without backend),
  and ``intrinsic_delight_pre``.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.metrics.recon_fidelity import ShadingMode, TopologyPolicyMode


@dataclass
class ReconStageContext:
    """Mutable pipeline state flowing through ``Pre -> Recon -> Post`` stages."""

    asset_id: str
    views_rgba: list[np.ndarray]
    camera_rig: dict[str, Any]
    topology_policy: TopologyPolicyMode = "strict"
    shading_mode: ShadingMode = "clay_matte"
    is_humanoid: bool = False
    is_symmetric_x: bool = False
    video_path: Path | None = None
    aux_depths: list[np.ndarray] | None = None
    aux_normals: list[np.ndarray] | None = None
    mesh_path: Path | None = None
    mesh_vertices: np.ndarray | None = None
    mesh_faces: np.ndarray | None = None
    blueprint_pack_path: Path | None = None
    blueprint_sdf_volume: np.ndarray | None = None
    blueprint_topology_guides: dict[str, Any] | None = None
    stage_timings_sec: dict[str, float] = field(default_factory=dict)
    stage_metadata: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> ReconStageContext:
        return ReconStageContext(
            asset_id=self.asset_id,
            views_rgba=[v.copy() for v in self.views_rgba],
            camera_rig=copy.deepcopy(self.camera_rig),
            topology_policy=self.topology_policy,
            shading_mode=self.shading_mode,
            is_humanoid=self.is_humanoid,
            is_symmetric_x=self.is_symmetric_x,
            video_path=self.video_path,
            aux_depths=[d.copy() for d in self.aux_depths] if self.aux_depths is not None else None,
            aux_normals=(
                [n.copy() for n in self.aux_normals] if self.aux_normals is not None else None
            ),
            mesh_path=self.mesh_path,
            mesh_vertices=self.mesh_vertices.copy() if self.mesh_vertices is not None else None,
            mesh_faces=self.mesh_faces.copy() if self.mesh_faces is not None else None,
            blueprint_pack_path=self.blueprint_pack_path,
            blueprint_sdf_volume=(
                self.blueprint_sdf_volume.copy() if self.blueprint_sdf_volume is not None else None
            ),
            blueprint_topology_guides=(
                copy.deepcopy(self.blueprint_topology_guides)
                if self.blueprint_topology_guides is not None
                else None
            ),
            stage_timings_sec=dict(self.stage_timings_sec),
            stage_metadata=copy.deepcopy(self.stage_metadata),
        )


PreprocessFn = Callable[[ReconStageContext, dict[str, Any]], ReconStageContext]


def _resize_nearest_rgba(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w = img.shape[:2]
    if in_h == out_h and in_w == out_w:
        return img.copy()
    ys = np.clip(np.floor((np.arange(out_h) + 0.5) * in_h / out_h).astype(np.int64), 0, in_h - 1)
    xs = np.clip(np.floor((np.arange(out_w) + 0.5) * in_w / out_w).astype(np.int64), 0, in_w - 1)
    return img[np.ix_(ys, xs)].copy()


def _stage_alpha_crop_center(ctx: ReconStageContext, params: dict[str, Any]) -> ReconStageContext:
    """Crop foreground alpha bbox with target fill ratio & analytically update pinhole intrinsics."""
    fill_ratio = float(params.get("fill_ratio", 0.85))
    fill_ratio = float(np.clip(fill_ratio, 0.3, 0.98))

    intr = ctx.camera_rig.get("intrinsics", {})
    base_fx = float(intr.get("fx", 100.0))
    base_fy = float(intr.get("fy", 100.0))
    base_cx = float(intr.get("cx", 0.0))
    base_cy = float(intr.get("cy", 0.0))
    views_meta = ctx.camera_rig.get("views", [])

    new_views: list[np.ndarray] = []
    per_view_intr: list[dict[str, float]] = []

    for idx, rgba in enumerate(ctx.views_rgba):
        h, w = rgba.shape[:2]
        v_meta = views_meta[idx] if idx < len(views_meta) else {}
        fx = float(v_meta.get("fx", base_fx))
        fy = float(v_meta.get("fy", base_fy))
        cx = float(v_meta.get("cx", base_cx if base_cx > 0 else w * 0.5))
        cy = float(v_meta.get("cy", base_cy if base_cy > 0 else h * 0.5))

        mask = rgba[..., 3] > 127
        if not np.any(mask):
            new_views.append(rgba.copy())
            per_view_intr.append({"fx": fx, "fy": fy, "cx": cx, "cy": cy})
            continue

        ys, xs = np.nonzero(mask)
        y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
        x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
        box_h = max(y1 - y0, 1)
        box_w = max(x1 - x0, 1)
        side = max(box_h, box_w) / fill_ratio
        crop_side = max(round(side), 4)

        mid_x = 0.5 * (x0 + x1)
        mid_y = 0.5 * (y0 + y1)
        left = round(mid_x - 0.5 * crop_side)
        top = round(mid_y - 0.5 * crop_side)

        # Copy valid overlap into a padded square canvas
        canvas = np.zeros((crop_side, crop_side, 4), dtype=np.uint8)
        canvas[..., :3] = 40
        src_x0 = max(0, left)
        src_y0 = max(0, top)
        src_x1 = min(w, left + crop_side)
        src_y1 = min(h, top + crop_side)
        dst_x0 = src_x0 - left
        dst_y0 = src_y0 - top
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        if src_x1 > src_x0 and src_y1 > src_y0:
            canvas[dst_y0:dst_y1, dst_x0:dst_x1] = rgba[src_y0:src_y1, src_x0:src_x1]

        resized = _resize_nearest_rgba(canvas, h, w)
        sx = float(w) / float(crop_side)
        sy = float(h) / float(crop_side)
        new_fx = fx * sx
        new_fy = fy * sy
        new_cx = (cx - float(left)) * sx
        new_cy = (cy - float(top)) * sy

        new_views.append(resized)
        upd = {
            "fx": new_fx,
            "fy": new_fy,
            "cx": new_cx,
            "cy": new_cy,
            "crop_left": float(left),
            "crop_top": float(top),
            "crop_sx": sx,
            "crop_sy": sy,
        }
        per_view_intr.append(upd)
        if idx < len(views_meta) and isinstance(views_meta[idx], dict):
            views_meta[idx].update(upd)

    ctx.views_rgba = new_views
    ctx.stage_metadata["alpha_crop_center"] = {
        "view_count": len(new_views),
        "per_view_intrinsics": per_view_intr,
    }
    return ctx


def _stage_bg_chroma_flood(ctx: ReconStageContext, params: dict[str, Any]) -> ReconStageContext:
    """Estimate foreground alpha from border background color when alpha is opaque."""
    tol = float(params.get("color_tol", 12.0))
    out: list[np.ndarray] = []
    for rgba in ctx.views_rgba:
        arr = rgba.copy()
        rgb = arr[..., :3].astype(np.float32)
        border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(rgb - bg[np.newaxis, np.newaxis, :], axis=-1)
        fg = dist > tol
        arr[..., 3] = np.where(fg, 255, 0).astype(np.uint8)
        out.append(arr)
    ctx.views_rgba = out
    return ctx


def _stage_d65_exposure_norm(ctx: ReconStageContext, params: dict[str, Any]) -> ReconStageContext:
    """Normalize foreground luminance median to target neutral D65 mid-tone."""
    target_luma = float(params.get("target_luma", 165.0))
    out: list[np.ndarray] = []
    gains: list[float] = []
    for rgba in ctx.views_rgba:
        arr = rgba.copy()
        mask = arr[..., 3] > 127
        if np.any(mask):
            fg = arr[..., :3][mask].astype(np.float32)
            med = max(float(np.median(fg)), 1.0)
            gain = float(np.clip(target_luma / med, 0.5, 2.0))
            scaled = np.clip(arr[..., :3].astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
            arr[..., :3] = np.where(mask[..., np.newaxis], scaled, arr[..., :3])
            gains.append(round(gain, 4))
        out.append(arr)
    ctx.views_rgba = out
    ctx.stage_metadata["d65_exposure_norm"] = {"gains": gains}
    return ctx


def _stage_clahe_clay_enhance(ctx: ReconStageContext, params: dict[str, Any]) -> ReconStageContext:
    """Enhance subtle clay shading gradients via CLAHE (cv2) or vectorized NumPy local contrast."""
    clip_limit = float(params.get("clip_limit", 2.0))
    strength = float(params.get("strength", 0.35))
    out: list[np.ndarray] = []
    for rgba in ctx.views_rgba:
        arr = rgba.copy()
        mask = arr[..., 3] > 127
        if not np.any(mask):
            out.append(arr)
            continue
        try:
            import cv2

            lab = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
            lab[..., 0] = clahe.apply(lab[..., 0])
            enh = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        except ImportError:
            f_rgb = arr[..., :3].astype(np.float32)
            fg_mean = float(np.mean(f_rgb[mask]))
            enh = np.clip(fg_mean + (1.0 + strength) * (f_rgb - fg_mean), 0.0, 255.0).astype(
                np.uint8
            )
        arr[..., :3] = np.where(mask[..., np.newaxis], enh, arr[..., :3])
        out.append(arr)
    ctx.views_rgba = out
    return ctx


def _stage_bilateral_denoise(ctx: ReconStageContext, params: dict[str, Any]) -> ReconStageContext:
    """Edge-preserving bilateral denoise (cv2 or pure-NumPy 3x3 range-weighted filter)."""
    sigma_color = float(params.get("sigma_color", 25.0))
    out: list[np.ndarray] = []
    for rgba in ctx.views_rgba:
        arr = rgba.copy()
        try:
            import cv2

            arr[..., :3] = cv2.bilateralFilter(
                arr[..., :3], d=5, sigmaColor=sigma_color, sigmaSpace=5.0
            )
        except ImportError:
            src = arr[..., :3].astype(np.float32)
            padded = np.pad(src, ((1, 1), (1, 1), (0, 0)), mode="edge")
            acc = np.zeros_like(src)
            wsum = np.zeros((*src.shape[:2], 1), dtype=np.float32)
            inv2s = 1.0 / max(2.0 * sigma_color * sigma_color, 1e-4)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nb = padded[1 + dy : 1 + dy + src.shape[0], 1 + dx : 1 + dx + src.shape[1]]
                    diff2 = np.sum((nb - src) ** 2, axis=-1, keepdims=True)
                    w = np.exp(-diff2 * inv2s)
                    acc += w * nb
                    wsum += w
            arr[..., :3] = np.clip(acc / np.maximum(wsum, 1e-6), 0.0, 255.0).astype(np.uint8)
        out.append(arr)
    ctx.views_rgba = out
    return ctx


def _laplacian_sharpness(rgb: np.ndarray) -> float:
    gray = (
        0.299 * rgb[..., 0].astype(np.float64)
        + 0.587 * rgb[..., 1].astype(np.float64)
        + 0.114 * rgb[..., 2].astype(np.float64)
    )
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _stage_video_sharp_keyframe(
    ctx: ReconStageContext, params: dict[str, Any]
) -> ReconStageContext:
    """Select *max_views* sharpest keyframes distributed uniformly across orbit frames."""
    max_views = max(int(params.get("max_views", 8)), 1)
    n = len(ctx.views_rgba)
    if n <= max_views:
        ctx.stage_metadata["video_sharp_keyframe"] = {"selected_indices": list(range(n))}
        return ctx

    scores = [_laplacian_sharpness(v[..., :3]) for v in ctx.views_rgba]
    selected: list[int] = []
    bin_size = float(n) / float(max_views)
    for b in range(max_views):
        lo = math.floor(b * bin_size)
        hi = max(lo + 1, math.floor((b + 1) * bin_size))
        best = max(range(lo, min(hi, n)), key=lambda idx: scores[idx])
        selected.append(best)

    ctx.views_rgba = [ctx.views_rgba[i] for i in selected]
    views_meta = ctx.camera_rig.get("views")
    if isinstance(views_meta, list) and len(views_meta) == n:
        ctx.camera_rig["views"] = [views_meta[i] for i in selected]
        ctx.camera_rig["view_count"] = len(selected)
    ctx.stage_metadata["video_sharp_keyframe"] = {"selected_indices": selected}
    return ctx


def _stage_pose_noise_inject(ctx: ReconStageContext, params: dict[str, Any]) -> ReconStageContext:
    """Inject deterministic camera extrinsics perturbation for robustness ablations."""
    rot_std_deg = float(params.get("rot_std_deg", 1.5))
    trans_std_m = float(params.get("trans_std_m", 0.02))
    seed = int(params.get("seed", 42))
    rng = np.random.default_rng(seed)
    views_meta = ctx.camera_rig.get("views", [])
    for vm in views_meta:
        if isinstance(vm, dict) and "w2c" in vm:
            w2c = np.asarray(vm["w2c"], dtype=np.float64)
            ang = math.radians(float(rng.normal(0.0, rot_std_deg)))
            ca, sa = math.cos(ang), math.sin(ang)
            ry = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)
            w2c[:3, :3] = ry @ w2c[:3, :3]
            w2c[:3, 3] = w2c[:3, 3] + rng.normal(0.0, trans_std_m, size=3)
            vm["w2c"] = w2c.tolist()
    ctx.stage_metadata["pose_noise_inject"] = {
        "rot_std_deg": rot_std_deg,
        "trans_std_m": trans_std_m,
    }
    return ctx


def _stage_intrinsic_delight_pre(
    ctx: ReconStageContext, params: dict[str, Any]
) -> ReconStageContext:
    """Remove baked specular/shading bias on textured RGB views (no-op on neutral clay)."""
    if ctx.shading_mode != "textured_pbr" and not bool(params.get("force", False)):
        ctx.stage_metadata["intrinsic_delight_pre"] = {"skipped": True, "reason": ctx.shading_mode}
        return ctx
    # Vectorized soft-highlight rolloff & shading flattening in sRGB
    out: list[np.ndarray] = []
    for rgba in ctx.views_rgba:
        arr = rgba.copy()
        rgb = arr[..., :3].astype(np.float32) / 255.0
        compressed = np.tanh(rgb * 1.15) / math.tanh(1.15)
        arr[..., :3] = np.clip(compressed * 255.0, 0.0, 255.0).astype(np.uint8)
        out.append(arr)
    ctx.views_rgba = out
    ctx.stage_metadata["intrinsic_delight_pre"] = {"skipped": False}
    return ctx


def _make_neural_preprocess_stage(stage_id: str) -> PreprocessFn:
    def _fn(ctx: ReconStageContext, params: dict[str, Any]) -> ReconStageContext:
        transport = params.get("transport")
        if callable(transport):
            return transport(stage_id, ctx, params)  # type: ignore[no-any-return]
        raise BackendUnavailableError(
            f"Neural pre-processing stage '{stage_id}' requires a live GPU/serving transport.",
            agent_fix_hint=(
                f"Start dervgen_serving or pass a valid transport for '{stage_id}', "
                "or use classical pre-processing recipes (pre_classical / full_classical)."
            ),
        )

    return _fn


def _stage_blueprint_ortho_calibrate(
    ctx: ReconStageContext, params: dict[str, Any]
) -> ReconStageContext:
    from synapse.recon.blueprint.stages import stage_blueprint_ortho_calibrate

    return stage_blueprint_ortho_calibrate(ctx, params)


PREPROCESS_REGISTRY: dict[str, PreprocessFn] = {
    "alpha_crop_center": _stage_alpha_crop_center,
    "bg_chroma_flood": _stage_bg_chroma_flood,
    "d65_exposure_norm": _stage_d65_exposure_norm,
    "clahe_clay_enhance": _stage_clahe_clay_enhance,
    "bilateral_denoise": _stage_bilateral_denoise,
    "video_sharp_keyframe": _stage_video_sharp_keyframe,
    "pose_noise_inject": _stage_pose_noise_inject,
    "intrinsic_delight_pre": _stage_intrinsic_delight_pre,
    "blueprint_ortho_calibrate": _stage_blueprint_ortho_calibrate,
    "rembg_birefnet": _make_neural_preprocess_stage("rembg_birefnet"),
    "sam2_mask": _make_neural_preprocess_stage("sam2_mask"),
    "mv_expand_zero123": _make_neural_preprocess_stage("mv_expand_zero123"),
    "sr_upscale_2x": _make_neural_preprocess_stage("sr_upscale_2x"),
}


def run_preprocess_chain(
    ctx: ReconStageContext,
    stages: Sequence[str | dict[str, Any]],
    *,
    transport: Any | None = None,
) -> ReconStageContext:
    """Execute an ordered sequence of pre-processing stages with per-stage timing."""
    cur = ctx.clone()
    for spec in stages:
        if isinstance(spec, str):
            stage_id = spec
            params: dict[str, Any] = {}
        else:
            stage_id = str(spec["id"])
            params = dict(spec.get("params") or {})
        if stage_id not in PREPROCESS_REGISTRY:
            raise ContractValidationError(
                f"Unknown PreprocessStage '{stage_id}'. Valid: {sorted(PREPROCESS_REGISTRY)}",
                agent_fix_hint="Select registered stage IDs from PREPROCESS_REGISTRY.",
            )
        if transport is not None and "transport" not in params:
            params["transport"] = transport
        t0 = time.perf_counter()
        cur = PREPROCESS_REGISTRY[stage_id](cur, params)
        cur.stage_timings_sec[f"pre:{stage_id}"] = round(time.perf_counter() - t0, 5)
    return cur


__all__ = [
    "PREPROCESS_REGISTRY",
    "PreprocessFn",
    "ReconStageContext",
    "run_preprocess_chain",
]
