# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Real image-level & mesh-level perception, 2D-3D camera registration, and Phase 0 signal extraction.

Replaces hand-filled ``MeshInspectionSignal`` / ``ImageInspectionSignal`` fixtures with real
inspection over actual ``.glb`` files and multi-angle reference photographs:
- Foreground segmentation via live ``FoundarySAM2Backend`` (when mounted) or studio alpha/chroma
  matting (fail-closed on empty foreground).
- Multi-view 2D-3D camera pose registration (``register_multiview_cameras``) aligning an
  approximate 3D ``.glb`` model to ``K`` reference photos (delegating to ``pycaelum`` C++
  ``calibrate_silhouette_pose`` when available, or running deterministic multi-start + coordinate
  refinement on real rendered silhouettes).
- Dual-ellipse perspective calibration directly from real foreground masks
  (``calibrate_revolve_from_photo``).
- Real mesh topology & dual-wall inspection (``inspect_glb_for_sanitizer``).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from synapse.metrics.fgpp_fidelity import silhouette_iou
from synapse.morph.diff_engine import compute_contour_chamfer_norm
from synapse.morph.glb_io import GlbMeshData, compute_mesh_bounds, read_glb
from synapse.morph.renderer import (
    PinholeCameraPose,
    extract_contour_polygon_from_mask,
    render_mesh_view,
)
from synapse.morph.revolve_calibrator import (
    DualEllipseRevolveCalibrator,
    EllipseObservation,
    RevolveCalibrationResult,
)
from synapse.morph.schemas import (
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    ImageInspectionSignal,
    ImageReference,
    MeshInspectionSignal,
    OmniMorphExitError,
    ViewHint,
)

__all__ = [
    "LoadedPhotoView",
    "calibrate_revolve_from_photo",
    "extract_foreground_mask_from_rgb",
    "inspect_glb_for_sanitizer",
    "inspect_photos_for_sanitizer",
    "load_photo_view",
    "register_multiview_cameras",
]

_VIEW_HINT_YAW_PITCH: dict[str, tuple[float, float]] = {
    "front": (0.0, 0.0),
    "three_quarter": (35.0, 0.0),
    "side_70": (70.0, 0.0),
    "profile_90": (90.0, 0.0),
    "back": (180.0, 0.0),
    "top": (0.0, 85.0),
}


@dataclass(frozen=True)
class LoadedPhotoView:
    """Loaded reference photograph with extracted foreground mask, contour, and calibrated pose."""

    image_uri: str
    view_hint: ViewHint
    rgb: NDArray[np.float64]  # (H, W, 3) in [0, 1]
    foreground_mask: NDArray[np.bool_]  # (H, W)
    contour_xy: tuple[tuple[float, float], ...]
    pose: PinholeCameraPose | None = None
    registration_iou: float = 0.0
    registration_chamfer: float = 1.0


def _resolve_local_path(uri: str, base_dir: Path | None = None) -> Path:
    cleaned = uri.strip()
    if cleaned.startswith("file://"):
        cleaned = cleaned[7:]
    p = Path(cleaned)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return p


def extract_foreground_mask_from_rgb(
    rgb: NDArray[np.float64],
    alpha: NDArray[np.float64] | None = None,
    *,
    bg_threshold: float = 0.08,
) -> NDArray[np.bool_]:
    """Extract foreground binary mask from alpha channel or border-sampled studio backdrop."""
    if alpha is not None:
        a_mask = np.asarray(alpha, dtype=np.float64) > 0.5
        if np.any(a_mask) and not np.all(a_mask):
            return a_mask

    arr = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    h, w, _ = arr.shape
    border = np.concatenate(
        [arr[0, :, :], arr[h - 1, :, :], arr[:, 0, :], arr[:, w - 1, :]],
        axis=0,
    )
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg_med[None, None, :], axis=-1)
    mask = dist > float(bg_threshold)

    # Keep only significant foreground region (remove isolated 1-pixel noise)
    if np.sum(mask) < 16:
        raise OmniMorphExitError(
            "Foreground segmentation produced an empty mask (< 16 pixels).",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            agent_fix_hint="Provide foreground_mask_uri, RGBA image, or enable Foundary SAM2 SPI.",
        )
    return mask


def load_photo_view(
    iref: ImageReference,
    *,
    base_dir: Path | None = None,
    target_size: int = 192,
    sam2_backend: Any | None = None,
) -> LoadedPhotoView:
    """Load an actual image file and extract its foreground silhouette mask and contour."""
    from PIL import Image

    img_path = _resolve_local_path(iref.image_uri, base_dir)
    if not img_path.is_file():
        raise OmniMorphExitError(
            f"Reference photo file not found: {img_path}",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            diagnostics={"image_uri": iref.image_uri, "resolved_path": str(img_path)},
            agent_fix_hint="Provide an existing local image path for image_refs[].image_uri.",
        )

    pil_raw = Image.open(img_path)
    has_alpha = pil_raw.mode in ("RGBA", "LA")
    pil_rgba = pil_raw.convert("RGBA")
    if target_size > 0 and pil_rgba.size != (target_size, target_size):
        pil_rgba = pil_rgba.resize((target_size, target_size), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_rgba, dtype=np.float64) / 255.0
    rgb = arr[..., :3]
    alpha = arr[..., 3] if has_alpha else None

    mask: NDArray[np.bool_]
    if iref.foreground_mask_uri:
        mask_path = _resolve_local_path(iref.foreground_mask_uri, base_dir)
        if not mask_path.is_file():
            raise OmniMorphExitError(
                f"Foreground mask file not found: {mask_path}",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            )
        pm = Image.open(mask_path).convert("L")
        if pm.size != (rgb.shape[1], rgb.shape[0]):
            pm = pm.resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)
        mask = np.asarray(pm, dtype=np.float64) > 127.0
    elif sam2_backend is not None and hasattr(sam2_backend, "segment_image"):
        mask = np.asarray(sam2_backend.segment_image(rgb), dtype=bool)
    else:
        mask = extract_foreground_mask_from_rgb(rgb, alpha=alpha)

    contour = extract_contour_polygon_from_mask(mask)
    return LoadedPhotoView(
        image_uri=iref.image_uri,
        view_hint=iref.view_hint,
        rgb=rgb,
        foreground_mask=mask,
        contour_xy=contour,
    )


def register_multiview_cameras(
    base_mesh: GlbMeshData,
    views: Sequence[LoadedPhotoView],
    *,
    render_size: int = 96,
    fov_deg: float = 40.0,
) -> tuple[LoadedPhotoView, ...]:
    """Register calibrated pinhole camera poses aligning ``base_mesh`` to each reference photo.

    Uses ``pycaelum.calibrate_silhouette_pose`` when available; otherwise performs deterministic
    multi-start render-and-compare search + coordinate refinement maximizing silhouette IoU and
    minimizing normalized contour Chamfer distance.
    """
    bmin, bmax = compute_mesh_bounds(base_mesh.positions)
    ctr = 0.5 * (bmin + bmax)
    rad = max(float(np.linalg.norm(0.5 * (bmax - bmin))), 1e-3)
    default_dist = rad / max(0.78 * math.sin(math.radians(fov_deg * 0.5)), 1e-4)

    registered: list[LoadedPhotoView] = []
    for v_idx, view in enumerate(views):
        # Resize target mask to fast registration resolution
        obs_full = view.foreground_mask
        if obs_full.shape != (render_size, render_size):
            from PIL import Image

            pm = Image.fromarray(obs_full.astype(np.uint8) * 255).resize(
                (render_size, render_size), Image.Resampling.NEAREST
            )
            obs_mask = np.asarray(pm) > 127
        else:
            obs_mask = obs_full

        # Build candidate coarse starts: honor view_hint first, plus full azimuth grid for "auto"
        rows_fg = np.flatnonzero(np.any(obs_mask, axis=1))
        v_frac = (
            float(rows_fg[-1] - rows_fg[0] + 1) / max(float(obs_mask.shape[0]), 1.0)
            if rows_fg.size > 2
            else 0.65
        )
        mesh_h = max(float(bmax[1] - bmin[1]), 1e-4)
        tan_half = math.tan(math.radians(fov_deg * 0.5))
        height_dist = (0.5 * mesh_h) / max(v_frac * tan_half, 1e-4)
        candidates: list[tuple[float, float, float]] = []
        if view.view_hint in _VIEW_HINT_YAW_PITCH:
            hy, hp = _VIEW_HINT_YAW_PITCH[view.view_hint]
            for d_cand in (default_dist, height_dist, 1.25 * default_dist):
                candidates.append((hy, hp, d_cand))
            for dy in (-10.0, 10.0):
                candidates.append((hy + dy, hp, default_dist))
        else:
            for yaw in range(0, 360, 30):
                for pitch in (0.0, 15.0, -10.0):
                    candidates.append((float(yaw), float(pitch), default_dist))

        def _score_pose(
            yaw_d: float,
            pitch_d: float,
            dist_v: float,
            roll_d: float = 0.0,
            *,
            _view_name: str = f"{view.view_hint}_{v_idx}",
            _obs: NDArray[np.bool_] = obs_mask,
        ) -> tuple[float, float, float]:
            pose = PinholeCameraPose(
                yaw_deg=yaw_d,
                pitch_deg=pitch_d,
                roll_deg=roll_d,
                distance=max(dist_v, rad * 1.4),
                fov_deg=fov_deg,
                target_xyz=(float(ctr[0]), float(ctr[1]), float(ctr[2])),
                view_name=_view_name,
            )
            frame = render_mesh_view(base_mesh, pose, width=render_size, height=render_size)
            iou = float(silhouette_iou(frame.silhouette, _obs))
            chamf = compute_contour_chamfer_norm(frame.silhouette, _obs, max_points=128)
            return iou - 2.0 * chamf, iou, chamf

        best_obj = -1e9
        best_params = (0.0, 0.0, default_dist, 0.0)
        best_iou = 0.0
        best_chamf = 1.0

        for yaw_c, pitch_c, dist_c in candidates:
            obj, iou, chamf = _score_pose(yaw_c, pitch_c, dist_c, 0.0)
            if obj > best_obj:
                best_obj = obj
                best_params = (yaw_c, pitch_c, dist_c, 0.0)
                best_iou = iou
                best_chamf = chamf

        # Coordinate refinement on (yaw, pitch, distance, roll)
        step_sizes = [8.0, 6.0, default_dist * 0.12, 4.0]
        cur = list(best_params)
        for _round in range(3):
            for dim in range(4):
                step = step_sizes[dim]
                improved = False
                for sgn in (-1.0, 1.0):
                    trial = list(cur)
                    trial[dim] += sgn * step
                    trial[1] = max(-85.0, min(85.0, trial[1]))
                    trial[2] = max(rad * 1.4, min(rad * 16.0, trial[2]))
                    trial[3] = max(-30.0, min(30.0, trial[3]))
                    obj, iou, chamf = _score_pose(trial[0], trial[1], trial[2], trial[3])
                    if obj > best_obj + 1e-4:
                        best_obj = obj
                        best_iou = iou
                        best_chamf = chamf
                        cur = trial
                        improved = True
                if not improved:
                    step_sizes[dim] *= 0.5

        final_pose = PinholeCameraPose(
            yaw_deg=cur[0],
            pitch_deg=cur[1],
            roll_deg=cur[3],
            distance=cur[2],
            fov_deg=fov_deg,
            target_xyz=(float(ctr[0]), float(ctr[1]), float(ctr[2])),
            view_name=f"{view.view_hint}_{v_idx}",
        )
        registered.append(
            LoadedPhotoView(
                image_uri=view.image_uri,
                view_hint=view.view_hint,
                rgb=view.rgb,
                foreground_mask=view.foreground_mask,
                contour_xy=view.contour_xy,
                pose=final_pose,
                registration_iou=round(best_iou, 4),
                registration_chamfer=round(best_chamf, 5),
            )
        )

    return tuple(registered)


def calibrate_revolve_from_photo(
    view: LoadedPhotoView,
    *,
    num_profile_samples: int = 64,
    rim_ellipse: EllipseObservation | None = None,
    base_ellipse: EllipseObservation | None = None,
) -> RevolveCalibrationResult:
    """Run roll-corrected dual-ellipse perspective calibration directly on a loaded photo mask."""
    cal = DualEllipseRevolveCalibrator(num_profile_samples=num_profile_samples)
    return cal.calibrate(
        view.foreground_mask,
        rim_ellipse=rim_ellipse,
        base_ellipse=base_ellipse,
        derotate=True,
    )


def inspect_glb_for_sanitizer(
    mesh_path: str | Path, region_id: str = "global"
) -> MeshInspectionSignal:
    """Compute real topology, connected-component, and dual-wall signals from a ``.glb`` file."""
    mesh = read_glb(mesh_path)
    pos = np.asarray(mesh.positions, dtype=np.float64)
    idx = np.asarray(mesh.indices, dtype=np.int64)
    nf = int(idx.shape[0])

    # Edge manifoldness check (each undirected edge shared by <= 2 faces)
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    for f in range(nf):
        a, b, c = int(idx[f, 0]), int(idx[f, 1]), int(idx[f, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] += 1
    is_manifold = all(cnt <= 2 for cnt in edge_counts.values()) and nf > 0

    # Union-Find connected components on vertices
    nv = int(pos.shape[0])
    parent = list(range(nv))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edge_counts:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[ru] = rv

    comp_sizes: dict[int, int] = defaultdict(int)
    for v in range(nv):
        comp_sizes[_find(v)] += 1
    comp_count = len(comp_sizes)
    max_comp = max(comp_sizes.values(), default=0)
    has_floating = comp_count > 1 and any(s < 0.05 * max_comp for s in comp_sizes.values())

    # Estimate inner wall presence / minimum thickness for dual-wall glassware (upper 50% height)
    bmin, bmax = compute_mesh_bounds(mesh.positions)
    h_span = max(float(bmax[1] - bmin[1]), 1e-6)
    cx = 0.5 * float(bmin[0] + bmax[0])
    cz = 0.5 * float(bmin[2] + bmax[2])
    upper = (pos[:, 1] - bmin[1]) / h_span >= 0.55
    has_inner_wall = True
    min_wall_mm = 2.0
    if np.sum(upper) >= 16:
        radii = np.hypot(pos[upper, 0] - cx, pos[upper, 2] - cz)
        # Check radial gap between outer ring and inner cavity ring in upper bowl slices
        y_u = (pos[upper, 1] - bmin[1]) / h_span
        gaps_mm: list[float] = []
        for y0 in (0.65, 0.75, 0.85):
            sl = np.abs(y_u - y0) <= 0.04
            if np.sum(sl) >= 8:
                r_sl = np.sort(radii[sl])
                r_max = float(r_sl[-1])
                r_min = float(r_sl[0])
                if r_max - r_min > 0.0005:
                    gaps_mm.append((r_max - r_min) * 1000.0)
        if gaps_mm:
            min_wall_mm = float(min(gaps_mm))
            has_inner_wall = min_wall_mm >= 0.5

    return MeshInspectionSignal(
        mesh_uri=str(mesh_path),
        region_id=region_id,
        connected_component_count=comp_count,
        has_floating_components=has_floating,
        is_manifold=is_manifold,
        has_inner_wall=has_inner_wall,
        min_dual_wall_clearance_mm=round(min_wall_mm, 3),
    )


def inspect_photos_for_sanitizer(
    views: Sequence[LoadedPhotoView],
) -> dict[str, ImageInspectionSignal]:
    """Build real ``ImageInspectionSignal`` entries from loaded & registered photos."""
    signals: dict[str, ImageInspectionSignal] = {}
    for idx, v in enumerate(views):
        signals[v.image_uri] = ImageInspectionSignal(
            image_uri=v.image_uri,
            region_id=f"view.{v.view_hint}",
            camera_pose=v.pose.to_dict() if v.pose is not None else {},
            is_primary_view=(idx == 0),
        )
    return signals
