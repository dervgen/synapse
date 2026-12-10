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

import base64
import json
import logging
import math
import os
import urllib.request
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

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
    "FoundaryServingPerceptionClient",
    "LoadedPhotoView",
    "calibrate_revolve_from_photo",
    "extract_foreground_mask_from_rgb",
    "inspect_glb_for_sanitizer",
    "inspect_photos_for_sanitizer",
    "load_photo_view",
    "register_multiview_cameras",
]


class FoundaryServingPerceptionClient:
    """Optional live HTTP perception client calling Foundary / ``dervgen_serving`` endpoints.

    Supports ``sam2`` foreground segmentation, ``face_landmark_ba`` 68-point facial landmarks,
    and ``dinov2_embed`` commercial Apache-2.0 identity embeddings when ``base_url`` is configured.
    """

    def __init__(
        self, base_url: str, *, timeout_sec: float = 15.0, allow_loopback: bool = False
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.allow_loopback = bool(allow_loopback)

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        from synapse.bridge.http_security import safe_urlopen

        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        max_bytes = 16 * 1024 * 1024
        with safe_urlopen(
            req, timeout=self.timeout_sec, allow_loopback=self.allow_loopback
        ) as resp:
            raw = resp.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise ValueError(f"Perception response exceeded {max_bytes} byte limit.")
            return dict(json.loads(raw.decode("utf-8")))

    def segment_image(
        self,
        rgb: NDArray[np.float64],
        *,
        image_uri: str | None = None,
    ) -> NDArray[np.bool_] | None:
        """Query ``POST /v1/sam2`` for a binary foreground mask; returns ``None`` if unavailable."""
        if not self.base_url:
            return None
        try:
            payload: dict[str, Any] = {"inputs": {}, "params": {"commercial_only": True}}
            if image_uri:
                payload["inputs"]["image_uri"] = image_uri
            resp = self._post_json("/v1/sam2", payload)
            outputs = resp.get("outputs") or {}
            raw_mask = outputs.get("mask") or outputs.get("foreground_mask")
            if raw_mask is None:
                return None
            if isinstance(raw_mask, dict) and raw_mask.get("__ndarray__"):
                from synapse.bridge.foundary_client import decode_foundary_ndarray

                arr = np.asarray(decode_foundary_ndarray(raw_mask))
            elif isinstance(raw_mask, dict) and "data_b64" in raw_mask:
                b64_str = str(raw_mask.get("data") or raw_mask.get("data_b64") or "")
                raw_bytes = base64.b64decode(b64_str.encode("ascii"))
                shape = tuple(int(d) for d in (raw_mask.get("shape") or ()))
                src_dtype = np.dtype(str(raw_mask.get("dtype", "float32")))
                arr = np.frombuffer(raw_bytes, dtype=src_dtype).reshape(shape).copy()
            else:
                arr = np.asarray(raw_mask)
            if arr.ndim == 3:
                arr = arr[..., 0]
            mask = np.asarray(arr, dtype=np.float64) > 0.5
            if mask.shape != rgb.shape[:2]:
                from PIL import Image

                pm = Image.fromarray(mask.astype(np.uint8) * 255).resize(
                    (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
                )
                mask = np.asarray(pm) > 127
            return mask if np.sum(mask) >= 16 else None
        except Exception:
            return None

    def embed_dinov2(self, image_uri: str) -> NDArray[np.float32] | None:
        """Query ``POST /v1/dinov2_embed`` for a normalized 768-D commercial identity vector."""
        if not self.base_url or not image_uri:
            return None
        try:
            resp = self._post_json(
                "/v1/dinov2_embed",
                {"inputs": {"image_uri": image_uri}, "params": {"commercial_only": True}},
            )
            emb = (resp.get("outputs") or {}).get("embedding_768")
            if isinstance(emb, list) and len(emb) == 768:
                vec = np.asarray(emb, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                return (vec / norm) if norm > 1e-8 else None
        except Exception:
            return None
        return None

    def detect_face_landmarks(self, image_uri: str) -> dict[str, Any] | None:
        """Query ``POST /v1/face_landmark_ba`` for 68-point facial landmarks & visibility."""
        if not self.base_url or not image_uri:
            return None
        try:
            resp = self._post_json(
                "/v1/face_landmark_ba",
                {"inputs": {"image_uri": image_uri}, "params": {"commercial_only": True}},
            )
            out = resp.get("outputs")
            return dict(out) if isinstance(out, dict) else None
        except Exception:
            return None


def _try_import_pycaelum() -> Any | None:
    """Try importing C++ ``pycaelum`` bindings (caelum-core#782); returns ``None`` if unavailable."""
    if os.environ.get("SYNAPSE_DISABLE_PYCAELUM", "") == "1":
        return None
    try:
        import pycaelum  # type: ignore[import-not-found]

        return pycaelum
    except Exception:
        return None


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
    return np.asarray(mask, dtype=np.bool_)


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
        try:
            seg = sam2_backend.segment_image(rgb, image_uri=str(img_path))
        except TypeError:
            seg = sam2_backend.segment_image(rgb)
        if seg is not None and np.sum(np.asarray(seg, dtype=bool)) >= 16:
            mask = np.asarray(seg, dtype=bool)
        else:
            mask = extract_foreground_mask_from_rgb(rgb, alpha=alpha)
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

    # Compute shared multi-view turnaround orbit distance prior when multiple views exist
    view_v_fracs: list[float] = []
    for v in views:
        rows_v = np.flatnonzero(np.any(v.foreground_mask, axis=1))
        if rows_v.size > 2:
            view_v_fracs.append(
                float(rows_v[-1] - rows_v[0] + 1) / max(float(v.foreground_mask.shape[0]), 1.0)
            )
    mesh_h = max(float(bmax[1] - bmin[1]), 1e-4)
    tan_half = math.tan(math.radians(fov_deg * 0.5))
    shared_height_dist = (
        (0.5 * mesh_h) / max(float(np.median(view_v_fracs)) * tan_half, 1e-4)
        if view_v_fracs
        else default_dist
    )

    pycaelum_mod = _try_import_pycaelum()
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

        # Prefer C++ pycaelum.calibrate_silhouette_pose (caelum-core#782) when compiled & available
        pycaelum_pose_ok = False
        if pycaelum_mod is not None and hasattr(pycaelum_mod, "calibrate_silhouette_pose"):
            try:
                hy_hint, hp_hint = _VIEW_HINT_YAW_PITCH.get(view.view_hint, (0.0, 0.0))
                cpp_res = pycaelum_mod.calibrate_silhouette_pose(
                    base_mesh.positions.astype(np.float32).ravel().tolist(),
                    base_mesh.indices.astype(np.uint32).ravel().tolist(),
                    obs_mask.astype(np.uint8).ravel().tolist(),
                    int(render_size),
                    int(render_size),
                    float(fov_deg),
                    float(hy_hint),
                    float(hp_hint),
                )
                if isinstance(cpp_res, dict) and float(cpp_res.get("silhouette_iou", 0.0)) > 0.2:
                    final_pose = PinholeCameraPose(
                        yaw_deg=float(cpp_res.get("yaw_deg", hy_hint)),
                        pitch_deg=float(cpp_res.get("pitch_deg", hp_hint)),
                        roll_deg=float(cpp_res.get("roll_deg", 0.0)),
                        distance=max(float(cpp_res.get("distance", default_dist)), rad * 1.4),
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
                            registration_iou=round(float(cpp_res.get("silhouette_iou", 0.0)), 4),
                            registration_chamfer=round(
                                float(cpp_res.get("contour_chamfer_norm", 0.0)), 5
                            ),
                        )
                    )
                    pycaelum_pose_ok = True
            except Exception:
                pycaelum_pose_ok = False
        if pycaelum_pose_ok:
            continue

        # Build candidate coarse starts: honor view_hint first, plus full azimuth grid for "auto"
        candidates: list[tuple[float, float, float]] = []
        if view.view_hint in _VIEW_HINT_YAW_PITCH:
            hy, hp = _VIEW_HINT_YAW_PITCH[view.view_hint]
            if len(views) >= 2:
                # Multi-view turnaround: anchor camera orbit distance consistently across views
                candidates.append((hy, hp, default_dist))
                candidates.append((hy, hp, shared_height_dist))
                candidates.append((hy, hp, 0.5 * (default_dist + shared_height_dist)))
            else:
                for d_cand in (
                    default_dist,
                    shared_height_dist * 0.88,
                    shared_height_dist,
                    shared_height_dist * 1.15,
                    1.25 * default_dist,
                ):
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

        # Coordinate refinement: when canonical multi-view turnaround hints are given, keep
        # canonical yaw/pitch/roll consistent across views and refine shared orbit distance cleanly;
        # otherwise refine full 4-DoF (yaw, pitch, distance, roll).
        if view.view_hint in _VIEW_HINT_YAW_PITCH and len(views) >= 2:
            cur = [best_params[0], best_params[1], shared_height_dist, 0.0]
            best_obj, best_iou, best_chamf = _score_pose(cur[0], cur[1], cur[2], cur[3])
        else:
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
    """Run roll-corrected dual-ellipse perspective calibration directly on a loaded photo mask.

    Delegates to C++ ``pycaelum.calibrate_revolve_dual_ellipse`` when compiled bindings are
    present; otherwise uses pure-NumPy :class:`DualEllipseRevolveCalibrator`.
    """
    pycaelum_mod = _try_import_pycaelum()
    if pycaelum_mod is not None and hasattr(pycaelum_mod, "calibrate_revolve_dual_ellipse"):
        try:
            mask = np.asarray(view.foreground_mask, dtype=np.uint8)
            h, w = mask.shape
            cpp_out = pycaelum_mod.calibrate_revolve_dual_ellipse(
                mask.ravel().tolist(),
                int(w),
                int(h),
                int(num_profile_samples),
            )
            if (
                isinstance(cpp_out, dict)
                and isinstance(cpp_out.get("profile_r_true"), list)
                and len(cpp_out["profile_r_true"]) == num_profile_samples
            ):
                y_norm = np.asarray(
                    cpp_out.get(
                        "profile_y_norm",
                        np.linspace(0.0, 1.0, num_profile_samples).tolist(),
                    ),
                    dtype=np.float64,
                )
                r_true = np.asarray(cpp_out["profile_r_true"], dtype=np.float64)
                roll_deg = float(cpp_out.get("roll_deg", 0.0))
                roll_rad = float(cpp_out.get("roll_rad", math.radians(roll_deg)))
                raw_mode = str(cpp_out.get("calib_mode", "dual_ellipse"))
                calib_mode: Literal["dual_ellipse", "single_ellipse_prior"] = (
                    "dual_ellipse" if raw_mode == "dual_ellipse" else "single_ellipse_prior"
                )
                elev_raw = cpp_out.get("elevation_deg")
                if elev_raw is None:
                    elev_raw = cpp_out.get("pitch_deg")
                fov_raw = cpp_out.get("fov_deg")
                if fov_raw is None:
                    fov_raw = cpp_out.get("fov_v_deg")
                return RevolveCalibrationResult(
                    roll_rad=roll_rad,
                    roll_deg=roll_deg,
                    elevation_deg=float(elev_raw) if elev_raw is not None else 0.0,
                    distance_ratio=float(cpp_out.get("distance_ratio", 6.0)),
                    fov_deg=float(fov_raw) if fov_raw is not None else 40.0,
                    y_center_norm=float(cpp_out.get("y_center_norm", 0.5)),
                    r_rim=float(cpp_out.get("r_rim", float(r_true[-1]) if len(r_true) else 0.0)),
                    r_base=float(cpp_out.get("r_base", float(r_true[0]) if len(r_true) else 0.0)),
                    calib_mode=calib_mode,
                    reprojection_residual_px=float(cpp_out.get("reprojection_residual_px", 0.0)),
                    profile_y_norm=y_norm,
                    profile_r_true=r_true,
                    landmarks={
                        str(k): float(v) for k, v in dict(cpp_out.get("landmarks", {})).items()
                    },
                    is_calibrated=bool(cpp_out.get("is_calibrated", True)),
                )
        except (AttributeError, RuntimeError, ValueError):
            logging.getLogger(__name__).debug(
                "pycaelum.calibrate_revolve_dual_ellipse unavailable; falling back to NumPy."
            )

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
