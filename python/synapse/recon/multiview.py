"""Multi-view 3D mesh initialization via TSDF fusion or visual hull.

Provides ``MultiViewInitializer`` which replaces the hardcoded 8-vertex box
fallback in :class:`~synapse.recon.pipeline.ReconPipeline` with a proper
volumetric reconstruction from multi-view depth maps or silhouette masks.

All heavy dependencies (``torch``, ``trimesh``, ``open3d``) are lazy-imported
inside methods to keep module-level import lightweight (numpy + synapse only).

World-to-Camera (w2c) convention
---------------------------------
All ``CameraExtrinsics.transform`` matrices consumed by this module follow
the **world-to-camera (w2c)** convention:

    p_cam = R @ p_world + t          (3-vector form)
    p_cam = T @ [p_world; 1]         (4x4 homogeneous form)

Where ``T[:3,:3] = R`` (rotation) and ``T[:3,3] = t`` (translation).
The camera position in world space is ``CameraExtrinsics.position = -R^T @ t``.
This convention is consistent with ``synapse.recon.tracking`` output.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from synapse.errors import ContractValidationError
from synapse.recon._multiview_mesh_ops import (
    Hunyuan3DReconstructionAdapter as Hunyuan3DReconstructionAdapter,
)
from synapse.recon._multiview_mesh_ops import (
    TrellisReconstructionAdapter as TrellisReconstructionAdapter,
)
from synapse.recon._multiview_mesh_ops import (
    _FoundaryGen3DAdapter as _FoundaryGen3DAdapter,
)
from synapse.recon._multiview_mesh_ops import (
    _generate_highpoly_uv_sphere as _generate_highpoly_uv_sphere,
)
from synapse.recon._multiview_mesh_ops import (
    _laplacian_sharpness as _laplacian_sharpness,
)
from synapse.recon._multiview_mesh_ops import (
    _marching_cubes as _marching_cubes,
)
from synapse.recon._multiview_mesh_ops import (
    _weld_vertices as _weld_vertices,
)
from synapse.recon._multiview_mesh_ops import (
    refine_vertex_normals_from_multiview as refine_vertex_normals_from_multiview,
)
from synapse.recon._multiview_mesh_ops import (
    select_adaptive_keyframes as select_adaptive_keyframes,
)
from synapse.recon._multiview_tsdf import (
    reconstruct_tsdf_volume,
    reconstruct_visual_hull_volume,
)
from synapse.recon.types import CameraExtrinsics, MeshGeometry

if TYPE_CHECKING:
    pass  # reserved for optional heavy type stubs


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MIN_CAMERAS = 2
_MIN_ANGULAR_SPAN_DEG = 15.0

_CORNERS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=np.int32,
)

_EDGE_CORNERS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


# ---------------------------------------------------------------------------
# 256 Marching Cubes with canonical edge sharing and linear interpolation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# MultiViewInitializer
# ---------------------------------------------------------------------------


class MultiViewInitializer:
    """Multi-view depth-based 3D mesh initializer using TSDF fusion / visual hull.

    Provides two reconstruction strategies:

    1. **TSDF fusion** (when ``depths`` are provided): integrates per-view
       metric depth maps into a truncated signed-distance volume, then
       extracts the iso-surface via marching cubes.
    2. **Visual hull** (when only ``masks`` are provided): carves a voxel
       grid using binary silhouette masks from each camera view.

    Both paths are implemented in pure numpy — no GPU required.
    """

    def __init__(
        self,
        voxel_size: float = 0.01,
        sdf_trunc: float = 0.04,
        volume_bounds: tuple[float, float, float] = (2.0, 2.0, 2.0),
    ) -> None:
        """Initialise the multi-view reconstructor.

        Args:
            voxel_size: Edge length of a single voxel in metres.
            sdf_trunc: Truncation distance for TSDF integration (metres).
            volume_bounds: ``(x, y, z)`` extent of the reconstruction volume
                centred on the world origin, in metres.
        """
        self.voxel_size = voxel_size
        self.sdf_trunc = sdf_trunc
        self.volume_bounds = volume_bounds

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reconstruct(
        self,
        frames: np.ndarray,
        cameras: list[CameraExtrinsics],
        masks: np.ndarray | None = None,
        depths: np.ndarray | None = None,
        normals: np.ndarray | None = None,
    ) -> MeshGeometry:
        """Reconstruct a 3D mesh from multi-view observations.

        Args:
            frames: RGB frames, shape ``(N, H, W, 3)``, ``uint8`` or ``float32``.
            cameras: Per-frame camera extrinsics (length ``N``).
            masks: Optional binary silhouette masks, shape ``(N, H, W)``.
            depths: Optional metric depth maps, shape ``(N, H, W)`` in metres.
            normals: Optional world-space normal maps, shape ``(N, H, W, 3)``.

        Returns:
            Reconstructed :class:`MeshGeometry`.

        Raises:
            ContractValidationError: If fewer than 2 cameras are supplied or
                the angular span across cameras is below 15°.
        """
        self._validate_cameras(cameras)

        if depths is not None:
            return self._reconstruct_tsdf(
                frames,
                cameras,
                depths,
                masks=masks,
                normals=normals,
            )

        if masks is not None:
            return self._reconstruct_visual_hull(frames, cameras, masks)

        # No depths or masks provided — attempt to derive foreground masks
        # from frames via adaptive Otsu thresholding on grayscale variance,
        # then fall back to visual hull reconstruction.
        derived_masks = self._derive_foreground_masks(frames)
        if derived_masks is not None:
            return self._reconstruct_visual_hull(frames, cameras, derived_masks)

        # Foreground separation failed completely — raise structured error
        # instead of silently producing a flat plane from constant depth.
        raise ContractValidationError(
            "Cannot reconstruct 3D mesh: neither depth maps nor silhouette "
            "masks were provided, and automatic foreground estimation from "
            f"{len(cameras)} input frames failed (frames may be uniform or "
            "lack sufficient contrast for foreground/background separation).",
            agent_fix_hint=(
                "Provide explicit `depths` (metric depth maps) or `masks` "
                "(binary silhouette masks) to MultiViewInitializer.reconstruct(). "
                "Alternatively, ensure input frames have visible foreground "
                "objects with sufficient contrast against the background."
            ),
        )

    # ------------------------------------------------------------------
    # Automatic foreground mask derivation
    # ------------------------------------------------------------------

    @staticmethod
    def _derive_foreground_masks(frames: np.ndarray) -> np.ndarray | None:
        """Attempt to derive binary foreground masks from RGB frames.

        Uses a combination of per-frame Otsu thresholding on grayscale
        intensity and cross-frame variance to separate foreground from
        background.  Returns ``None`` if the frames are too uniform
        (e.g. all-black, all-white) to produce meaningful masks.

        Args:
            frames: RGB frames, shape ``(N, H, W, 3)``, uint8 or float32.

        Returns:
            Binary masks ``(N, H, W)`` float32 or ``None`` on failure.
        """
        n, h, w, _ = frames.shape

        # Convert to float [0, 1] grayscale
        if frames.dtype == np.uint8:
            gray = np.mean(frames.astype(np.float32) / 255.0, axis=-1)
        else:
            gray = np.mean(frames.astype(np.float32), axis=-1)

        # Cross-frame variance — pixels that change across views are
        # more likely foreground (parallax).
        if n > 1:
            frame_variance = np.var(gray, axis=0)  # (H, W)
            variance_useful = float(np.max(frame_variance)) > 1e-4
        else:
            frame_variance = np.zeros((h, w), dtype=np.float32)
            variance_useful = False

        masks = np.zeros((n, h, w), dtype=np.float32)
        any_foreground = False

        for i in range(n):
            g = gray[i]

            # Otsu's method: find threshold that minimises intra-class
            # variance on a 256-bin histogram.
            hist_bins = 256
            g_uint8 = np.clip(g * 255.0, 0, 255).astype(np.uint8)
            hist = np.bincount(g_uint8.ravel(), minlength=hist_bins).astype(np.float64)
            total = g_uint8.size
            if total == 0:
                continue

            sum_total = np.dot(np.arange(hist_bins, dtype=np.float64), hist)
            sum_bg = 0.0
            weight_bg = 0.0
            max_var = 0.0
            threshold = 0

            for t in range(hist_bins):
                weight_bg += hist[t]
                if weight_bg == 0:
                    continue
                weight_fg = total - weight_bg
                if weight_fg == 0:
                    break
                sum_bg += t * hist[t]
                mean_bg = sum_bg / weight_bg
                mean_fg = (sum_total - sum_bg) / weight_fg
                between_var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
                if between_var > max_var:
                    max_var = between_var
                    threshold = t

            # Apply threshold — foreground is typically the brighter
            # object on a dark background, or vice versa.
            mask_bright = g_uint8 > threshold
            mask_dark = g_uint8 <= threshold

            # Heuristic: pick the smaller region as foreground
            # (foreground object usually occupies < 50% of image).
            bright_frac = np.mean(mask_bright)
            if 0.05 < bright_frac < 0.95:
                mask = mask_bright if bright_frac < 0.5 else mask_dark
            else:
                # Nearly uniform — Otsu cannot separate.
                # Try cross-frame variance if available.
                if variance_useful:
                    var_thresh = float(np.percentile(frame_variance, 75))
                    mask = frame_variance > var_thresh
                else:
                    continue

            # Combine with cross-frame variance when both are useful
            if variance_useful and 0.05 < bright_frac < 0.95:
                var_thresh = float(np.percentile(frame_variance, 50))
                var_mask = frame_variance > var_thresh
                mask = mask | var_mask

            # Remove isolated 1-pixel salt-and-pepper noise via 3x3 majority vote
            padded = np.pad(mask.astype(np.float32), 1, mode="edge")
            neighbor_sum = np.zeros((h, w), dtype=np.float32)
            for dy in range(3):
                for dx in range(3):
                    neighbor_sum += padded[dy : dy + h, dx : dx + w]
            mask = neighbor_sum >= 5.0

            fg_fraction = float(np.mean(mask))
            if 0.01 < fg_fraction < 0.99:
                masks[i] = mask.astype(np.float32)
                any_foreground = True

        if not any_foreground:
            return None

        return masks

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_cameras(cameras: list[CameraExtrinsics]) -> None:
        """Ensure camera configuration meets minimum requirements.

        Validates:
        1. Minimum camera count >= 2.
        2. Angular span >= 15° using direction from volume center (origin)
           to each camera position, rejecting zero-baseline configurations.
        """
        if len(cameras) < _MIN_CAMERAS:
            raise ContractValidationError(
                f"Multi-view reconstruction requires at least {_MIN_CAMERAS} "
                f"cameras, but only {len(cameras)} supplied.",
                agent_fix_hint=(
                    "Provide at least 2 calibrated camera views with "
                    "sufficient baseline. Re-run tracking with more frames "
                    "or a wider camera orbit."
                ),
            )

        positions = np.array([c.position for c in cameras], dtype=np.float64)

        # Zero-baseline rejection: check all cameras are not at the same point
        pos_spread = np.max(np.ptp(positions, axis=0))
        if pos_spread < 1e-6:
            raise ContractValidationError(
                "All cameras are at the same position (zero-baseline). "
                "Multi-view reconstruction requires parallax between views.",
                agent_fix_hint=(
                    "Ensure cameras have different positions with sufficient "
                    "baseline separation. Zero-baseline setups cannot "
                    "triangulate 3D geometry."
                ),
            )

        # Compute angular span using camera view directions (optical axes).
        # Using directions from the centroid to each camera fails when cameras
        # are arranged symmetrically (e.g., ring orbit around origin) because
        # directions from the centroid are zero or near-zero.  Instead, we use
        # the camera's forward (Z-axis) direction from the rotation matrix.
        view_dirs = np.array(
            [c.rotation_matrix[2, :] for c in cameras],
            dtype=np.float64,
        )
        view_norms = np.linalg.norm(view_dirs, axis=1, keepdims=True)
        view_norms = np.clip(view_norms, 1e-12, None)
        view_dirs_normalised = view_dirs / view_norms

        # Maximum pairwise angular separation between view directions.
        max_angle_deg = 0.0
        n = len(view_dirs_normalised)
        for i in range(n):
            for j in range(i + 1, n):
                cos_val = float(np.dot(view_dirs_normalised[i], view_dirs_normalised[j]))
                cos_val = np.clip(cos_val, -1.0, 1.0)
                angle = math.degrees(math.acos(cos_val))
                if angle > max_angle_deg:
                    max_angle_deg = angle

        if max_angle_deg < _MIN_ANGULAR_SPAN_DEG:
            raise ContractValidationError(
                f"Camera angular span is {max_angle_deg:.1f}°, which is "
                f"below the minimum {_MIN_ANGULAR_SPAN_DEG}° required for "
                f"reliable multi-view reconstruction.",
                agent_fix_hint=(
                    "Widen the camera orbit or add views from different "
                    "angles. The maximum pairwise angular separation must "
                    f"be >= {_MIN_ANGULAR_SPAN_DEG}°."
                ),
            )

    @staticmethod
    def _compute_volume_origin(
        cameras: list[CameraExtrinsics],
        volume_bounds: tuple[float, float, float],
    ) -> np.ndarray:
        """Compute world-space origin of the reconstruction volume.

        For convergent orbits (e.g. ring or hemisphere), centers the volume
        at the cameras' optical focal intersection point (e.g. [0,0,0]).
        For forward-translating cameras (e.g. video tracking), places the
        volume in front of the forward-most camera along the average optical axis.
        """
        bx, by, bz = volume_bounds
        half_extents = np.array([bx / 2.0, by / 2.0, bz / 2.0], dtype=np.float32)

        if not cameras:
            return -half_extents

        positions = np.array([c.position for c in cameras], dtype=np.float64)
        dirs = np.array([c.rotation_matrix[2, :] for c in cameras], dtype=np.float64)
        n = len(cameras)

        A = np.zeros((3, 3), dtype=np.float64)
        b = np.zeros(3, dtype=np.float64)
        for C, d in zip(positions, dirs, strict=False):
            d_norm = np.linalg.norm(d)
            if d_norm > 1e-8:
                d = d / d_norm
            P = np.eye(3) - np.outer(d, d)
            A += P
            b += P @ C

        eigvals = np.linalg.eigvalsh(A)
        # If cameras converge (e.g. ring orbit), all eigenvalues are large
        if eigvals[0] >= 0.05 * n:
            try:
                center = np.linalg.solve(A, b)
                return center.astype(np.float32) - half_extents
            except np.linalg.LinAlgError:
                pass

        # Parallel or near-parallel rays (forward motion)
        d_sum = np.sum(dirs, axis=0)
        d_norm = np.linalg.norm(d_sum)
        d_avg = d_sum / d_norm if d_norm > 1e-4 else np.array([0.0, 0.0, 1.0])

        max_bound = max(bx, by, bz)
        d_focus = max(1.5, max_bound * 0.75)
        max_proj = float(np.max(np.dot(positions, d_avg)))
        z_target = max_proj + d_focus

        reg = 0.1 * n
        A_reg = A + reg * np.outer(d_avg, d_avg)
        b_reg = b + reg * z_target * d_avg
        try:
            center = np.linalg.solve(A_reg, b_reg)
        except np.linalg.LinAlgError:
            c_avg = np.mean(positions, axis=0)
            center = c_avg + z_target * d_avg

        return center.astype(np.float32) - half_extents

    # ------------------------------------------------------------------
    # TSDF fusion
    # ------------------------------------------------------------------

    @staticmethod
    def _sample_depth_world_points(
        cameras: list[CameraExtrinsics],
        depths: np.ndarray,
        masks: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample valid foreground depth pixels and back-project them into world space."""
        n_views = min(len(cameras), int(depths.shape[0]))
        h, w = int(depths.shape[1]), int(depths.shape[2])
        fx = fy = float(w)
        cx, cy = w / 2.0, h / 2.0
        step = max(1, min(h, w) // 16)
        ys = np.arange(0, h, step, dtype=np.int64)
        xs = np.arange(0, w, step, dtype=np.int64)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        u_grid = xx.ravel().astype(np.float64)
        v_grid = yy.ravel().astype(np.float64)

        pts_list: list[np.ndarray] = []
        for vi in range(n_views):
            d_sub = depths[vi][np.ix_(ys, xs)].ravel().astype(np.float64)
            valid = np.isfinite(d_sub) & (d_sub > 1e-4) & (d_sub < 500.0)
            if masks is not None and vi < masks.shape[0]:
                m_sub = masks[vi][np.ix_(ys, xs)].ravel()
                valid &= m_sub > 0.5
            elif np.any(valid):
                # Exclude constant far-plane background depth (e.g. z_far = 100m or 1000m)
                d_vals = d_sub[valid]
                d_max = float(np.max(d_vals))
                if d_max >= 20.0:
                    at_far = np.isclose(d_vals, d_max, rtol=1e-3, atol=1e-3)
                    if float(np.mean(at_far)) > 0.1 and not bool(np.all(at_far)):
                        valid &= ~np.isclose(d_sub, d_max, rtol=1e-3, atol=1e-3)
            if not np.any(valid):
                continue
            dv = d_sub[valid]
            uv = u_grid[valid]
            vv = v_grid[valid]
            cam_pts = np.stack(
                [
                    (uv - cx) * dv / fx,
                    (vv - cy) * dv / fy,
                    dv,
                ],
                axis=-1,
            )
            from synapse.recon._multiview_tsdf import _camera_w2c_opencv

            T = _camera_w2c_opencv(cameras[vi])
            R = T[:3, :3]
            t = T[:3, 3]
            world_pts = (R.T @ (cam_pts - t).T).T
            pts_list.append(world_pts)

        if not pts_list:
            return np.zeros((0, 3), dtype=np.float64)
        return np.concatenate(pts_list, axis=0)

    def _reconstruct_tsdf(
        self,
        frames: np.ndarray,
        cameras: list[CameraExtrinsics],
        depths: np.ndarray,
        masks: np.ndarray | None = None,
        normals: np.ndarray | None = None,
    ) -> MeshGeometry:
        """Delegate volumetric TSDF fusion to :func:`reconstruct_tsdf_volume`."""
        return reconstruct_tsdf_volume(self, frames, cameras, depths, masks=masks, normals=normals)

    def _reconstruct_visual_hull(
        self,
        frames: np.ndarray,
        cameras: list[CameraExtrinsics],
        masks: np.ndarray,
    ) -> MeshGeometry:
        """Delegate visual-hull carving to :func:`reconstruct_visual_hull_volume`."""
        return reconstruct_visual_hull_volume(self, frames, cameras, masks)
