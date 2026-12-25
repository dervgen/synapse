"""Volumetric TSDF fusion and silhouette visual-hull carving for MultiViewInitializer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from synapse.errors import ContractValidationError, CoordConventionMismatchError
from synapse.recon._multiview_mesh_ops import (
    _marching_cubes,
    _weld_vertices,
    refine_vertex_normals_from_multiview,
)
from synapse.recon.types import CameraExtrinsics, MeshGeometry
from synapse.render_core.coord_bridge import CoordConvention, canonical_w2c_to_opencv

if TYPE_CHECKING:
    from synapse.recon.multiview import MultiViewInitializer


def _camera_w2c_opencv(cam: CameraExtrinsics) -> np.ndarray:
    """Resolve a camera's 4x4 w2c matrix into OpenCV axes (+X right, +Y down, +Z forward)."""
    t_mat = np.asarray(cam.transform, dtype=np.float64)
    conv = cam.convention
    if conv is None or conv == CoordConvention.OPENCV:
        return t_mat
    if conv == CoordConvention.DERVGEN_CANONICAL:
        return canonical_w2c_to_opencv(t_mat)
    raise CoordConventionMismatchError(
        f"MultiViewInitializer TSDF/VisualHull requires OPENCV or DERVGEN_CANONICAL camera "
        f"extrinsics, got {conv.value}.",
        expected_convention=CoordConvention.OPENCV.value,
        actual_convention=conv.value,
    )


def reconstruct_tsdf_volume(
    self: MultiViewInitializer,
    frames: np.ndarray,
    cameras: list[CameraExtrinsics],
    depths: np.ndarray,
    masks: np.ndarray | None = None,
    normals: np.ndarray | None = None,
) -> MeshGeometry:
    """Volumetric TSDF fusion followed by marching cubes.

    Improvements over naive integration:
    - When *masks* are provided, background depth pixels are excluded and
      carved as free space so background clutter never pollutes the
      foreground TSDF volume.
    - When *normals* (world-space) are provided, applies normal-incidence
      orthogonal SDF correction, incidence-angle confidence weighting, and
      post-extraction vertex normal orientation/refinement.
    - Only voxels with valid observations (weight > 0) are considered
      inside. Unobserved interior voxels are flood-filled to -1.0
      (inside sentinel) to prevent double-wall internal cavities.
    - Attempts to use ``aether_bridge.native_marching_cubes`` (``@aether//geo``)
      for performance; falls back to pure-Python MC when unavailable.
    """
    n_views = len(cameras)
    h, w = int(depths.shape[1]), int(depths.shape[2])

    masks_arr: np.ndarray | None = None
    if masks is not None:
        masks_arr = np.asarray(masks, dtype=np.float32)
        if masks_arr.ndim == 4 and masks_arr.shape[-1] == 1:
            masks_arr = masks_arr[..., 0]
        if masks_arr.ndim != 3 or masks_arr.shape[0] < n_views or masks_arr.shape[1:] != (h, w):
            raise ContractValidationError(
                f"TSDF masks shape {masks_arr.shape} is incompatible with "
                f"depths shape {depths.shape} and {n_views} cameras.",
                agent_fix_hint="Provide masks with shape (N, H, W) matching depths.",
            )

    normals_arr: np.ndarray | None = None
    if normals is not None:
        normals_arr = np.asarray(normals, dtype=np.float32)
        if (
            normals_arr.ndim != 4
            or normals_arr.shape[0] < n_views
            or normals_arr.shape[1:3] != (h, w)
            or normals_arr.shape[3] != 3
        ):
            raise ContractValidationError(
                f"TSDF normals shape {normals_arr.shape} is incompatible with "
                f"depths shape {depths.shape} and {n_views} cameras.",
                agent_fix_hint="Provide world-space normals with shape (N, H, W, 3).",
            )

    bx, by, bz = self.volume_bounds
    origin = self._compute_volume_origin(cameras, self.volume_bounds)
    bounds_adapted = False

    sample_pts = self._sample_depth_world_points(cameras, depths, masks=masks_arr)
    if len(sample_pts) >= 16:
        p_lo = np.percentile(sample_pts, 5, axis=0)
        p_hi = np.percentile(sample_pts, 95, axis=0)
        vol_lo = origin.astype(np.float64)
        vol_hi = vol_lo + np.array([bx, by, bz], dtype=np.float64)
        in_default = np.all((sample_pts >= vol_lo) & (sample_pts <= vol_hi), axis=1)
        if float(np.mean(in_default)) < 0.5:
            center = 0.5 * (p_lo + p_hi)
            span = np.maximum(p_hi - p_lo, 0.4)
            pad = np.maximum(span * 0.35, 0.25)
            adapted_bounds = np.maximum(
                span + 2.0 * pad,
                np.array([bx, by, bz], dtype=np.float64),
            )
            bx = float(adapted_bounds[0])
            by = float(adapted_bounds[1])
            bz = float(adapted_bounds[2])
            origin = (center - 0.5 * adapted_bounds).astype(np.float32)
            bounds_adapted = True

    nx = int(bx / self.voxel_size)
    ny = int(by / self.voxel_size)
    nz = int(bz / self.voxel_size)

    # Limit resolution for memory safety (pure-numpy, must fit in RAM).
    max_dim = 64 if bounds_adapted else 128
    if max(nx, ny, nz) > max_dim:
        scale = max_dim / max(nx, ny, nz)
        nx = max(int(nx * scale), 2)
        ny = max(int(ny * scale), 2)
        nz = max(int(nz * scale), 2)
        effective_voxel = max(bx / nx, by / ny, bz / nz)
    else:
        effective_voxel = self.voxel_size

    effective_trunc = (
        max(float(self.sdf_trunc), 2.5 * effective_voxel)
        if bounds_adapted
        else float(self.sdf_trunc)
    )

    tsdf = np.ones((nx, ny, nz), dtype=np.float32)
    weight = np.zeros((nx, ny, nz), dtype=np.float32)

    # Pre-compute voxel centres.
    xs = origin[0] + (np.arange(nx, dtype=np.float32) + 0.5) * effective_voxel
    ys = origin[1] + (np.arange(ny, dtype=np.float32) + 0.5) * effective_voxel
    zs = origin[2] + (np.arange(nz, dtype=np.float32) + 0.5) * effective_voxel

    # Meshgrid of world-space voxel centres → (nx*ny*nz, 3)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    world_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)  # (M, 3)

    for vi in range(n_views):
        cam = cameras[vi]
        depth_map = depths[vi]

        # World → camera transform.
        T = _camera_w2c_opencv(cam)
        R = T[:3, :3]
        t = T[:3, 3]
        # Camera-space points.
        cam_pts = (R @ world_pts.T).T + t  # (M, 3)

        # Simple pinhole: assume fx=fy=w, cx=w/2, cy=h/2.
        fx = fy = float(w)
        cx, cy = w / 2.0, h / 2.0

        z_cam = cam_pts[:, 2]
        valid_z = z_cam > 1e-6
        u = np.full(len(cam_pts), -1.0)
        v = np.full(len(cam_pts), -1.0)
        u[valid_z] = fx * cam_pts[valid_z, 0] / z_cam[valid_z] + cx
        v[valid_z] = fy * cam_pts[valid_z, 1] / z_cam[valid_z] + cy

        # Round to pixel indices.
        ui = np.round(u).astype(np.int64)
        vi_arr = np.round(v).astype(np.int64)

        in_bounds = valid_z & (ui >= 0) & (ui < w) & (vi_arr >= 0) & (vi_arr < h)

        if masks_arr is not None:
            is_fg = np.zeros(len(cam_pts), dtype=bool)
            if np.any(in_bounds):
                is_fg[in_bounds] = masks_arr[vi, vi_arr[in_bounds], ui[in_bounds]] > 0.5
        else:
            is_fg = in_bounds

        fg_in_bounds = in_bounds & is_fg

        # Sample depth on foreground pixels only so background clutter never enters TSDF.
        depth_sampled = np.zeros(len(cam_pts), dtype=np.float32)
        if np.any(fg_in_bounds):
            depth_sampled[fg_in_bounds] = depth_map[vi_arr[fg_in_bounds], ui[fg_in_bounds]]

        # SDF = observed depth - voxel depth along ray.
        sdf = depth_sampled - z_cam.astype(np.float32)

        normal_weight: np.ndarray | None = None
        if normals_arr is not None:
            cos_inc = np.ones(len(cam_pts), dtype=np.float32)
            if np.any(fg_in_bounds):
                n_samp = normals_arr[vi, vi_arr[fg_in_bounds], ui[fg_in_bounds]]
                n_len = np.linalg.norm(n_samp, axis=-1, keepdims=True)
                valid_n = (n_len[:, 0] > 1e-4) & np.all(np.isfinite(n_samp), axis=-1)
                n_unit = np.where(
                    valid_n[:, np.newaxis],
                    n_samp / np.clip(n_len, 1e-6, None),
                    0.0,
                )
                cam_pos = np.asarray(cam.position, dtype=np.float32)
                to_cam = cam_pos[np.newaxis, :] - world_pts[fg_in_bounds]
                to_cam_len = np.clip(np.linalg.norm(to_cam, axis=-1, keepdims=True), 1e-6, None)
                to_cam_unit = to_cam / to_cam_len
                dot_inc = np.sum(n_unit * to_cam_unit, axis=-1)
                cos_inc_fg = np.where(valid_n, dot_inc, 1.0).astype(np.float32)
                cos_inc[fg_in_bounds] = cos_inc_fg
                # Point-to-plane orthogonal SDF correction for oblique surfaces
                ortho_scale = np.clip(cos_inc_fg, 0.2, 1.0)
                sdf[fg_in_bounds] = sdf[fg_in_bounds] * ortho_scale
            normal_weight = np.where(
                cos_inc > 0.0,
                np.clip(cos_inc, 0.15, 1.0),
                0.05,
            ).astype(np.float32)

        # Asymmetric truncation: only gate behind-surface side.
        # Free-space (sdf > 0) is always valid; behind-surface (sdf < 0)
        # is only valid within truncation distance.
        valid_fg = fg_in_bounds & (depth_sampled > 0) & (sdf > -effective_trunc)
        bg_carve = (
            (in_bounds & ~is_fg) if masks_arr is not None else np.zeros(len(cam_pts), dtype=bool)
        )
        valid = valid_fg | bg_carve

        tsdf_update = np.where(
            valid_fg,
            np.clip(sdf / effective_trunc, -1.0, 1.0),
            1.0,
        ).astype(np.float32)

        # Confidence weighting: weight by inverse depth (and normal incidence when provided)
        inv_z = 1.0 / np.clip(z_cam.astype(np.float32), 0.1, None)
        fg_conf = inv_z * normal_weight if normal_weight is not None else inv_z
        confidence = np.where(valid_fg, fg_conf, np.where(bg_carve, 0.5 * inv_z, 0.0))

        w_old = weight.ravel()
        tsdf_old = tsdf.ravel()
        w_new = np.where(valid, w_old + confidence, w_old)
        tsdf_new = np.where(
            valid,
            (tsdf_old * w_old + tsdf_update * confidence) / np.clip(w_new, 1e-8, None),
            tsdf_old,
        )
        tsdf = tsdf_new.reshape(nx, ny, nz)
        weight = w_new.reshape(nx, ny, nz)

    # Flood-fill unobserved interior voxels: voxels with weight=0
    # that are surrounded by negative-SDF voxels should be -1.0 (inside),
    # not +1.0 (outside) which causes double-wall internal cavities.
    observed = weight > 0
    surface_inside = observed & (tsdf < 0)
    if np.any(surface_inside):
        # Simple 6-connected flood fill from surface-inside to unobserved
        unobserved = ~observed
        fill_mask = np.zeros_like(unobserved)

        # Seed: unobserved voxels adjacent to observed-inside voxels.
        # Use slicing instead of np.roll to avoid wrap-around leakage
        # across opposite volume boundaries.
        def _shift_no_wrap(
            arr: np.ndarray,
            direction: int,
            axis: int,
        ) -> np.ndarray:
            """Shift array along axis without wrapping (fill with False)."""
            result = np.zeros_like(arr)
            slices_src: list[slice] = [slice(None)] * arr.ndim
            slices_dst: list[slice] = [slice(None)] * arr.ndim
            if direction == 1:
                slices_src[axis] = slice(None, -1)
                slices_dst[axis] = slice(1, None)
            else:
                slices_src[axis] = slice(1, None)
                slices_dst[axis] = slice(None, -1)
            result[tuple(slices_dst)] = arr[tuple(slices_src)]
            return result

        for axis in range(3):
            for direction in (-1, 1):
                shifted = _shift_no_wrap(surface_inside, direction, axis)
                fill_mask |= shifted & unobserved

        # Iterative propagation (bounded by grid size)
        changed = True
        max_iters = max(nx, ny, nz)
        it = 0
        while changed and it < max_iters:
            changed = False
            it += 1
            new_fill = np.copy(fill_mask)
            for axis in range(3):
                for direction in (-1, 1):
                    shifted = _shift_no_wrap(fill_mask, direction, axis)
                    expansion = shifted & unobserved & (~fill_mask)
                    if np.any(expansion):
                        new_fill |= expansion
                        changed = True
            fill_mask = new_fill

        # Set interior unobserved voxels to -1.0 (inside)
        tsdf[fill_mask] = -1.0

    # Pad outer faces with +1.0 (outside) to ensure watertight closure.
    tsdf = np.pad(tsdf, pad_width=1, mode="constant", constant_values=1.0)

    # Origin for MC: shift back by one voxel (padding) + half voxel (centre).
    mc_origin = (
        origin
        - np.array([1.0, 1.0, 1.0]) * effective_voxel
        + np.array([0.5, 0.5, 0.5]) * effective_voxel
    )

    # Prefer C++20 marching cubes from aether_geo if available
    try:
        from synapse.bridge.aether_bridge import get_aether_geo

        _cg = get_aether_geo()
        if _cg is not None and hasattr(_cg, "marching_cubes"):
            # C++ marching_cubes expects Z-major layout (nz, ny, nx).
            # Our volume is stored as (nx, ny, nz), so transpose axes.
            tsdf_zyx = np.ascontiguousarray(np.transpose(tsdf, (2, 1, 0)))
            mc_result = _cg.marching_cubes(
                tsdf_zyx,
                0.0,
                effective_voxel,
                mc_origin.tolist(),
            )
            # C++ binding returns dict {"vertices": ..., "faces": ...}
            if isinstance(mc_result, dict):
                verts = np.asarray(mc_result["vertices"], dtype=np.float32)
                faces = np.asarray(mc_result["faces"], dtype=np.int32)
            else:
                verts, faces = mc_result
                verts = np.asarray(verts, dtype=np.float32)
                faces = np.asarray(faces, dtype=np.int32)

            # C++ outputs face soup (V=3F) with CW winding. Fix both:
            if verts.ndim == 2 and verts.shape[1] == 3 and len(faces) > 0:
                # 1. Flip triangle winding CW → CCW for outward normals
                if faces.ndim == 2 and faces.shape[1] == 3:
                    faces = faces[:, [0, 2, 1]]

                # 2. Weld duplicate vertices (merge within tight float32 tolerance;
                # coarse epsilon like 0.01*voxel collapses distinct nearby MC crossings
                # on noisy TSDFs into non-manifold pinch edges).
                if len(verts) > 0:
                    verts, faces = _weld_vertices(verts, faces, epsilon=effective_voxel * 1e-4)
        else:
            verts, faces = _marching_cubes(tsdf, effective_voxel, mc_origin, isovalue=0.0)
    except AttributeError:
        verts, faces = _marching_cubes(tsdf, effective_voxel, mc_origin, isovalue=0.0)

    if verts.size == 0 or faces.size == 0:
        raise ContractValidationError(
            "TSDF fusion produced an empty mesh: marching cubes extracted "
            f"no valid iso-surface from {n_views} input depth views.",
            agent_fix_hint=(
                "Ensure depth maps have non-zero values within the "
                "volume bounds. Consider adjusting `sdf_trunc` or "
                "`volume_bounds` parameters."
            ),
        )

    v_normals: np.ndarray | None = None
    if normals_arr is not None:
        from synapse.recon.geometry import compute_normals

        geo_n = compute_normals(verts, faces)
        v_normals, _ = refine_vertex_normals_from_multiview(
            verts,
            geo_n,
            cameras,
            normals_arr,
            depths=depths,
            masks=masks_arr,
            depth_tol=max(0.15, 3.0 * effective_trunc),
        )

    return MeshGeometry(vertices=verts, faces=faces, normals=v_normals)


def reconstruct_visual_hull_volume(
    self: MultiViewInitializer,
    frames: np.ndarray,
    cameras: list[CameraExtrinsics],
    masks: np.ndarray,
) -> MeshGeometry:
    """Silhouette-based space carving (visual hull)."""
    bx, by, bz = self.volume_bounds
    origin = self._compute_volume_origin(cameras, self.volume_bounds)
    nx = int(bx / self.voxel_size)
    ny = int(by / self.voxel_size)
    nz = int(bz / self.voxel_size)

    max_dim = 32
    if max(nx, ny, nz) > max_dim:
        scale = max_dim / max(nx, ny, nz)
        nx = max(int(nx * scale), 2)
        ny = max(int(ny * scale), 2)
        nz = max(int(nz * scale), 2)
        effective_voxel = max(bx / nx, by / ny, bz / nz)
    else:
        effective_voxel = self.voxel_size

    # Start with all voxels occupied.
    occupied = np.ones((nx, ny, nz), dtype=bool)

    xs = origin[0] + (np.arange(nx, dtype=np.float32) + 0.5) * effective_voxel
    ys = origin[1] + (np.arange(ny, dtype=np.float32) + 0.5) * effective_voxel
    zs = origin[2] + (np.arange(nz, dtype=np.float32) + 0.5) * effective_voxel
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    world_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)

    n_views = len(cameras)
    h, w = masks.shape[1], masks.shape[2]

    for vi in range(n_views):
        cam = cameras[vi]
        mask = masks[vi]

        T = _camera_w2c_opencv(cam)
        R = T[:3, :3]
        t = T[:3, 3]
        cam_pts = (R @ world_pts.T).T + t

        fx = fy = float(w)
        cx, cy = w / 2.0, h / 2.0

        z_cam = cam_pts[:, 2]
        valid_z = z_cam > 1e-6
        u = np.full(len(cam_pts), -1.0)
        v = np.full(len(cam_pts), -1.0)
        u[valid_z] = fx * cam_pts[valid_z, 0] / z_cam[valid_z] + cx
        v[valid_z] = fy * cam_pts[valid_z, 1] / z_cam[valid_z] + cy

        ui = np.round(u).astype(np.int64)
        vi_arr = np.round(v).astype(np.int64)

        in_bounds = valid_z & (ui >= 0) & (ui < w) & (vi_arr >= 0) & (vi_arr < h)

        # Carve: only carve voxels within the camera frustum that project onto background!
        carve = np.zeros(len(cam_pts), dtype=bool)
        if np.any(in_bounds):
            carve[in_bounds] = mask[vi_arr[in_bounds], ui[in_bounds]] <= 0.5

        occupied_flat = occupied.ravel()
        occupied_flat[carve] = False
        occupied = occupied_flat.reshape(nx, ny, nz)

    # Convert occupied voxel grid to SDF-like field for marching cubes.
    # occupied=True → SDF < 0 (inside), occupied=False → SDF > 0 (outside).
    sdf = np.where(occupied, -1.0, 1.0).astype(np.float32)

    # Pad outer faces with +1.0 (outside) to ensure watertight closure.
    sdf = np.pad(sdf, pad_width=1, mode="constant", constant_values=1.0)

    # Origin for MC: shift back by one voxel (padding) + half voxel (centre).
    mc_origin = (
        origin
        - np.array([1.0, 1.0, 1.0]) * effective_voxel
        + np.array([0.5, 0.5, 0.5]) * effective_voxel
    )

    # Prefer C++20 marching cubes from aether_geo if available
    try:
        from synapse.bridge.aether_bridge import get_aether_geo

        _cg_hull = get_aether_geo()
        if _cg_hull is not None and hasattr(_cg_hull, "marching_cubes"):
            # C++ marching_cubes expects Z-major layout (nz, ny, nx).
            sdf_zyx = np.ascontiguousarray(np.transpose(sdf, (2, 1, 0)))
            mc_result = _cg_hull.marching_cubes(
                sdf_zyx,
                0.0,
                effective_voxel,
                mc_origin.tolist(),
            )
            if isinstance(mc_result, dict):
                verts = np.asarray(mc_result["vertices"], dtype=np.float32)
                faces = np.asarray(mc_result["faces"], dtype=np.int32)
            else:
                verts, faces = mc_result
                verts = np.asarray(verts, dtype=np.float32)
                faces = np.asarray(faces, dtype=np.int32)
            # Flip winding CW → CCW and weld duplicate vertices
            if verts.ndim == 2 and verts.shape[1] == 3 and len(faces) > 0:
                if faces.ndim == 2 and faces.shape[1] == 3:
                    faces = faces[:, [0, 2, 1]]
                if len(verts) > 0:
                    verts, faces = _weld_vertices(verts, faces, epsilon=effective_voxel * 1e-4)
        else:
            verts, faces = _marching_cubes(sdf, effective_voxel, mc_origin, isovalue=0.0)
    except (AttributeError, RuntimeError, ValueError, TypeError):
        verts, faces = _marching_cubes(sdf, effective_voxel, mc_origin, isovalue=0.0)

    if verts.size == 0 or faces.size == 0:
        raise ContractValidationError(
            "Visual hull reconstruction produced an empty mesh: no "
            "voxels survived silhouette carving from "
            f"{n_views} input views.",
            agent_fix_hint=(
                "Ensure silhouette masks contain visible foreground "
                "pixels and that camera extrinsics are calibrated "
                "correctly."
            ),
        )

    return MeshGeometry(vertices=verts, faces=faces)
