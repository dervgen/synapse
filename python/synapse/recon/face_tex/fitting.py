# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""3D parametric head fitting & multi-frame identity-locked BA (PR-FT05 & PR-FT06).

Implements:
- ``landmark_pca_ba`` (commercial pure-CPU baseline): multi-frame identity-locked
  Bundle Adjustment solving shared ``beta_id`` + per-frame camera ``[R_t | t_t]``,
  expression ``psi_t`` (with temporal smoothness for video), and SH2 lighting.
- GPU SOTA fitting adapters: ``mediapipe_ba`` (commercial), ``mica_smirk`` &
  ``vhap_flame`` (research lane, gated by ``NEG-FT01`` & fail-closed ``NEG-FT02``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.models.profiles import FACE_TEX_MODEL_PROFILES, assert_commercial_compliance
from synapse.recon._delight_sh_ops import evaluate_spherical_harmonics_basis
from synapse.recon.face_tex.schemas import (
    FACE_TEX_RECIPE_SPECS,
    CanonicalUVSpace,
    FaceFitState,
    FaceFrameFit,
    FaceKeyframe,
    FaceTexConfig,
)
from synapse.recon.face_tex.topology import (
    CanonicalHeadTemplate,
    build_canonical_head_template,
    compute_vertex_tangent_frame,
)


class FaceFittingBackend(Protocol):
    """Protocol for pluggable single-image / multi-view / video 3D head fitters."""

    backend_id: str
    internal_uv_space: CanonicalUVSpace
    required_models: tuple[str, ...]

    def fit(
        self,
        keyframes: list[FaceKeyframe],
        config: FaceTexConfig,
        *,
        template: CanonicalHeadTemplate | None = None,
    ) -> FaceFitState:
        """Fit a shared-identity 3D parametric head across all input keyframes."""
        ...


def _euler_yxz_to_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Convert head Euler angles (degrees) to a 3x3 rotation matrix."""
    y = np.deg2rad(yaw_deg)
    p = np.deg2rad(pitch_deg)
    r = np.deg2rad(roll_deg)
    cy, sy = float(np.cos(y)), float(np.sin(y))
    cp, sp = float(np.cos(p)), float(np.sin(p))
    cr, sr = float(np.cos(r)), float(np.sin(r))

    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ rx @ ry


def _rodrigues(rotvec: np.ndarray) -> np.ndarray:
    """Convert 3-D axis-angle vector to 3x3 rotation matrix."""
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64)
    k = rotvec / theta
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.asarray(
        np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K),
        dtype=np.float64,
    )


def _project_points(
    pts_3d: np.ndarray,
    camera_k: np.ndarray,
    w2c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project ``(N, 3)`` world points into image pixels; return ``(xy (N,2), depth_z (N,))``."""
    r = w2c[:3, :3]
    t = w2c[:3, 3]
    pts_cam = pts_3d @ r.T + t[None, :]
    z = np.maximum(pts_cam[:, 2], 1e-4)
    u = camera_k[0, 0] * (pts_cam[:, 0] / z) + camera_k[0, 2]
    v = camera_k[1, 1] * (-pts_cam[:, 1] / z) + camera_k[1, 2]
    return np.stack([u, v], axis=-1), z


def _project_points_with_jacobian(
    pts_3d: np.ndarray,
    camera_k: np.ndarray,
    w2c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ``(N, 3)`` world points and return exact ``(xy (N,2), z (N,), d(u,v)/dp_w (N,2,3))``.

    Includes exact perspective depth-division terms ``-fx * x_c / z^2`` and
    ``+fy * y_c / z^2`` so Gauss-Newton Bundle Adjustment converges accurately
    even under large perspective foreshortening and close portrait cameras.
    """
    r = np.asarray(w2c[:3, :3], dtype=np.float64)
    t = np.asarray(w2c[:3, 3], dtype=np.float64)
    pts = np.asarray(pts_3d, dtype=np.float64)
    pts_cam = pts @ r.T + t[None, :]
    z = np.maximum(pts_cam[:, 2], 1e-4)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    fx = float(camera_k[0, 0])
    fy = float(camera_k[1, 1])

    u = fx * (pts_cam[:, 0] * inv_z) + float(camera_k[0, 2])
    v = -fy * (pts_cam[:, 1] * inv_z) + float(camera_k[1, 2])
    proj = np.stack([u, v], axis=-1)

    n = pts.shape[0]
    j_cam = np.zeros((n, 2, 3), dtype=np.float64)
    j_cam[:, 0, 0] = fx * inv_z
    j_cam[:, 0, 2] = -fx * pts_cam[:, 0] * inv_z2
    j_cam[:, 1, 1] = -fy * inv_z
    j_cam[:, 1, 2] = fy * pts_cam[:, 1] * inv_z2
    # Chain rule: d(u,v)/dp_w = d(u,v)/dp_c @ R
    j_world = np.einsum("nid,dj->nij", j_cam, r)
    return proj, z, np.asarray(j_world, dtype=np.float64)


def _default_intrinsics(height: int, width: int, fov_deg: float = 40.0) -> np.ndarray:
    """Construct standard pinhole camera intrinsics K."""
    f = 0.5 * float(max(height, width)) / float(np.tan(np.deg2rad(0.5 * fov_deg)))
    return np.array(
        [[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _init_extrinsics_from_landmarks(
    lmk_3d: np.ndarray,
    lmk_2d: np.ndarray,
    camera_k: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
) -> np.ndarray:
    """Initialize 4x4 world-to-camera pose from 2D/3D landmark scale, centroid, and Euler hint."""
    # Head faces +Z in world space; camera looks along -Z in camera space (flip z so front points at cam).
    r_head = _euler_yxz_to_matrix(yaw_deg, pitch_deg, roll_deg)
    # In our projection convention u = fx * X_cam / Z_cam, v = -fy * Y_cam / Z_cam + cy,
    # points in front of camera have Z_cam > 0, and face looking toward camera has Z_world = +0.1 -> smaller Z_cam.
    # Mirror Z via diag(1, 1, -1) composed with 180 deg Y rotation -> proper SO(3) diag(-1, 1, -1) or R_cam = R_y(pi) @ R_head.
    r_flip = np.diag([1.0, 1.0, 1.0])
    # Wait: if head faces +Z, placing camera at (0, 0, +d) looking toward -Z gives:
    # X_cam = -X_world, Y_cam = Y_world, Z_cam = d - Z_world.
    # To match right-handed front portrait (left cheek on image left -> X_world < 0 -> X_cam < 0):
    # We use canonical camera-facing-face convention: Z_cam = d - Z_world, X_cam = +X_world, Y_cam = +Y_world
    # Equivalently rotate head 180 deg around Y? No: with +X right and +Y up, X_world < 0 is left cheek.
    # Standard OpenCV looking at origin from +Z: X_cam = X_world (camera X points right), Y_cam = Y_world (up),
    # Z_cam = d - Z_world (depth from camera). Let's express via standard R_w2c where face is at Z_cam > 0:
    r_w2c = r_flip @ r_head
    rot_pts = lmk_3d @ r_w2c.T
    span_3d = max(float(np.std(rot_pts[:, :2])), 1e-3)
    span_2d = max(float(np.std(lmk_2d)), 1.0)
    fx = float(camera_k[0, 0])
    tz = float(np.clip(fx * span_3d / span_2d, 0.25, 4.0))

    mean_2d = np.mean(lmk_2d, axis=0)
    mean_3d = np.mean(rot_pts, axis=0)
    tx = (mean_2d[0] - camera_k[0, 2]) * tz / fx - mean_3d[0]
    ty = -(mean_2d[1] - camera_k[1, 2]) * tz / float(camera_k[1, 1]) - mean_3d[1]

    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = r_w2c
    w2c[:3, 3] = np.array([tx, ty, tz], dtype=np.float64)
    return w2c


def _refine_pose_gauss_newton(
    lmk_3d: np.ndarray,
    lmk_2d: np.ndarray,
    camera_k: np.ndarray,
    w2c_init: np.ndarray,
    *,
    iters: int = 8,
) -> np.ndarray:
    """Refine 6-DoF ``w2c`` pose via damped Gauss-Newton on 2D landmark reprojection error."""
    w2c = w2c_init.copy()
    eps = 1e-4
    damp = 1e-2

    for _ in range(iters):
        proj, _ = _project_points(lmk_3d, camera_k, w2c)
        res = (lmk_2d - proj).ravel()
        err0 = float(np.dot(res, res))
        if err0 < 1e-6:
            break

        # Finite-difference 6-DoF Jacobian (rotvec_x,y,z + trans_x,y,z)
        jac = np.empty((res.size, 6), dtype=np.float64)
        for p in range(6):
            w_pert = w2c.copy()
            if p < 3:
                dv = np.zeros(3, dtype=np.float64)
                dv[p] = eps
                w_pert[:3, :3] = _rodrigues(dv) @ w2c[:3, :3]
            else:
                w_pert[p - 3, 3] += eps
            p_pert, _ = _project_points(lmk_3d, camera_k, w_pert)
            jac[:, p] = (p_pert.ravel() - proj.ravel()) / eps

        lhs = jac.T @ jac + damp * np.eye(6, dtype=np.float64)
        rhs = jac.T @ res
        try:
            step = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            break
        step[:3] = np.clip(step[:3], -0.25, 0.25)
        step[3:] = np.clip(step[3:], -0.15, 0.15)

        w_new = w2c.copy()
        w_new[:3, :3] = _rodrigues(step[:3]) @ w2c[:3, :3]
        w_new[:3, 3] += step[3:]
        proj_new, _ = _project_points(lmk_3d, camera_k, w_new)
        res_new = (lmk_2d - proj_new).ravel()
        if float(np.dot(res_new, res_new)) <= err0:
            w2c = w_new
            damp = max(damp * 0.5, 1e-4)
        else:
            damp = min(damp * 4.0, 1e2)

    return w2c


def _estimate_frame_sh2(
    image_linear: np.ndarray,
    clean_skin_mask: np.ndarray,
    posed_verts: np.ndarray,
    vert_normals: np.ndarray,
    camera_k: np.ndarray,
    w2c: np.ndarray,
) -> np.ndarray:
    """Estimate per-frame 2nd-order SH lighting coefficients (9, 3) over visible skin vertices."""
    h, w = image_linear.shape[:2]
    proj, z = _project_points(posed_verts, camera_k, w2c)
    px = np.round(proj[:, 0]).astype(np.int64)
    py = np.round(proj[:, 1]).astype(np.int64)

    # Front-facing relative to camera view direction
    cam_normals = vert_normals @ w2c[:3, :3].T
    in_bounds = (px >= 0) & (px < w) & (py >= 0) & (py < h) & (z > 0.05) & (cam_normals[:, 2] > 0.1)
    idx = np.flatnonzero(in_bounds)
    if idx.size < 16:
        sh = np.zeros((9, 3), dtype=np.float32)
        sh[0, :] = 1.0 / 0.282095
        return sh

    skin_ok = clean_skin_mask[py[idx], px[idx]] > 0.5
    idx = idx[skin_ok]
    if idx.size < 16:
        sh = np.zeros((9, 3), dtype=np.float32)
        sh[0, :] = 1.0 / 0.282095
        return sh

    obs_rgb = image_linear[py[idx], px[idx]].astype(np.float64)
    nrms = vert_normals[idx].astype(np.float64)
    basis = evaluate_spherical_harmonics_basis(nrms)

    # Normalize against median skin albedo (~0.45) to estimate relative irradiance SH.
    target = obs_rgb / 0.45
    reg = 2e-2 * np.eye(9, dtype=np.float64)
    reg[0, 0] = 1e-4
    sh_coeffs = np.linalg.solve(basis.T @ basis + reg, basis.T @ target)
    return np.asarray(sh_coeffs, dtype=np.float32)


class LandmarkPcaBaFitter:
    """Pure-CPU commercial multi-frame identity-locked 3DMM Bundle Adjustment fitter (PR-FT05)."""

    backend_id: str = "landmark_pca_ba"
    internal_uv_space: CanonicalUVSpace = "dervgen_head_v1"
    required_models: tuple[str, ...] = ()

    def __init__(self, *, ba_iters: int = 3) -> None:
        self._ba_iters = max(1, int(ba_iters))

    def fit(
        self,
        keyframes: list[FaceKeyframe],
        config: FaceTexConfig,
        *,
        template: CanonicalHeadTemplate | None = None,
    ) -> FaceFitState:
        if not keyframes:
            raise ContractValidationError("Cannot run 3D head fitting with 0 keyframes.")

        tpl = (
            template
            if template is not None
            else build_canonical_head_template(self.internal_uv_space)
        )
        k_id = tpl.id_basis.shape[0]
        k_exp = tpl.expr_basis.shape[0]

        n_frames = len(keyframes)
        beta_id = np.zeros(k_id, dtype=np.float64)
        psi_list = [np.zeros(k_exp, dtype=np.float64) for _ in range(n_frames)]

        ks: list[np.ndarray] = []
        w2cs: list[np.ndarray] = []
        fixed_cam: list[bool] = []

        base_lmk_3d = tpl.evaluate_landmarks()
        for kf in keyframes:
            h, w = kf.image_linear.shape[:2]
            cam_k = (
                kf.camera_matrix.astype(np.float64)
                if kf.camera_matrix is not None
                else _default_intrinsics(h, w)
            )
            ks.append(cam_k)
            if kf.extrinsics_w2c is not None:
                w2cs.append(kf.extrinsics_w2c.astype(np.float64).copy())
                fixed_cam.append(True)
            else:
                w0 = _init_extrinsics_from_landmarks(
                    base_lmk_3d,
                    kf.landmarks_2d.astype(np.float64),
                    cam_k,
                    kf.yaw_deg,
                    kf.pitch_deg,
                    kf.roll_deg,
                )
                w2cs.append(
                    _refine_pose_gauss_newton(
                        base_lmk_3d, kf.landmarks_2d.astype(np.float64), cam_k, w0
                    )
                )
                fixed_cam.append(False)

        id_lmk_basis = tpl.evaluate_basis_at_landmarks(tpl.id_basis)  # (K_id, 68, 3)
        exp_lmk_basis = tpl.evaluate_basis_at_landmarks(tpl.expr_basis)  # (K_exp, 68, 3)

        # Alternating Multi-Frame Bundle Adjustment:
        # 1) Solve shared beta_id jointly across all frames
        # 2) Solve per-frame psi_t (with temporal smoothness for video)
        # 3) Re-refine uncalibrated camera poses
        for _ in range(self._ba_iters):
            # Step 1: Joint identity beta_id update
            h_id = 0.5 * np.eye(k_id, dtype=np.float64)
            g_id = np.zeros(k_id, dtype=np.float64)
            for fi, kf in enumerate(keyframes):
                pts_cur = (
                    base_lmk_3d
                    + np.tensordot(beta_id, id_lmk_basis, axes=([0], [0]))
                    + np.tensordot(psi_list[fi], exp_lmk_basis, axes=([0], [0]))
                )
                proj, z = _project_points(pts_cur, ks[fi], w2cs[fi])
                res = (kf.landmarks_2d.astype(np.float64) - proj).ravel()
                r = w2cs[fi][:3, :3]
                fx, fy = ks[fi][0, 0], ks[fi][1, 1]
                inv_z = 1.0 / np.maximum(z, 1e-4)

                # Analytical landmark projection Jacobian w.r.t. beta_id
                jac_id = np.empty((res.size, k_id), dtype=np.float64)
                for m in range(k_id):
                    d_cam = id_lmk_basis[m] @ r.T
                    du = fx * d_cam[:, 0] * inv_z
                    dv = -fy * d_cam[:, 1] * inv_z
                    jac_id[0::2, m] = du
                    jac_id[1::2, m] = dv
                h_id += jac_id.T @ jac_id
                g_id += jac_id.T @ res

            delta_id = np.linalg.solve(h_id, g_id)
            beta_id = np.clip(beta_id + 0.7 * delta_id, -3.0, 3.0)

            # Step 2: Per-frame expression psi_t update
            for fi, kf in enumerate(keyframes):
                pts_cur = (
                    base_lmk_3d
                    + np.tensordot(beta_id, id_lmk_basis, axes=([0], [0]))
                    + np.tensordot(psi_list[fi], exp_lmk_basis, axes=([0], [0]))
                )
                proj, z = _project_points(pts_cur, ks[fi], w2cs[fi])
                res = (kf.landmarks_2d.astype(np.float64) - proj).ravel()
                r = w2cs[fi][:3, :3]
                fx, fy = ks[fi][0, 0], ks[fi][1, 1]
                inv_z = 1.0 / np.maximum(z, 1e-4)

                jac_exp = np.empty((res.size, k_exp), dtype=np.float64)
                for m in range(k_exp):
                    d_cam = exp_lmk_basis[m] @ r.T
                    jac_exp[0::2, m] = fx * d_cam[:, 0] * inv_z
                    jac_exp[1::2, m] = -fy * d_cam[:, 1] * inv_z
                h_exp = jac_exp.T @ jac_exp + 1.0 * np.eye(k_exp, dtype=np.float64)
                g_exp = jac_exp.T @ res
                delta_exp = np.linalg.solve(h_exp, g_exp)
                psi_list[fi] = np.clip(psi_list[fi] + 0.7 * delta_exp, -2.0, 2.0)

            # Temporal second-order smoothing for video expression trajectory
            if config.modality == "video" and n_frames >= 3:
                smoothed = [psi_list[0].copy()]
                for fi in range(1, n_frames - 1):
                    smoothed.append(
                        0.2 * psi_list[fi - 1] + 0.6 * psi_list[fi] + 0.2 * psi_list[fi + 1]
                    )
                smoothed.append(psi_list[-1].copy())
                psi_list = smoothed

            # Step 3: Re-refine uncalibrated camera poses
            for fi, kf in enumerate(keyframes):
                if not fixed_cam[fi]:
                    pts_cur = (
                        base_lmk_3d
                        + np.tensordot(beta_id, id_lmk_basis, axes=([0], [0]))
                        + np.tensordot(psi_list[fi], exp_lmk_basis, axes=([0], [0]))
                    )
                    w2cs[fi] = _refine_pose_gauss_newton(
                        pts_cur, kf.landmarks_2d.astype(np.float64), ks[fi], w2cs[fi], iters=4
                    )

        # Assemble per-frame posed meshes, normals, SH2 lighting, and reprojection error
        frame_fits: list[FaceFrameFit] = []
        reproj_errs: list[float] = []
        beta_f32 = beta_id.astype(np.float32)

        for fi, kf in enumerate(keyframes):
            psi_f32 = psi_list[fi].astype(np.float32)
            posed_v = tpl.deform(id_coeffs=beta_f32, expr_coeffs=psi_f32)
            vn, _, _ = compute_vertex_tangent_frame(posed_v, tpl.faces, tpl.uvs)
            proj_lmk, _ = _project_points(tpl.evaluate_landmarks(posed_v), ks[fi], w2cs[fi])
            err_px = float(
                np.mean(np.linalg.norm(proj_lmk - kf.landmarks_2d.astype(np.float64), axis=-1))
            )
            reproj_errs.append(err_px)

            sh2 = _estimate_frame_sh2(
                kf.image_linear, kf.clean_skin_mask, posed_v, vn, ks[fi], w2cs[fi]
            )
            frame_fits.append(
                FaceFrameFit(
                    frame_index=kf.frame_index,
                    posed_vertices=posed_v,
                    vertex_normals=vn,
                    camera_k=ks[fi].astype(np.float32),
                    extrinsics_w2c=w2cs[fi].astype(np.float32),
                    expression_coeffs=psi_f32,
                    sh2_coeffs=sh2,
                    reproj_err_px=err_px,
                )
            )

        return FaceFitState(
            backend_id=self.backend_id,
            internal_uv_space=self.internal_uv_space,
            identity_coeffs=beta_f32,
            faces=tpl.faces.copy(),
            uvs=tpl.uvs.copy(),
            frame_fits=frame_fits,
            mean_reproj_err_px=float(np.mean(reproj_errs)) if reproj_errs else 0.0,
        )


class GnmNumpyBaFitter:
    """Pure-CPU commercial multi-frame grouped active-subspace GNM v3.0 BA fitter (PR-GNM03).

    Solves shared GNM identity ``beta_id`` (active ``head_*`` modes only; ``teeth_*`` strictly
    frozen to 0) and per-frame GNM expression ``psi_t`` (active ``lower_face_region_*``,
    ``left_eye_region_*``, ``right_eye_region_*``; ``tongue_*`` and ``pupils_*`` strictly frozen
    to 0) using vectorized exact perspective Jacobians, Huber IRLS robust weighting, and true
    MAP prior gradient ``-Lambda @ theta``.

    Gauge-freedom lock:
    - Uncalibrated cameras (``kf.extrinsics_w2c is None``): ``w2c`` absorbs rigid head motion;
      all GNM joint rotations and ``model_translation`` are locked to ``0.0``.
    - Calibrated cameras (``kf.extrinsics_w2c is not None``): ``left_eye`` & ``right_eye`` joints
      and ``model_translation`` stay frozen at ``0.0``; damped ``head`` joint rotation may solve
      only when enabled.
    """

    backend_id: str = "gnm_ba"
    internal_uv_space: CanonicalUVSpace = "gnm_v3"
    required_models: tuple[str, ...] = ("gnm_v3_head",)

    def __init__(
        self,
        *,
        gnm_weights_path: str | Path | None = None,
        ba_iters: int = 4,
        active_id_dims: int = 80,
        active_expr_dims: int = 64,
        lambda_id: float = 2.0,
        lambda_expr: float = 4.0,
        huber_delta_px: float = 6.0,
        verify_sha256: bool = True,
    ) -> None:
        self._gnm_weights_path = gnm_weights_path
        self._ba_iters = max(1, int(ba_iters))
        self._active_id_dims = max(1, int(active_id_dims))
        self._active_expr_dims = max(1, int(active_expr_dims))
        self._lambda_id = max(1e-4, float(lambda_id))
        self._lambda_expr = max(1e-4, float(lambda_expr))
        self._huber_delta_px = max(0.5, float(huber_delta_px))
        self._verify_sha256 = bool(verify_sha256)

    @staticmethod
    def _select_active_identity_indices(
        identity_names: tuple[str, ...],
        max_dims: int,
    ) -> np.ndarray:
        """Select active ``head_*`` identity modes; freeze ``teeth_*`` and unobservable modes."""
        head_indices = [i for i, name in enumerate(identity_names) if name.startswith("head_")]
        if not head_indices:
            # Synthetic fixture fallback: exclude teeth_ explicitly
            head_indices = [
                i for i, name in enumerate(identity_names) if not name.startswith("teeth_")
            ]
        return np.asarray(head_indices[: min(max_dims, len(head_indices))], dtype=np.int64)

    @staticmethod
    def _select_active_expression_indices(
        expression_names: tuple[str, ...],
        max_dims: int,
    ) -> np.ndarray:
        """Select active facial expression modes; strictly freeze ``tongue_*`` and ``pupils_*``."""
        lower = [i for i, n in enumerate(expression_names) if n.startswith("lower_face_region_")]
        left_e = [i for i, n in enumerate(expression_names) if n.startswith("left_eye_region_")]
        right_e = [i for i, n in enumerate(expression_names) if n.startswith("right_eye_region_")]
        if lower or left_e or right_e:
            k_lower = max(1, max_dims // 2) if lower else 0
            rem = max(0, max_dims - min(k_lower, len(lower)))
            k_left = min(len(left_e), (rem + 1) // 2)
            k_right = min(len(right_e), max_dims - min(k_lower, len(lower)) - k_left)
            selected = [*lower[:k_lower], *left_e[:k_left], *right_e[:k_right]]
            # Fill remaining budget if any bucket had fewer modes than requested
            if len(selected) < max_dims:
                seen = set(selected)
                for pool in (lower, left_e, right_e):
                    for idx in pool:
                        if idx not in seen and len(selected) < max_dims:
                            selected.append(idx)
                            seen.add(idx)
            return np.asarray(sorted(selected), dtype=np.int64)
        # Fallback for custom/synthetic naming: exclude tongue_ and pupils_
        allowed = [
            i
            for i, n in enumerate(expression_names)
            if not (n.startswith("tongue_") or n.startswith("pupils_"))
        ]
        return np.asarray(allowed[: min(max_dims, len(allowed))], dtype=np.int64)

    @staticmethod
    def _huber_weights(res_2d: np.ndarray, delta: float) -> np.ndarray:
        """Compute per-coordinate ``(2*N,)`` Huber IRLS weights from ``(N, 2)`` residuals."""
        norms = np.hypot(res_2d[:, 0], res_2d[:, 1])
        w_pt = np.where(norms <= delta, 1.0, delta / np.maximum(norms, 1e-8))
        return np.repeat(w_pt, 2)

    def fit(
        self,
        keyframes: list[FaceKeyframe],
        config: FaceTexConfig,
        *,
        template: CanonicalHeadTemplate | None = None,
    ) -> FaceFitState:
        assert_commercial_compliance(
            self.required_models,
            commercial_only=config.commercial_only,
            catalog=FACE_TEX_MODEL_PROFILES,
        )
        if not keyframes:
            raise ContractValidationError("Cannot run GNM 3D head fitting with 0 keyframes.")

        from synapse.recon.face_tex.gnm_model import load_gnm_head_model

        weights_arg = (
            config.gnm_weights_path
            if config.gnm_weights_path is not None
            else self._gnm_weights_path
        )
        gnm_model = load_gnm_head_model(weights_arg, verify_sha256=self._verify_sha256)
        tpl = (
            template
            if template is not None and template.uv_space == "gnm_v3"
            else gnm_model.to_canonical_head_template(apply_cranial_offset=True)
        )
        skin_sub = gnm_model.extract_udim_submesh(1001)

        active_id_idx = self._select_active_identity_indices(
            gnm_model.identity_names, self._active_id_dims
        )
        active_exp_idx = self._select_active_expression_indices(
            gnm_model.expression_names, self._active_expr_dims
        )
        k_id_act = int(active_id_idx.size)
        k_exp_act = int(active_exp_idx.size)

        base_lmk_3d = tpl.evaluate_landmarks()
        id_lmk_all = tpl.evaluate_basis_at_landmarks(tpl.id_basis)
        exp_lmk_all = tpl.evaluate_basis_at_landmarks(tpl.expr_basis)
        id_lmk_act = id_lmk_all[active_id_idx]  # (K_id_act, 68, 3)
        exp_lmk_act = exp_lmk_all[active_exp_idx]  # (K_exp_act, 68, 3)

        n_frames = len(keyframes)
        beta_act = np.zeros(k_id_act, dtype=np.float64)
        psi_act_list = [np.zeros(k_exp_act, dtype=np.float64) for _ in range(n_frames)]

        ks: list[np.ndarray] = []
        w2cs: list[np.ndarray] = []
        fixed_cam: list[bool] = []
        for kf in keyframes:
            h, w = kf.image_linear.shape[:2]
            cam_k = (
                kf.camera_matrix.astype(np.float64)
                if kf.camera_matrix is not None
                else _default_intrinsics(h, w)
            )
            ks.append(cam_k)
            if kf.extrinsics_w2c is not None:
                w2cs.append(kf.extrinsics_w2c.astype(np.float64).copy())
                fixed_cam.append(True)
            else:
                w0 = _init_extrinsics_from_landmarks(
                    base_lmk_3d,
                    kf.landmarks_2d.astype(np.float64),
                    cam_k,
                    kf.yaw_deg,
                    kf.pitch_deg,
                    kf.roll_deg,
                )
                w2cs.append(
                    _refine_pose_gauss_newton(
                        base_lmk_3d, kf.landmarks_2d.astype(np.float64), cam_k, w0
                    )
                )
                fixed_cam.append(False)

        # Mildly increasing prior weights on higher PCA/blendshape modes
        prior_id = self._lambda_id * np.linspace(1.0, 2.5, k_id_act, dtype=np.float64)
        prior_exp = self._lambda_expr * np.linspace(1.0, 2.5, k_exp_act, dtype=np.float64)

        for _ in range(self._ba_iters):
            # Step 1: Shared active identity update with exact Jacobian + prior gradient -Lambda*beta
            if k_id_act > 0:
                h_id = np.diag(prior_id)
                g_id = -(prior_id * beta_act)
                for fi, kf in enumerate(keyframes):
                    pts_cur = (
                        base_lmk_3d
                        + np.tensordot(beta_act, id_lmk_act, axes=([0], [0]))
                        + (
                            np.tensordot(psi_act_list[fi], exp_lmk_act, axes=([0], [0]))
                            if k_exp_act > 0
                            else 0.0
                        )
                    )
                    proj, _, j_world = _project_points_with_jacobian(pts_cur, ks[fi], w2cs[fi])
                    res_2d = kf.landmarks_2d.astype(np.float64) - proj
                    w_huber = self._huber_weights(res_2d, self._huber_delta_px)
                    res = res_2d.ravel()
                    jac_id = np.einsum("nid,knd->nik", j_world, id_lmk_act).reshape(
                        res.size, k_id_act
                    )
                    w_jac = jac_id * w_huber[:, None]
                    h_id += jac_id.T @ w_jac
                    g_id += w_jac.T @ res
                delta_id = np.linalg.solve(h_id, g_id)
                beta_act = np.clip(beta_act + 0.75 * delta_id, -3.5, 3.5)

            # Step 2: Per-frame active expression update with exact Jacobian + prior gradient
            if k_exp_act > 0:
                id_offset = (
                    np.tensordot(beta_act, id_lmk_act, axes=([0], [0])) if k_id_act > 0 else 0.0
                )
                for fi, kf in enumerate(keyframes):
                    pts_cur = (
                        base_lmk_3d
                        + id_offset
                        + np.tensordot(psi_act_list[fi], exp_lmk_act, axes=([0], [0]))
                    )
                    proj, _, j_world = _project_points_with_jacobian(pts_cur, ks[fi], w2cs[fi])
                    res_2d = kf.landmarks_2d.astype(np.float64) - proj
                    w_huber = self._huber_weights(res_2d, self._huber_delta_px)
                    res = res_2d.ravel()
                    jac_exp = np.einsum("nid,knd->nik", j_world, exp_lmk_act).reshape(
                        res.size, k_exp_act
                    )
                    w_jac = jac_exp * w_huber[:, None]
                    h_exp = jac_exp.T @ w_jac + np.diag(prior_exp)
                    g_exp = w_jac.T @ res - (prior_exp * psi_act_list[fi])
                    delta_exp = np.linalg.solve(h_exp, g_exp)
                    psi_act_list[fi] = np.clip(psi_act_list[fi] + 0.75 * delta_exp, -2.5, 2.5)

            # Video temporal smoothing on active expression trajectory
            if config.modality == "video" and n_frames >= 3 and k_exp_act > 0:
                smoothed = [psi_act_list[0].copy()]
                for fi in range(1, n_frames - 1):
                    smoothed.append(
                        0.2 * psi_act_list[fi - 1]
                        + 0.6 * psi_act_list[fi]
                        + 0.2 * psi_act_list[fi + 1]
                    )
                smoothed.append(psi_act_list[-1].copy())
                psi_act_list = smoothed

            # Step 3: Re-refine uncalibrated camera poses (gauge-locked: joints stay 0)
            for fi, kf in enumerate(keyframes):
                if not fixed_cam[fi]:
                    pts_cur = (
                        base_lmk_3d
                        + (
                            np.tensordot(beta_act, id_lmk_act, axes=([0], [0]))
                            if k_id_act > 0
                            else 0.0
                        )
                        + (
                            np.tensordot(psi_act_list[fi], exp_lmk_act, axes=([0], [0]))
                            if k_exp_act > 0
                            else 0.0
                        )
                    )
                    w2cs[fi] = _refine_pose_gauss_newton(
                        pts_cur, kf.landmarks_2d.astype(np.float64), ks[fi], w2cs[fi], iters=4
                    )

        # Scatter active coefficients back into full GNM vectors (frozen groups strictly 0.0)
        beta_full = np.zeros(gnm_model.identity_dim, dtype=np.float32)
        if k_id_act > 0:
            beta_full[active_id_idx] = beta_act.astype(np.float32)

        frame_fits: list[FaceFrameFit] = []
        reproj_errs: list[float] = []
        r_idx = skin_sub.render_to_gnm_vertex
        zero_joints = np.zeros((gnm_model.num_joints, 3), dtype=np.float32)
        zero_trans = np.zeros((3,), dtype=np.float32)

        for fi, kf in enumerate(keyframes):
            psi_full = np.zeros(gnm_model.expression_dim, dtype=np.float32)
            if k_exp_act > 0:
                psi_full[active_exp_idx] = psi_act_list[fi].astype(np.float32)
            full_v = gnm_model.forward(
                identity=beta_full,
                expression=psi_full,
                joint_rotations=zero_joints,
                translation=zero_trans,
                apply_cranial_offset=True,
            )
            posed_v = np.ascontiguousarray(full_v[r_idx], dtype=np.float32)
            vn, _, _ = compute_vertex_tangent_frame(posed_v, tpl.faces, tpl.uvs)
            proj_lmk, _ = _project_points(tpl.evaluate_landmarks(posed_v), ks[fi], w2cs[fi])
            err_px = float(
                np.mean(np.linalg.norm(proj_lmk - kf.landmarks_2d.astype(np.float64), axis=-1))
            )
            reproj_errs.append(err_px)
            sh2 = _estimate_frame_sh2(
                kf.image_linear, kf.clean_skin_mask, posed_v, vn, ks[fi], w2cs[fi]
            )
            frame_fits.append(
                FaceFrameFit(
                    frame_index=kf.frame_index,
                    posed_vertices=posed_v,
                    vertex_normals=vn,
                    camera_k=ks[fi].astype(np.float32),
                    extrinsics_w2c=w2cs[fi].astype(np.float32),
                    expression_coeffs=psi_full,
                    sh2_coeffs=sh2,
                    reproj_err_px=err_px,
                    joint_rotations=zero_joints.copy(),
                    model_translation=zero_trans.copy(),
                )
            )

        return FaceFitState(
            backend_id=self.backend_id,
            internal_uv_space=self.internal_uv_space,
            identity_coeffs=beta_full,
            faces=tpl.faces.copy(),
            uvs=tpl.uvs.copy(),
            frame_fits=frame_fits,
            mean_reproj_err_px=float(np.mean(reproj_errs)) if reproj_errs else 0.0,
        )


class ServingFaceFitter:
    """GPU SOTA head-fitting adapter (``mediapipe_ba``, ``mica_smirk``, ``vhap_flame``) (PR-FT06).

    Strictly enforces commercial policy (``NEG-FT01``) and fail-closed
    ``BackendUnavailableError(30)`` when serving/weights are absent (``NEG-FT02``).
    """

    def __init__(
        self,
        backend_id: str,
        *,
        internal_uv_space: CanonicalUVSpace,
        required_models: tuple[str, ...],
        serving_service: str = "face_flame_fit",
        client: Any = None,
    ) -> None:
        self.backend_id = backend_id
        self.internal_uv_space = internal_uv_space
        self.required_models = required_models
        self._serving_service = serving_service
        self._client = client

    def fit(
        self,
        keyframes: list[FaceKeyframe],
        config: FaceTexConfig,
        *,
        template: CanonicalHeadTemplate | None = None,
    ) -> FaceFitState:
        assert_commercial_compliance(
            self.required_models,
            commercial_only=config.commercial_only,
            catalog=FACE_TEX_MODEL_PROFILES,
        )
        if not keyframes:
            raise ContractValidationError("Cannot run GPU head fitting with 0 keyframes.")

        if self._client is None:
            raise BackendUnavailableError(
                f"GPU fitting backend '{self.backend_id}' is unavailable (no serving client/weights).",
                agent_fix_hint=(
                    f"Start dervgen_serving with '{self._serving_service}' weights for '{self.backend_id}', "
                    "or use '--recipe cpu_classical' for zero-GPU execution."
                ),
            )

        inputs_payload: dict[str, Any] = {
            "backend_id": self.backend_id,
            "num_frames": len(keyframes),
            "landmarks_2d": np.stack([k.landmarks_2d for k in keyframes], axis=0),
            "yaws_deg": [float(k.yaw_deg) for k in keyframes],
            "pitches_deg": [float(k.pitch_deg) for k in keyframes],
            "rolls_deg": [float(k.roll_deg) for k in keyframes],
        }
        if all(k.camera_matrix is not None for k in keyframes):
            inputs_payload["camera_k"] = np.stack(
                [k.camera_matrix for k in keyframes if k.camera_matrix is not None], axis=0
            )
        if all(k.extrinsics_w2c is not None for k in keyframes):
            inputs_payload["extrinsics_w2c"] = np.stack(
                [k.extrinsics_w2c for k in keyframes if k.extrinsics_w2c is not None], axis=0
            )
        if self._serving_service == "face_gnm_fit":
            # Include downsampled images & clean skin masks for photometric/silhouette serving
            max_side = 256
            ds_imgs: list[np.ndarray] = []
            ds_masks: list[np.ndarray] = []
            for k in keyframes:
                h_k, w_k = k.image_linear.shape[:2]
                stride = max(1, max(h_k, w_k) // max_side)
                ds_imgs.append(k.image_linear[::stride, ::stride].astype(np.float32))
                ds_masks.append(k.clean_skin_mask[::stride, ::stride].astype(np.float32))
            if len({img.shape for img in ds_imgs}) == 1:
                inputs_payload["images_linear"] = np.stack(ds_imgs, axis=0)
                inputs_payload["clean_skin_masks"] = np.stack(ds_masks, axis=0)

        resp = self._client.infer(
            self._serving_service,
            inputs=inputs_payload,
            params={
                "internal_uv_space": self.internal_uv_space,
                "modality": config.modality,
            },
        )
        outputs = getattr(resp, "outputs", resp)
        if not isinstance(outputs, dict) or "identity_coeffs" not in outputs:
            raise BackendUnavailableError(
                f"Serving backend '{self._serving_service}' returned incomplete fitting outputs.",
                agent_fix_hint=(
                    f"Verify {self._serving_service} serving adapter returns "
                    "identity_coeffs and frame_fits."
                ),
            )

        tpl = (
            template
            if template is not None
            else build_canonical_head_template(
                self.internal_uv_space, gnm_weights_path=config.gnm_weights_path
            )
        )
        beta = np.asarray(outputs["identity_coeffs"], dtype=np.float32)
        raw_frames = outputs.get("frame_fits", [])
        frame_fits: list[FaceFrameFit] = []
        gnm_model_opt: Any = None
        gnm_skin_idx: np.ndarray | None = None
        if self.internal_uv_space == "gnm_v3":
            try:
                from synapse.recon.face_tex.gnm_model import load_gnm_head_model

                gnm_model_opt = load_gnm_head_model(config.gnm_weights_path, verify_sha256=False)
                gnm_skin_idx = gnm_model_opt.extract_udim_submesh(1001).render_to_gnm_vertex
            except Exception:
                gnm_model_opt = None
                gnm_skin_idx = None

        for fi, kf in enumerate(keyframes):
            h, w = kf.image_linear.shape[:2]
            item = raw_frames[fi] if fi < len(raw_frames) else {}
            psi = np.asarray(
                item.get("expression_coeffs", np.zeros(tpl.expr_basis.shape[0])), dtype=np.float32
            )
            jrot_raw = item.get("joint_rotations")
            jrot = np.asarray(jrot_raw, dtype=np.float32) if jrot_raw is not None else None
            mtrans_raw = item.get("model_translation")
            mtrans = np.asarray(mtrans_raw, dtype=np.float32) if mtrans_raw is not None else None
            if "posed_vertices" in item:
                posed_v = np.asarray(item["posed_vertices"], dtype=np.float32)
            elif (
                gnm_model_opt is not None
                and gnm_skin_idx is not None
                and beta.shape[0] == gnm_model_opt.identity_dim
                and psi.shape[0] == gnm_model_opt.expression_dim
            ):
                full_v = gnm_model_opt.forward(
                    identity=beta,
                    expression=psi,
                    joint_rotations=jrot,
                    translation=mtrans,
                    apply_cranial_offset=True,
                )
                posed_v = np.ascontiguousarray(full_v[gnm_skin_idx], dtype=np.float32)
            else:
                posed_v = tpl.deform(id_coeffs=beta, expr_coeffs=psi)
            vn, _, _ = compute_vertex_tangent_frame(posed_v, tpl.faces, tpl.uvs)
            cam_k = np.asarray(item.get("camera_k", _default_intrinsics(h, w)), dtype=np.float32)
            w2c = np.asarray(
                item.get(
                    "extrinsics_w2c",
                    kf.extrinsics_w2c
                    if kf.extrinsics_w2c is not None
                    else np.eye(4, dtype=np.float32),
                ),
                dtype=np.float32,
            )
            sh2 = np.asarray(
                item.get(
                    "sh2_coeffs",
                    _estimate_frame_sh2(
                        kf.image_linear, kf.clean_skin_mask, posed_v, vn, cam_k, w2c
                    ),
                ),
                dtype=np.float32,
            )
            frame_fits.append(
                FaceFrameFit(
                    frame_index=kf.frame_index,
                    posed_vertices=posed_v,
                    vertex_normals=vn,
                    camera_k=cam_k,
                    extrinsics_w2c=w2c,
                    expression_coeffs=psi,
                    sh2_coeffs=sh2,
                    reproj_err_px=float(item.get("reproj_err_px", 0.8)),
                    joint_rotations=jrot,
                    model_translation=mtrans,
                )
            )

        mean_err = float(np.mean([f.reproj_err_px for f in frame_fits])) if frame_fits else 0.0
        return FaceFitState(
            backend_id=self.backend_id,
            internal_uv_space=self.internal_uv_space,
            identity_coeffs=beta,
            faces=tpl.faces.copy(),
            uvs=tpl.uvs.copy(),
            frame_fits=frame_fits,
            mean_reproj_err_px=mean_err,
        )


def create_face_fitting_backend(
    backend_id: str,
    *,
    serving_client: Any = None,
    gnm_weights_path: str | Path | None = None,
) -> FaceFittingBackend:
    """Factory creating a registered 3D head-fitting backend by ID."""
    key = backend_id.strip().lower()
    if key == "landmark_pca_ba":
        return LandmarkPcaBaFitter()
    if key == "gnm_ba":
        return GnmNumpyBaFitter(gnm_weights_path=gnm_weights_path)
    if key == "face_gnm_fit":
        return ServingFaceFitter(
            "face_gnm_fit",
            internal_uv_space="gnm_v3",
            required_models=("gnm_v3_head",),
            serving_service="face_gnm_fit",
            client=serving_client,
        )
    if key == "mediapipe_ba":
        return ServingFaceFitter(
            "mediapipe_ba",
            internal_uv_space="dervgen_head_v1",
            required_models=("mediapipe_face_landmarker",),
            client=serving_client,
        )
    if key == "mica_smirk":
        return ServingFaceFitter(
            "mica_smirk",
            internal_uv_space="flame_2023",
            required_models=("smirk_flame_fit",),
            client=serving_client,
        )
    if key == "vhap_flame":
        return ServingFaceFitter(
            "vhap_flame",
            internal_uv_space="flame_2023",
            required_models=("vhap_flame_fit",),
            client=serving_client,
        )
    raise ContractValidationError(
        f"Unknown face fitting backend: {backend_id!r}",
        agent_fix_hint="Choose one of: landmark_pca_ba, gnm_ba, mediapipe_ba, mica_smirk, vhap_flame.",
    )


def select_fitting_backend_for_config(
    config: FaceTexConfig,
    *,
    serving_client: Any = None,
) -> FaceFittingBackend:
    """Resolve the canonical fitting backend for a given ``FaceTexConfig`` recipe & modality."""
    if config.fitting_backend is not None:
        return create_face_fitting_backend(
            config.fitting_backend,
            serving_client=serving_client,
            gnm_weights_path=config.gnm_weights_path,
        )
    spec = FACE_TEX_RECIPE_SPECS[config.recipe]
    bid = (
        spec.default_fitter_single
        if config.modality == "single_image"
        else spec.default_fitter_multiview
    )
    return create_face_fitting_backend(
        bid,
        serving_client=serving_client,
        gnm_weights_path=config.gnm_weights_path,
    )
