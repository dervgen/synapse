"""CIELAB color distance and Z-buffered triangle projection helpers for de-lighting."""

from __future__ import annotations

import numpy as np

from synapse.recon.types import CameraExtrinsics


def _rgb_to_lab(rgb: np.ndarray, is_linear: bool = False) -> np.ndarray:
    """Convert RGB [0,1] to CIELAB."""
    try:
        from synapse.style.aces_color import rgb_to_lab as _style_rgb_to_lab

        return _style_rgb_to_lab(rgb, is_linear=is_linear)
    except (ImportError, AttributeError):
        pass

    if is_linear:
        lin = np.asarray(rgb, dtype=np.float64)
    else:
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

    xn, yn, zn = 0.95047, 1.0, 1.08883
    fx = x / xn
    fy = y / yn
    fz = z / zn

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx = np.where(fx > eps, np.cbrt(fx), (kappa * fx + 16.0) / 116.0)
    fy = np.where(fy > eps, np.cbrt(fy), (kappa * fy + 16.0) / 116.0)
    fz = np.where(fz > eps, np.cbrt(fz), (kappa * fz + 16.0) / 116.0)

    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1)


def _delta_e_76(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIE76 Delta-E distance (Euclidean in Lab space)."""
    return np.sqrt(np.sum((lab1 - lab2) ** 2, axis=-1))


def _delta_e_00(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIE Delta-E 2000 distance (CIEDE2000)."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.sqrt(a1**2 + b1**2)
    C2 = np.sqrt(a2**2 + b2**2)
    C_bar = (C1 + C2) / 2.0
    C_bar_7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar_7 / (C_bar_7 + 25.0**7)))

    a1p = a1 * (1.0 + G)
    a2p = a2 * (1.0 + G)
    C1p = np.sqrt(a1p**2 + b1**2)
    C2p = np.sqrt(a2p**2 + b2**2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    dhp = np.where(
        C1p * C2p == 0.0,
        0.0,
        np.where(
            np.abs(h2p - h1p) <= 180.0,
            h2p - h1p,
            np.where(h2p - h1p > 180.0, h2p - h1p - 360.0, h2p - h1p + 360.0),
        ),
    )
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2.0))

    Lp_bar = (L1 + L2) / 2.0
    Cp_bar = (C1p + C2p) / 2.0

    hp_bar = np.where(
        C1p * C2p == 0.0,
        h1p + h2p,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            (h1p + h2p) / 2.0,
            np.where(h1p + h2p < 360.0, (h1p + h2p + 360.0) / 2.0, (h1p + h2p - 360.0) / 2.0),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )

    SL = 1.0 + 0.015 * (Lp_bar - 50.0) ** 2 / np.sqrt(20.0 + (Lp_bar - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T

    Cp_bar_7 = Cp_bar**7
    RT = (
        -2.0
        * np.sqrt(Cp_bar_7 / (Cp_bar_7 + 25.0**7))
        * np.sin(np.radians(60.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))))
    )

    dE: np.ndarray = np.sqrt(
        (dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)
    )
    return dE


def _ensure_linear(radiance: np.ndarray, *, is_uint8: bool) -> np.ndarray:
    """Apply inverse sRGB gamma to bring radiance into linear space."""
    rad = np.asarray(radiance, dtype=np.float64)
    if is_uint8:
        return np.where(rad <= 0.04045, rad / 12.92, ((rad + 0.055) / 1.055) ** 2.4)

    if float(np.percentile(rad, 98)) <= 1.0:
        top10 = rad[rad > np.percentile(rad, 90)]
        if len(top10) > 0 and float(np.mean(top10)) < 0.85:
            return np.where(rad <= 0.04045, rad / 12.92, ((rad + 0.055) / 1.055) ** 2.4)
    return rad


def _rasterize_triangles(
    verts: np.ndarray,
    nrms_world: np.ndarray,
    faces: np.ndarray,
    cam_R: np.ndarray,
    cam_t: np.ndarray,
    cam_pos: np.ndarray,
    h: int,
    w: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-Buffer complete triangle rasterization with quad fan-split."""
    normal_map = np.zeros((h, w, 3), dtype=np.float64)
    weight_map = np.zeros((h, w, 1), dtype=np.float64)
    depth_buf = np.full((h, w), np.inf, dtype=np.float64)

    tri_list: list[tuple[int, int, int]] = []
    if faces is not None and len(faces) > 0:
        f_arr = np.asarray(faces, dtype=np.int64)
        if f_arr.ndim == 2:
            if f_arr.shape[1] == 4:
                for q in f_arr:
                    d02 = float(np.linalg.norm(verts[q[0]] - verts[q[2]]))
                    d13 = float(np.linalg.norm(verts[q[1]] - verts[q[3]]))
                    if d02 <= d13:
                        tri_list.append((int(q[0]), int(q[1]), int(q[2])))
                        tri_list.append((int(q[0]), int(q[2]), int(q[3])))
                    else:
                        tri_list.append((int(q[1]), int(q[2]), int(q[3])))
                        tri_list.append((int(q[1]), int(q[3]), int(q[0])))
            elif f_arr.shape[1] >= 3:
                for tri in f_arr:
                    tri_list.append((int(tri[0]), int(tri[1]), int(tri[2])))

    if not tri_list:
        return normal_map, weight_map, depth_buf

    pts_cam = (cam_R @ verts.T).T + cam_t

    def _proj(p: np.ndarray) -> tuple[float, float, float]:
        z = max(float(p[2]), 0.01)
        return fx * float(p[0]) / z + cx, fy * float(p[1]) / z + cy, z

    for i0, i1, i2 in tri_list:
        p0, p1, p2 = pts_cam[i0], pts_cam[i1], pts_cam[i2]
        if p0[2] <= 0.01 and p1[2] <= 0.01 and p2[2] <= 0.01:
            continue

        sx0, sy0, z0 = _proj(p0)
        sx1, sy1, z1 = _proj(p1)
        sx2, sy2, z2 = _proj(p2)

        min_x = max(0, int(min(sx0, sx1, sx2)))
        max_x = min(w - 1, int(max(sx0, sx1, sx2)) + 1)
        min_y = max(0, int(min(sy0, sy1, sy2)))
        max_y = min(h - 1, int(max(sy0, sy1, sy2)) + 1)

        if min_x > max_x or min_y > max_y:
            continue

        area = abs((sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0))
        if area < 0.01:
            continue
        raster_area = (max_x - min_x + 1) * (max_y - min_y + 1)
        step = max(1, int(np.sqrt(raster_area / 2048)))

        denom = (sy1 - sy2) * (sx0 - sx2) + (sx2 - sx1) * (sy0 - sy2)
        if abs(denom) < 1e-8:
            continue
        inv_denom = 1.0 / denom

        n0 = nrms_world[i0]
        n1 = nrms_world[i1]
        n2 = nrms_world[i2]

        for py in range(min_y, max_y + 1, step):
            for px_i in range(min_x, max_x + 1, step):
                px_f, py_f = float(px_i) + 0.5, float(py) + 0.5
                lam0 = ((sy1 - sy2) * (px_f - sx2) + (sx2 - sx1) * (py_f - sy2)) * inv_denom
                lam1 = ((sy2 - sy0) * (px_f - sx2) + (sx0 - sx2) * (py_f - sy2)) * inv_denom
                lam2 = 1.0 - lam0 - lam1
                if lam0 < -0.001 or lam1 < -0.001 or lam2 < -0.001:
                    continue
                z_interp = lam0 * z0 + lam1 * z1 + lam2 * z2
                if z_interp < depth_buf[py, px_i]:
                    depth_buf[py, px_i] = z_interp
                    n_interp = lam0 * n0 + lam1 * n1 + lam2 * n2
                    n_len = np.linalg.norm(n_interp)
                    if n_len > 1e-8:
                        n_interp /= n_len
                    normal_map[py, px_i] = n_interp
                    world_pt = lam0 * verts[i0] + lam1 * verts[i1] + lam2 * verts[i2]
                    view_dir = world_pt - cam_pos
                    vd_len = np.linalg.norm(view_dir)
                    if vd_len > 1e-8:
                        view_dir /= vd_len
                    cos_t = max(0.0, float(np.dot(n_interp, -view_dir)))
                    weight_map[py, px_i, 0] = cos_t

    return normal_map, weight_map, depth_buf


def _project_mesh_to_view(
    vertices: np.ndarray,
    normals: np.ndarray,
    camera: CameraExtrinsics,
    h: int,
    w: int,
    faces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project mesh into a camera view with Z-buffer triangle rasterization."""
    verts = np.asarray(vertices, dtype=np.float64)
    nrms = np.asarray(normals, dtype=np.float64)

    T = np.asarray(camera.transform, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    cam_pos = np.asarray(camera.position, dtype=np.float64)

    fx = fy = float(max(h, w))
    cx, cy = w / 2.0, h / 2.0

    if faces is not None and len(faces) > 0:
        normal_map, weight_map, _depth = _rasterize_triangles(
            verts,
            nrms,
            faces,
            R,
            t,
            cam_pos,
            h,
            w,
            fx,
            fy,
            cx,
            cy,
        )
    else:
        normal_map = np.zeros((h, w, 3), dtype=np.float64)
        weight_map = np.zeros((h, w, 1), dtype=np.float64)
        depth_buf = np.full((h, w), np.inf, dtype=np.float64)

        pts_cam = (R @ verts.T).T + t
        z = pts_cam[:, 2]
        in_front = z > 0.01
        px = (fx * pts_cam[:, 0] / np.clip(z, 0.01, None) + cx).astype(np.int32)
        py = (fy * pts_cam[:, 1] / np.clip(z, 0.01, None) + cy).astype(np.int32)

        view_dirs = verts - cam_pos[np.newaxis, :]
        view_dist = np.maximum(np.linalg.norm(view_dirs, axis=-1, keepdims=True), 1e-8)
        view_dirs = view_dirs / view_dist
        cos_theta = np.clip(np.sum(nrms * (-view_dirs), axis=-1), 0.0, 1.0)

        valid = in_front & (px >= 0) & (px < w) & (py >= 0) & (py < h) & (cos_theta > 0.05)
        indices = np.where(valid)[0]
        for idx in indices:
            xi, yi, zi = int(px[idx]), int(py[idx]), float(z[idx])
            if zi < depth_buf[yi, xi]:
                depth_buf[yi, xi] = zi
                normal_map[yi, xi] = nrms[idx]
                weight_map[yi, xi, 0] = cos_theta[idx]

    valid_mask = weight_map[..., 0] > 0.0
    nrm_lens = np.maximum(np.linalg.norm(normal_map, axis=-1, keepdims=True), 1e-12)
    normal_map = normal_map / nrm_lens

    return normal_map, weight_map, valid_mask
