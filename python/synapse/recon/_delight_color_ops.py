"""CIELAB color distance and Z-buffered triangle projection helpers for de-lighting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from synapse.recon.types import CameraExtrinsics
from synapse.style.aces_color import (
    acescg_to_linear_srgb,
    ciede2000_delta_e,
    rgb_to_lab,
    srgb_to_linear,
)


def _rgb_to_lab(rgb: np.ndarray, is_linear: bool = False) -> np.ndarray:
    """Convert RGB [0,1] to CIELAB via ``synapse.style.aces_color`` SSOT."""
    return rgb_to_lab(rgb, is_linear=is_linear)


def _delta_e_76(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIE76 Delta-E distance (Euclidean in Lab space)."""
    return np.sqrt(np.sum((lab1 - lab2) ** 2, axis=-1))


def _delta_e_00(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIE Delta-E 2000 distance delegated to ``synapse.style.aces_color`` SSOT."""
    return ciede2000_delta_e(lab1, lab2)


@dataclass(frozen=True)
class ColorSpaceDesc:
    """Orthogonal color-space descriptor aligned with ``aether::color::ColorSpaceDesc``."""

    primaries: str
    white_point: str
    transfer: str

    @classmethod
    def srgb(cls) -> ColorSpaceDesc:
        return cls(primaries="srgb_709", white_point="d65", transfer="srgb")

    @classmethod
    def linear_srgb(cls) -> ColorSpaceDesc:
        return cls(primaries="srgb_709", white_point="d65", transfer="linear")

    @classmethod
    def acescg(cls) -> ColorSpaceDesc:
        return cls(primaries="aces_ap1", white_point="d60", transfer="linear")


_SUPPORTED_COLOR_SPACES: dict[tuple[str, str, str], str] = {
    ("srgb_709", "d65", "linear"): "linear_srgb",
    ("srgb_709", "d65", "srgb"): "srgb",
    ("aces_ap1", "d60", "linear"): "acescg",
}


def _resolve_color_space_key(color_space: str | ColorSpaceDesc | None) -> str:
    if isinstance(color_space, ColorSpaceDesc):
        key = (
            color_space.primaries.strip().lower(),
            color_space.white_point.strip().lower(),
            color_space.transfer.strip().lower(),
        )
        resolved = _SUPPORTED_COLOR_SPACES.get(key)
        if resolved is None:
            raise ValueError(
                f"Unsupported ColorSpaceDesc={color_space!r}; expected srgb(), linear_srgb(), or acescg() "
                "(PLAN-0285 NEG-285-06)."
            )
        return resolved
    if color_space is None or not str(color_space).strip():
        raise ValueError(
            "color_space must be explicitly specified ('linear', 'linear_srgb', 'srgb', 'acescg', or ColorSpaceDesc); "
            "heuristic gamma guessing is forbidden (PLAN-0285 NEG-285-06)."
        )
    cs = str(color_space).strip().lower()
    if cs in ("linear", "linear_srgb", "srgb", "acescg"):
        return cs
    raise ValueError(
        f"Unsupported color_space={color_space!r}; expected one of 'linear', 'linear_srgb', 'srgb', 'acescg'."
    )


def _ensure_linear(
    radiance: np.ndarray,
    *,
    color_space: str | ColorSpaceDesc | None = None,
    is_uint8: bool | None = None,
) -> np.ndarray:
    """Convert radiance to linear sRGB using explicit color-space metadata (Fail-Closed).

    Heuristic percentile/gamma guessing is forbidden (`PLAN-0285` / `NEG-285-06`).
    Callers MUST specify ``color_space`` as a canonical name or ``ColorSpaceDesc``.
    """
    del is_uint8  # Retained only for signature transition clarity; never guessed from values.
    cs = _resolve_color_space_key(color_space)
    rad = np.asarray(radiance, dtype=np.float64)
    if cs in ("linear", "linear_srgb"):
        return rad
    if cs == "srgb":
        return srgb_to_linear(rad)
    return acescg_to_linear_srgb(rad)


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
