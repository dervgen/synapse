# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Real headless multi-view pinhole renderer & visual comparison sheet exporter (RFC 0124).

Renders real indexed 3D triangle meshes from calibrated camera poses into:
- Exact binary silhouette masks ``(H, W) bool``
- World-space geometric normals ``(H, W, 3) float32``
- Depth buffer ``(H, W) float32``
- Shaded PBR-approximate RGB preview ``(H, W, 3) float64``
- Extracted 2D normalized silhouette contours ``[[x, y], ...]``
- Side-by-side PNG contact sheets (Target Photo | Base Render | Morphed Render | Contour Overlay)

Also supports optional Tier-2 ``caelum_core_cli`` path tracing when the binary is available.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from synapse.morph.glb_io import GlbMeshData, compute_mesh_bounds

__all__ = [
    "PinholeCameraPose",
    "RenderedViewFrame",
    "build_canonical_camera_pose",
    "extract_contour_polygon_from_mask",
    "render_mesh_multiview",
    "render_mesh_view",
    "render_mesh_view_caelum_cli",
    "resolve_caelum_core_cli",
    "save_comparison_contact_sheet",
]


@dataclass(frozen=True)
class PinholeCameraPose:
    """Calibrated pinhole orbit camera around ``target_xyz`` (+Y Up, -Z Front)."""

    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    distance: float = 1.0
    fov_deg: float = 40.0
    target_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    view_name: str = "front"

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_name": self.view_name,
            "yaw_deg": round(float(self.yaw_deg), 4),
            "pitch_deg": round(float(self.pitch_deg), 4),
            "roll_deg": round(float(self.roll_deg), 4),
            "distance": round(float(self.distance), 5),
            "fov_deg": round(float(self.fov_deg), 4),
            "target_xyz": [round(float(v), 5) for v in self.target_xyz],
        }


@dataclass(frozen=True)
class RenderedViewFrame:
    """Real rasterized or path-traced multi-channel output for one camera pose."""

    pose: PinholeCameraPose
    width: int
    height: int
    rgb: NDArray[np.float64]  # (H, W, 3) in [0, 1]
    silhouette: NDArray[np.bool_]  # (H, W)
    normals: NDArray[np.float32]  # (H, W, 3)
    depth: NDArray[np.float32]  # (H, W)
    contour_xy: tuple[tuple[float, float], ...]
    renderer_backend: str = "cpu_preview_rasterizer"


def build_canonical_camera_pose(
    positions: NDArray[np.float32],
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    fov_deg: float = 40.0,
    fill_ratio: float = 0.78,
    view_name: str = "front",
) -> PinholeCameraPose:
    """Compute a framing orbit camera looking at the mesh AABB center."""
    bmin, bmax = compute_mesh_bounds(positions)
    ctr = 0.5 * (bmin + bmax)
    rad = max(float(np.linalg.norm(0.5 * (bmax - bmin))), 1e-3)
    half_fov = math.radians(max(10.0, min(110.0, fov_deg)) * 0.5)
    dist = rad / max(fill_ratio * math.sin(half_fov), 1e-4)
    return PinholeCameraPose(
        yaw_deg=float(yaw_deg),
        pitch_deg=float(pitch_deg),
        roll_deg=float(roll_deg),
        distance=float(dist),
        fov_deg=float(fov_deg),
        target_xyz=(float(ctr[0]), float(ctr[1]), float(ctr[2])),
        view_name=view_name,
    )


def _camera_basis(pose: PinholeCameraPose) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(eye_world, R_world_to_cam)`` in canonical right-handed SO(3) (+X right, +Y up, -Z fwd)."""
    yaw = math.radians(pose.yaw_deg)
    pitch = math.radians(max(-89.5, min(89.5, pose.pitch_deg)))
    roll = math.radians(pose.roll_deg)

    target = np.asarray(pose.target_xyz, dtype=np.float64)
    # Canonical: yaw=0 -> eye at (0, 0, +distance) looking toward origin (-Z forward)
    dir_x = math.cos(pitch) * math.sin(yaw)
    dir_y = math.sin(pitch)
    dir_z = math.cos(pitch) * math.cos(yaw)
    eye = target + float(pose.distance) * np.array([dir_x, dir_y, dir_z], dtype=np.float64)

    forward = target - eye
    forward /= max(float(np.linalg.norm(forward)), 1e-9)
    world_up = (
        np.array([0.0, 0.0, -1.0], dtype=np.float64)
        if abs(pose.pitch_deg) > 88.0
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    right = np.cross(forward, world_up)
    r_len = float(np.linalg.norm(right))
    if r_len < 1e-9:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= r_len
    up = np.cross(right, forward)

    if abs(roll) > 1e-6:
        cr, sr = math.cos(roll), math.sin(roll)
        right_r = cr * right + sr * up
        up_r = -sr * right + cr * up
        right, up = right_r, up_r

    # Canonical right-handed SO(3) basis (det = +1): +X right, +Y up, -Z forward (row 2 = -forward).
    rot = np.stack([right, up, -forward], axis=0)
    return eye, rot


def extract_contour_polygon_from_mask(
    mask: NDArray[np.bool_],
    *,
    num_bands: int = 24,
) -> tuple[tuple[float, float], ...]:
    """Extract normalized ``[0, 1]^2`` silhouette contour polygon from a binary mask."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    rows = np.flatnonzero(np.any(m, axis=1))
    if rows.size < 3:
        return ()
    v_min, v_max = int(rows[0]), int(rows[-1])
    sample_rows = np.linspace(v_min, v_max, min(num_bands, int(rows.size)), dtype=np.int64)
    left_pts: list[tuple[float, float]] = []
    right_pts: list[tuple[float, float]] = []
    for r in sample_rows:
        xs = np.flatnonzero(m[r])
        if xs.size == 0:
            continue
        yn = round(float(r) / max(float(h - 1), 1.0), 6)
        left_pts.append((round(float(xs[0]) / max(float(w - 1), 1.0), 6), yn))
        right_pts.append((round(float(xs[-1]) / max(float(w - 1), 1.0), 6), yn))
    return tuple(left_pts + list(reversed(right_pts)))


def render_mesh_view(
    mesh: GlbMeshData,
    pose: PinholeCameraPose,
    *,
    width: int = 192,
    height: int = 192,
    background_rgb: tuple[float, float, float] = (0.06, 0.07, 0.09),
) -> RenderedViewFrame:
    """Rasterize a real 3D triangle mesh from ``pose`` with exact depth buffering and shading."""
    w = max(int(width), 16)
    h = max(int(height), 16)
    pos = np.asarray(mesh.positions, dtype=np.float64)
    idx = np.asarray(mesh.indices, dtype=np.int64)

    eye, rot = _camera_basis(pose)
    cam_pts = (pos - eye[None, :]) @ rot.T  # (V, 3): canonical +X right, +Y up, -Z forward

    f_px = 0.5 * float(h) / max(math.tan(math.radians(pose.fov_deg) * 0.5), 1e-5)
    cx = 0.5 * float(w - 1)
    cy = 0.5 * float(h - 1)

    depth_fwd = -cam_pts[:, 2]
    z_safe = np.maximum(depth_fwd, 1e-5)
    u_px = cx + f_px * (cam_pts[:, 0] / z_safe)
    v_px = cy - f_px * (cam_pts[:, 1] / z_safe)

    depth = np.full((h, w), np.inf, dtype=np.float32)
    sil = np.zeros((h, w), dtype=bool)
    nrm_buf = np.zeros((h, w, 3), dtype=np.float32)
    rgb = np.empty((h, w, 3), dtype=np.float64)
    rgb[..., 0] = background_rgb[0]
    rgb[..., 1] = background_rgb[1]
    rgb[..., 2] = background_rgb[2]

    if idx.size == 0 or pos.size == 0:
        return RenderedViewFrame(pose, w, h, rgb, sil, nrm_buf, depth, ())

    p0 = pos[idx[:, 0]]
    p1 = pos[idx[:, 1]]
    p2 = pos[idx[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(fn_len > 1e-10, fn / np.maximum(fn_len, 1e-10), np.array([0.0, 1.0, 0.0]))

    key_dir = np.array([0.45, 0.72, 0.53], dtype=np.float64)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.6, 0.25, 0.75], dtype=np.float64)
    fill_dir /= np.linalg.norm(fill_dir)
    base_col = np.array(mesh.base_color_factor[:3], dtype=np.float64)
    rough = float(np.clip(mesh.roughness_factor, 0.04, 1.0))
    spec_pow = max(4.0, 2.0 / (rough * rough) - 2.0)

    z0 = depth_fwd[idx[:, 0]]
    z1 = depth_fwd[idx[:, 1]]
    z2 = depth_fwd[idx[:, 2]]
    x0, y0 = u_px[idx[:, 0]], v_px[idx[:, 0]]
    x1, y1 = u_px[idx[:, 1]], v_px[idx[:, 1]]
    x2, y2 = u_px[idx[:, 2]], v_px[idx[:, 2]]

    valid_tri = (z0 > 1e-4) & (z1 > 1e-4) & (z2 > 1e-4)
    valid_ids = np.flatnonzero(valid_tri)

    # Precompute per-triangle shading color (Blinn-Phong studio key + fill)
    tri_centers = (p0 + p1 + p2) / 3.0
    view_dirs = eye[None, :] - tri_centers
    view_dirs /= np.maximum(np.linalg.norm(view_dirs, axis=1, keepdims=True), 1e-9)
    ndv = np.sum(fn * view_dirs, axis=1, keepdims=True)
    fn_oriented = np.where(ndv < 0.0, -fn, fn)

    nd_key = np.clip(np.sum(fn_oriented * key_dir[None, :], axis=1), 0.0, 1.0)
    nd_fill = np.clip(np.sum(fn_oriented * fill_dir[None, :], axis=1), 0.0, 1.0)
    half_v = key_dir[None, :] + view_dirs
    half_v /= np.maximum(np.linalg.norm(half_v, axis=1, keepdims=True), 1e-9)
    spec = np.power(np.clip(np.sum(fn_oriented * half_v, axis=1), 0.0, 1.0), min(spec_pow, 96.0))
    spec_w = 0.35 * (1.0 - rough) + 0.05
    shade = 0.18 + 0.65 * nd_key + 0.22 * nd_fill
    tri_rgb = np.clip(
        base_col[None, :] * shade[:, None] + spec_w * spec[:, None],
        0.0,
        1.0,
    )

    gx_full, gy_full = np.meshgrid(
        np.arange(w, dtype=np.float64) + 0.5,
        np.arange(h, dtype=np.float64) + 0.5,
    )

    for ti in valid_ids:
        ax, ay = float(x0[ti]), float(y0[ti])
        bx, by = float(x1[ti]), float(y1[ti])
        cx_t, cy_t = float(x2[ti]), float(y2[ti])
        area = (cx_t - ax) * (by - ay) - (cy_t - ay) * (bx - ax)
        if abs(area) < 1e-5:
            continue
        min_x = max(0, math.floor(min(ax, bx, cx_t)))
        max_x = min(w - 1, math.ceil(max(ax, bx, cx_t)))
        min_y = max(0, math.floor(min(ay, by, cy_t)))
        max_y = min(h - 1, math.ceil(max(ay, by, cy_t)))
        if min_x > max_x or min_y > max_y:
            continue

        gx = gx_full[min_y : max_y + 1, min_x : max_x + 1]
        gy = gy_full[min_y : max_y + 1, min_x : max_x + 1]
        inv_a = 1.0 / area
        w0 = ((gx - bx) * (cy_t - by) - (gy - by) * (cx_t - bx)) * inv_a
        w1 = ((gx - cx_t) * (ay - cy_t) - (gy - cy_t) * (ax - cx_t)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        z_interp = (w0 * float(z0[ti]) + w1 * float(z1[ti]) + w2 * float(z2[ti])).astype(np.float32)
        sub_d = depth[min_y : max_y + 1, min_x : max_x + 1]
        hit = inside & (z_interp < sub_d)
        if not np.any(hit):
            continue
        sub_d[hit] = z_interp[hit]
        sil[min_y : max_y + 1, min_x : max_x + 1][hit] = True
        nrm_buf[min_y : max_y + 1, min_x : max_x + 1][hit] = fn_oriented[ti].astype(np.float32)
        rgb[min_y : max_y + 1, min_x : max_x + 1][hit] = tri_rgb[ti]

    contour = extract_contour_polygon_from_mask(sil)
    return RenderedViewFrame(
        pose=pose,
        width=w,
        height=h,
        rgb=rgb,
        silhouette=sil,
        normals=nrm_buf,
        depth=depth,
        contour_xy=contour,
        renderer_backend="cpu_preview_rasterizer",
    )


def resolve_caelum_core_cli(explicit_path: str | Path | None = None) -> Path | None:
    """Locate an executable ``caelum_core_cli`` binary for real Tier-2 studio path tracing."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_cli = os.environ.get("CAELUM_CORE_CLI", "").strip()
    if env_cli:
        candidates.append(Path(env_cli))
    found_on_path = shutil.which("caelum_core_cli")
    if found_on_path:
        candidates.append(Path(found_on_path))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    return None


def render_mesh_view_caelum_cli(
    mesh: GlbMeshData,
    pose: PinholeCameraPose,
    *,
    mesh_glb_path: str | Path | None = None,
    width: int = 192,
    height: int = 192,
    spp: int = 32,
    caelum_cli_path: str | Path | None = None,
    timeout_sec: float = 45.0,
) -> RenderedViewFrame | None:
    """Invoke ``caelum_core_cli`` for real Tier-2 path-traced studio rendering when installed.

    Returns ``None`` if ``caelum_core_cli`` is unavailable or fails so callers can honestly
    fall back to ``cpu_preview_rasterizer`` without misrepresenting ``renderer_backend``.
    """
    cli_bin = resolve_caelum_core_cli(caelum_cli_path)
    if cli_bin is None or mesh_glb_path is None:
        return None
    glb_path = Path(mesh_glb_path)
    if not glb_path.is_file():
        return None

    # Render exact geometry buffers via CPU rasterizer for depth/normals/silhouette alignment
    geom_frame = render_mesh_view(mesh, pose, width=width, height=height)
    try:
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="caelum_morph_") as td:
            td_path = Path(td)
            out_png = td_path / "studio_pt.png"
            cam_json = td_path / "camera.json"
            eye, _rot = _camera_basis(pose)
            cam_json.write_text(
                json.dumps(
                    {
                        "eye": [float(eye[0]), float(eye[1]), float(eye[2])],
                        "target": list(pose.target_xyz),
                        "fov_deg": float(pose.fov_deg),
                        "width": int(width),
                        "height": int(height),
                        "spp": int(max(4, spp)),
                    }
                ),
                encoding="utf-8",
            )
            cmd = [
                str(cli_bin),
                "--mesh",
                str(glb_path),
                "--camera",
                str(cam_json),
                "--out",
                str(out_png),
                "--spp",
                str(max(4, spp)),
            ]
            proc = subprocess.run(  # noqa: S603
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode != 0 or not out_png.is_file():
                return None
            pil_img = Image.open(out_png).convert("RGB")
            if pil_img.size != (geom_frame.width, geom_frame.height):
                pil_img = pil_img.resize(
                    (geom_frame.width, geom_frame.height),
                    Image.Resampling.BILINEAR,
                )
            pt_rgb = np.asarray(pil_img, dtype=np.float64) / 255.0
            return RenderedViewFrame(
                pose=pose,
                width=geom_frame.width,
                height=geom_frame.height,
                rgb=pt_rgb,
                silhouette=geom_frame.silhouette,
                normals=geom_frame.normals,
                depth=geom_frame.depth,
                contour_xy=geom_frame.contour_xy,
                renderer_backend="caelum-core",
            )
    except Exception:
        return None


def render_mesh_multiview(
    mesh: GlbMeshData,
    poses: Sequence[PinholeCameraPose],
    *,
    width: int = 192,
    height: int = 192,
) -> tuple[RenderedViewFrame, ...]:
    """Render all calibrated views of ``mesh`` deterministically."""
    return tuple(render_mesh_view(mesh, p, width=width, height=height) for p in poses)


def _mask_outline(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    m = np.asarray(mask, dtype=bool)
    p = np.pad(m, 1, mode="constant", constant_values=False)
    interior = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return np.asarray(m & (~interior), dtype=np.bool_)


def save_comparison_contact_sheet(
    out_png: str | Path,
    *,
    target_rgbs: Sequence[NDArray[np.float64]],
    target_masks: Sequence[NDArray[np.bool_]],
    base_frames: Sequence[RenderedViewFrame],
    morphed_frames: Sequence[RenderedViewFrame],
) -> Path:
    """Save a multi-view visual contact sheet PNG: [Target | Base | Morphed | Contour Overlay]."""
    from PIL import Image

    n_views = min(len(target_rgbs), len(base_frames), len(morphed_frames))
    if n_views == 0:
        raise ValueError("Cannot build comparison contact sheet with 0 views.")
    h, w = morphed_frames[0].height, morphed_frames[0].width
    rows_img: list[NDArray[np.uint8]] = []
    for i in range(n_views):
        t_rgb = np.clip(target_rgbs[i], 0.0, 1.0)
        if t_rgb.shape[:2] != (h, w):
            pil_t = Image.fromarray((t_rgb * 255.0).astype(np.uint8)).resize((w, h))
            t_rgb = np.asarray(pil_t, dtype=np.float64) / 255.0
        t_mask = np.asarray(target_masks[i], dtype=bool)
        if t_mask.shape != (h, w):
            pil_m = Image.fromarray(t_mask.astype(np.uint8) * 255).resize((w, h))
            t_mask = np.asarray(pil_m) > 127

        b_rgb = np.clip(base_frames[i].rgb, 0.0, 1.0)
        m_rgb = np.clip(morphed_frames[i].rgb, 0.0, 1.0)

        # Overlay: Target contour in green, Morphed contour in cyan, Base contour in red
        overlay = 0.5 * t_rgb + 0.5 * m_rgb
        overlay[_mask_outline(base_frames[i].silhouette)] = np.array([1.0, 0.25, 0.25])
        overlay[_mask_outline(t_mask)] = np.array([0.2, 1.0, 0.3])
        overlay[_mask_outline(morphed_frames[i].silhouette)] = np.array([0.1, 0.9, 1.0])

        row = np.concatenate(
            [
                (t_rgb * 255.0).astype(np.uint8),
                (b_rgb * 255.0).astype(np.uint8),
                (m_rgb * 255.0).astype(np.uint8),
                (np.clip(overlay, 0.0, 1.0) * 255.0).astype(np.uint8),
            ],
            axis=1,
        )
        rows_img.append(row)

    grid = np.concatenate(rows_img, axis=0)
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_path)
    return out_path
