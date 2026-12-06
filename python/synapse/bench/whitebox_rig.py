"""Deterministic whitebox camera rigs, procedural Tier A/F GT meshes, and fast clay rasterizer.

Implements ``SYN-RFC-0071 §5`` (``PR-RB04`` / ``PR-RB05``):

- All 7 canonical Y-up camera rig presets (``rig_1v_front``, ``rig_4v_ortho``,
  ``rig_6v_hex``, ``rig_8v_studio``, ``rig_12v_multielev``, ``rig_orbit_60f``,
  ``rig_eval_novel_12v``).
- Hard isolation guard ``assert_novel_views_disjoint`` (``NEG-RB03``): guarantees
  held-out evaluation cameras are angularly separated by at least ``min_angle_deg``
  (default ``15°``) from every reconstruction input camera.
- Deterministic procedural GT geometry generators for offline ``fast`` / Tier-A/F
  verification plus a pure-NumPy D65 3-point clay software rasterizer (explicitly
  tagged ``renderer_fidelity="preview_sw"``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from synapse.errors import ContractValidationError
from synapse.metrics.recon_fidelity import ShadingMode
from synapse.render_core.mesh import weld_positional_topology
from synapse.render_core.procedural import (
    ProceduralMeshType,
    generate_humanoid_proxy,
    generate_procedural_mesh,
)

CameraRigPreset = Literal[
    "rig_1v_front",
    "rig_4v_ortho",
    "rig_6v_hex",
    "rig_8v_studio",
    "rig_12v_multielev",
    "rig_orbit_60f",
    "rig_eval_novel_12v",
]


@dataclass(frozen=True)
class CameraViewSpec:
    """Single Y-up pinhole camera view inside a deterministic rig."""

    view_index: int
    name: str
    azimuth_deg: float
    elevation_deg: float
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    w2c: tuple[tuple[float, float, float, float], ...]
    width: int
    height: int
    fov_deg: float

    def w2c_array(self) -> np.ndarray:
        return np.asarray(self.w2c, dtype=np.float64)

    def eye_array(self) -> np.ndarray:
        return np.asarray(self.eye, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_index": self.view_index,
            "name": self.name,
            "azimuth_deg": round(self.azimuth_deg, 3),
            "elevation_deg": round(self.elevation_deg, 3),
            "eye": [round(x, 6) for x in self.eye],
            "target": [round(x, 6) for x in self.target],
            "w2c": [[round(float(v), 6) for v in row] for row in self.w2c],
            "width": self.width,
            "height": self.height,
            "fov_deg": self.fov_deg,
        }


@dataclass(frozen=True)
class CameraRigSpec:
    """Complete deterministic camera rig specification."""

    preset: CameraRigPreset
    width: int
    height: int
    fov_deg: float
    fx: float
    fy: float
    cx: float
    cy: float
    radius: float
    target: tuple[float, float, float]
    convention: Literal["opengl_y_up"]
    views: tuple[CameraViewSpec, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "recon_camera_rig_v1",
            "preset": self.preset,
            "convention": self.convention,
            "intrinsics": {
                "width": self.width,
                "height": self.height,
                "fov_deg": self.fov_deg,
                "fx": round(self.fx, 6),
                "fy": round(self.fy, 6),
                "cx": round(self.cx, 6),
                "cy": round(self.cy, 6),
            },
            "radius": round(self.radius, 6),
            "target": [round(x, 6) for x in self.target],
            "view_count": len(self.views),
            "views": [v.to_dict() for v in self.views],
        }


def _look_at_w2c(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build OpenGL right-handed Y-up World-to-Camera 4x4 matrix."""
    z_axis = eye - target
    z_norm = float(np.linalg.norm(z_axis))
    z_axis = z_axis / max(z_norm, 1e-8)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, up))) > 0.995:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    r_wc = np.stack([x_axis, y_axis, z_axis], axis=0)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = r_wc
    w2c[:3, 3] = -(r_wc @ eye)
    return w2c


def _spherical_eye(
    target: np.ndarray,
    radius: float,
    azimuth_deg: float,
    elevation_deg: float,
) -> np.ndarray:
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    x = radius * math.cos(el) * math.sin(az)
    y = radius * math.sin(el)
    z = radius * math.cos(el) * math.cos(az)
    return target + np.array([x, y, z], dtype=np.float64)


def _view_spec_from_angles(
    idx: int,
    name: str,
    target: np.ndarray,
    radius: float,
    az_deg: float,
    el_deg: float,
    width: int,
    height: int,
    fov_deg: float,
) -> CameraViewSpec:
    eye = _spherical_eye(target, radius, az_deg, el_deg)
    w2c = _look_at_w2c(eye, target)
    w2c_tuple = tuple((float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in w2c)
    return CameraViewSpec(
        view_index=idx,
        name=name,
        azimuth_deg=float(az_deg % 360.0),
        elevation_deg=float(el_deg),
        eye=(float(eye[0]), float(eye[1]), float(eye[2])),
        target=(float(target[0]), float(target[1]), float(target[2])),
        w2c=w2c_tuple,
        width=width,
        height=height,
        fov_deg=fov_deg,
    )


def build_camera_rig(
    preset: CameraRigPreset,
    *,
    bbox_center: tuple[float, float, float] = (0.0, 0.5, 0.0),
    bsphere_radius: float = 0.85,
    distance_multiplier: float = 3.2,
    width: int = 512,
    height: int = 512,
    fov_deg: float = 40.0,
) -> CameraRigSpec:
    """Generate a deterministic Y-up studio camera rig for *preset*."""
    target = np.asarray(bbox_center, dtype=np.float64)
    half_fov_rad = math.radians(max(float(fov_deg), 5.0)) * 0.5
    min_fit_radius = float(bsphere_radius) / math.sin(half_fov_rad) * 1.08
    radius = max(float(bsphere_radius) * float(distance_multiplier), min_fit_radius, 0.5)
    fy = 0.5 * float(height) / math.tan(math.radians(fov_deg) * 0.5)
    fx = fy
    cx = 0.5 * float(width)
    cy = 0.5 * float(height)

    angles: list[tuple[str, float, float]] = []
    if preset == "rig_1v_front":
        angles = [("front_34", 25.0, 15.0)]
    elif preset == "rig_4v_ortho":
        angles = [(f"ortho_{i}", float(i * 90), 15.0) for i in range(4)]
    elif preset == "rig_6v_hex":
        angles = [(f"hex_{i}", float(i * 60), 20.0 if i % 2 == 0 else -10.0) for i in range(6)]
    elif preset == "rig_8v_studio":
        angles = [(f"studio_{i}", float(i * 45), 15.0) for i in range(8)]
    elif preset == "rig_12v_multielev":
        idx_k = 0
        for el in (-10.0, 15.0, 45.0):
            for j in range(4):
                az = float(j * 90 + (22.5 if el != 15.0 else 0.0))
                angles.append((f"multi_{idx_k}", az, el))
                idx_k += 1
    elif preset == "rig_orbit_60f":
        for f in range(60):
            az = 360.0 * float(f) / 60.0
            el = 15.0 + 10.0 * math.sin(2.0 * math.radians(az))
            angles.append((f"orbit_{f:03d}", az, el))
    elif preset == "rig_eval_novel_12v":
        # Strictly separated >= 20 deg from ALL input rigs (-10..+45 deg, 60-frame orbit):
        # 6 views at +65 deg high elevation + 6 views at -30 deg low elevation.
        for i in range(6):
            angles.append((f"novel_hi_{i:02d}", (i * 60.0 + 17.0) % 360.0, 65.0))
        for i in range(6):
            angles.append((f"novel_lo_{i:02d}", (i * 60.0 + 47.0) % 360.0, -30.0))
    else:
        raise ContractValidationError(
            f"Unknown camera rig preset: {preset!r}",
            agent_fix_hint="Use one of rig_1v_front, rig_4v_ortho, rig_6v_hex, rig_8v_studio, rig_12v_multielev, rig_orbit_60f, rig_eval_novel_12v.",
        )

    views = tuple(
        _view_spec_from_angles(i, name, target, radius, az, el, width, height, fov_deg)
        for i, (name, az, el) in enumerate(angles)
    )
    return CameraRigSpec(
        preset=preset,
        width=width,
        height=height,
        fov_deg=fov_deg,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        radius=radius,
        target=(float(target[0]), float(target[1]), float(target[2])),
        convention="opengl_y_up",
        views=views,
    )


def assert_novel_views_disjoint(
    input_rig: CameraRigSpec,
    eval_rig: CameraRigSpec,
    *,
    min_angle_deg: float = 15.0,
) -> float:
    """Enforce ``NEG-RB03``: held-out evaluation views must be separated by >= ``min_angle_deg``.

    Returns the measured minimum angular separation in degrees.
    """
    in_dirs = []
    for v in input_rig.views:
        d = v.eye_array() - np.asarray(v.target, dtype=np.float64)
        in_dirs.append(d / max(float(np.linalg.norm(d)), 1e-8))
    ev_dirs = []
    for v in eval_rig.views:
        d = v.eye_array() - np.asarray(v.target, dtype=np.float64)
        ev_dirs.append(d / max(float(np.linalg.norm(d)), 1e-8))

    in_mat = np.stack(in_dirs, axis=0)
    ev_mat = np.stack(ev_dirs, axis=0)
    dots = np.clip(ev_mat @ in_mat.T, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))
    min_sep = float(np.min(angles_deg))
    if min_sep < min_angle_deg - 1e-6:
        raise ContractValidationError(
            f"Held-out evaluation rig '{eval_rig.preset}' leaks into input rig "
            f"'{input_rig.preset}' (min_angle={min_sep:.2f} deg < {min_angle_deg:.2f} deg, NEG-RB03).",
            agent_fix_hint="Use 'rig_eval_novel_12v' or increase elevation/azimuth separation >= 15 deg.",
        )
    return round(min_sep, 3)


def _normalize_y_up_ground(verts: np.ndarray, target_height: float = 1.0) -> np.ndarray:
    """Center X/Z at 0, place Y_min = 0, and scale uniformly to *target_height*."""
    v = np.asarray(verts, dtype=np.float64).copy()
    vmin = np.min(v, axis=0)
    vmax = np.max(v, axis=0)
    v[:, 0] -= 0.5 * (vmin[0] + vmax[0])
    v[:, 2] -= 0.5 * (vmin[2] + vmax[2])
    v[:, 1] -= vmin[1]
    h = max(float(vmax[1] - vmin[1]), 1e-6)
    v *= float(target_height) / h
    return v.astype(np.float32)


def generate_recon_bench_procedural_mesh(
    recipe: str,
    *,
    metric_height_m: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic canonical Y-up ``Y_min=0`` GT meshes for offline/fast ReconBench.

    Always welds coincident UV/normal seam vertices via ``weld_positional_topology`` so that
    native ``aether_geo.so`` and pure-Python fallbacks yield identical manifold topology.
    """
    key = recipe.strip().lower()
    if key == "chamfer_cube":
        m = generate_procedural_mesh(ProceduralMeshType.CUBE)
        v, f = _normalize_y_up_ground(m.vertices, metric_height_m), m.faces.astype(np.int32)
    elif key == "torus_genus1":
        m = generate_procedural_mesh(ProceduralMeshType.TORUS)
        v, f = _normalize_y_up_ground(m.vertices, metric_height_m), m.faces.astype(np.int32)
    elif key == "boolean_step_block":
        b1 = generate_procedural_mesh(ProceduralMeshType.CUBE)
        v1 = b1.vertices.astype(np.float64) * np.array([1.0, 1.4, 0.7])
        f1 = b1.faces.astype(np.int32)
        b2 = generate_procedural_mesh(ProceduralMeshType.CUBE)
        v2 = b2.vertices.astype(np.float64) * np.array([0.8, 0.5, 0.7]) + np.array(
            [0.55, -0.45, 0.0]
        )
        f2 = b2.faces.astype(np.int32) + len(v1)
        v, f = _normalize_y_up_ground(np.vstack([v1, v2]), metric_height_m), np.vstack([f1, f2])
    elif key in ("humanoid_53", "humanoid_53_proxy"):
        hv, hf, _ = generate_humanoid_proxy()
        v, f = _normalize_y_up_ground(hv, metric_height_m), hf.astype(np.int32)
    elif key == "open_leaf_patch":
        m = generate_procedural_mesh(ProceduralMeshType.PLANE)
        v_raw = m.vertices.astype(np.float64).copy()
        # Gently curve plane in Y/Z so silhouette is visible from all studio azimuths
        v_raw[:, 1] = 0.25 * np.sin(v_raw[:, 0] * math.pi) + 0.35 * (v_raw[:, 2] + 0.5)
        v, f = _normalize_y_up_ground(v_raw, metric_height_m), m.faces.astype(np.int32)
    elif key == "slender_blade":
        c = generate_procedural_mesh(ProceduralMeshType.CYLINDER)
        v_raw = c.vertices.astype(np.float64) * np.array([0.12, 1.6, 0.06])
        v, f = _normalize_y_up_ground(v_raw, metric_height_m), c.faces.astype(np.int32)
    elif key in ("spiral_nested_shell", "parity_hero_bust"):
        s1 = generate_procedural_mesh(ProceduralMeshType.SPHERE)
        v1 = s1.vertices.astype(np.float64) * np.array([0.7, 0.95, 0.7])
        f1 = s1.faces.astype(np.int32)
        c2 = generate_procedural_mesh(ProceduralMeshType.CONE)
        v2 = c2.vertices.astype(np.float64) * np.array([0.5, 0.7, 0.5]) + np.array([0.0, 0.85, 0.0])
        f2 = c2.faces.astype(np.int32) + len(v1)
        v, f = _normalize_y_up_ground(np.vstack([v1, v2]), metric_height_m), np.vstack([f1, f2])
    else:
        # Fallback canonical sphere for any unmapped catalog proxy in fast synthetic mode
        s = generate_procedural_mesh(ProceduralMeshType.SPHERE)
        v, f = _normalize_y_up_ground(s.vertices, metric_height_m), s.faces.astype(np.int32)
    return weld_positional_topology(v, f)


@dataclass(frozen=True)
class RenderedWhiteboxView:
    """Single rendered whitebox multi-view frame (RGBA + depth + world normal + mask)."""

    view_index: int
    name: str
    rgba: np.ndarray  # (H, W, 4) uint8
    depth: np.ndarray  # (H, W) float32 linear camera depth (0 = background)
    normal: np.ndarray  # (H, W, 3) float32 world-space unit normal
    mask: np.ndarray  # (H, W) bool foreground silhouette
    renderer_fidelity: Literal["gpu_fulgur", "pathtrace_caelum", "preview_sw"]


def render_whitebox_views_software(
    verts: np.ndarray,
    faces: np.ndarray,
    rig: CameraRigSpec,
    *,
    shading_mode: ShadingMode = "clay_matte",
) -> list[RenderedWhiteboxView]:
    """Fast vectorized CPU whitebox rasterizer (D65 3-point neutral clay or normal shading).

    Explicitly marks output with ``renderer_fidelity="preview_sw"`` so it can never
    impersonate GPU/path-traced ground truth in formal GPU leaderboards.
    """
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    face_n = cross / np.where(norms > 1e-12, norms, 1.0)

    # Neutral D65 3-point clay lighting directions
    key_dir = np.array([0.45, 0.72, 0.53], dtype=np.float64)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.65, 0.35, 0.67], dtype=np.float64)
    fill_dir /= np.linalg.norm(fill_dir)
    rim_dir = np.array([0.0, 0.55, -0.84], dtype=np.float64)
    rim_dir /= np.linalg.norm(rim_dir)

    h, w = rig.height, rig.width
    ones = np.ones((len(v), 1), dtype=np.float64)
    vh = np.hstack([v, ones])

    outputs: list[RenderedWhiteboxView] = []
    for view in rig.views:
        w2c = view.w2c_array()
        vc = (w2c @ vh.T).T[:, :3]
        # OpenGL camera looks down -Z -> positive depth is -z
        depth_v = -vc[:, 2]
        valid_z = np.maximum(depth_v, 1e-4)
        u_px = rig.fx * (vc[:, 0] / valid_z) + rig.cx
        v_px = rig.cy - rig.fy * (vc[:, 1] / valid_z)

        zbuf = np.full((h, w), np.inf, dtype=np.float64)
        rgb = np.full((h, w, 3), 40, dtype=np.uint8)
        alpha = np.zeros((h, w), dtype=np.uint8)
        nrm_img = np.zeros((h, w, 3), dtype=np.float32)

        # Triangle-level projection & bounding-box barycentric rasterization
        z_tri = depth_v[f]
        in_front = np.all(z_tri > 0.05, axis=1)
        vis_faces = np.nonzero(in_front)[0]

        for fi in vis_faces:
            i0, i1, i2 = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
            x0, y0, z0 = u_px[i0], v_px[i0], depth_v[i0]
            x1, y1, z1 = u_px[i1], v_px[i1], depth_v[i1]
            x2, y2, z2 = u_px[i2], v_px[i2], depth_v[i2]

            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-6:
                continue

            min_x = max(0, math.floor(min(x0, x1, x2)))
            max_x = min(w - 1, math.ceil(max(x0, x1, x2)))
            min_y = max(0, math.floor(min(y0, y1, y2)))
            max_y = min(h - 1, math.ceil(max(y0, y1, y2)))
            if min_x > max_x or min_y > max_y:
                continue

            xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
            ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
            gx, gy = np.meshgrid(xs, ys)

            inv_a = 1.0 / area
            w0 = ((x1 - gx) * (y2 - gy) - (x2 - gx) * (y1 - gy)) * inv_a
            w1 = ((x2 - gx) * (y0 - gy) - (x0 - gx) * (y2 - gy)) * inv_a
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            z_interp = w0 * z0 + w1 * z1 + w2 * z2
            sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
            closer = inside & (z_interp < sub_z)
            if not np.any(closer):
                continue

            sub_z[closer] = z_interp[closer]
            n_vec = face_n[fi]
            if shading_mode == "clay_normal":
                col = np.clip((n_vec * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            else:
                # Neutral 0.72 matte clay albedo under 3-point D65 studio light
                ndotl = (
                    0.58 * max(float(np.dot(n_vec, key_dir)), 0.0)
                    + 0.26 * max(float(np.dot(n_vec, fill_dir)), 0.0)
                    + 0.14 * max(float(np.dot(n_vec, rim_dir)), 0.0)
                    + 0.22
                )
                lum = int(np.clip(0.72 * ndotl * 255.0, 0, 255))
                col = np.array([lum, lum, lum], dtype=np.uint8)

            sub_rgb = rgb[min_y : max_y + 1, min_x : max_x + 1]
            sub_a = alpha[min_y : max_y + 1, min_x : max_x + 1]
            sub_n = nrm_img[min_y : max_y + 1, min_x : max_x + 1]
            sub_rgb[closer] = col
            sub_a[closer] = 255
            sub_n[closer] = n_vec.astype(np.float32)

        rgba = np.dstack([rgb, alpha])
        depth_out = np.where(np.isfinite(zbuf), zbuf, 0.0).astype(np.float32)
        outputs.append(
            RenderedWhiteboxView(
                view_index=view.view_index,
                name=view.name,
                rgba=rgba,
                depth=depth_out,
                normal=nrm_img,
                mask=(alpha > 127),
                renderer_fidelity="preview_sw",
            )
        )
    return outputs


__all__ = [
    "CameraRigPreset",
    "CameraRigSpec",
    "CameraViewSpec",
    "RenderedWhiteboxView",
    "assert_novel_views_disjoint",
    "build_camera_rig",
    "generate_recon_bench_procedural_mesh",
    "render_whitebox_views_software",
]
