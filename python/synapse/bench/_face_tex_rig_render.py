"""Head G-buffer rasterizer, UV sampler, shading, and benchmark bundle renderer."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from synapse.bench._face_tex_rig_camera import (
    EVAL_LIGHT_SUITES,
    INPUT_LIGHT_SUITES,
    FaceCameraRigPreset,
    FaceCameraView,
    FaceLightSuite,
    FaceRendererBackend,
    assert_face_eval_isolated,
    build_face_camera_rig,
)
from synapse.recon._human_glb_io import _write_png_stdlib
from synapse.recon.face_tex.fitting import _project_points
from synapse.recon.face_tex.ingest import FrameHint
from synapse.recon.face_tex.schemas import FacialPBRPack
from synapse.recon.face_tex.topology import CanonicalHeadTemplate
from synapse.style.aces_color import linear_to_srgb

if TYPE_CHECKING:
    from synapse.bench.face_tex_rig import SynthesizedHeadGT


def _sample_uv_bilinear(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized bilinear UV lookup with v=0 at top row (matching rasterize_uv_geometry)."""
    h, w = tex.shape[:2]
    fx = np.clip(u, 0.0, 1.0) * (w - 1)
    fy = np.clip(v, 0.0, 1.0) * (h - 1)
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = fx - x0
    wy = fy - y0
    if tex.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return np.asarray(
        (c00 * (1.0 - wx) + c10 * wx) * (1.0 - wy) + (c01 * (1.0 - wx) + c11 * wx) * wy,
        dtype=np.float64,
    )


def _apply_glasses_occluder_2d(
    rgb: np.ndarray, fg_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay synthetic dark eyeglasses frame + lens glare onto a 2D rendered face image."""
    out = rgb.copy()
    h, w = out.shape[:2]
    occl_mask = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(fg_mask)
    if ys.size == 0:
        return out, occl_mask
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    fh = max(y_max - y_min, 1)
    fw = max(x_max - x_min, 1)
    eye_y = y_min + int(0.42 * fh)
    lx = x_min + int(0.35 * fw)
    rx = x_min + int(0.65 * fw)
    rad_x = max(3, int(0.13 * fw))
    rad_y = max(3, int(0.08 * fh))

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    left_d = ((xx - lx) / float(rad_x)) ** 2 + ((yy - eye_y) / float(rad_y)) ** 2
    right_d = ((xx - rx) / float(rad_x)) ** 2 + ((yy - eye_y) / float(rad_y)) ** 2
    frame = ((left_d >= 0.72) & (left_d <= 1.15)) | ((right_d >= 0.72) & (right_d <= 1.15))
    bridge = (
        (np.abs(yy - eye_y) <= max(1, rad_y // 4)) & (xx >= lx + rad_x - 2) & (xx <= rx - rad_x + 2)
    )
    lens_glare = (left_d < 0.30) | (right_d < 0.30)

    occl_mask = (frame | bridge) & fg_mask
    out[occl_mask] = np.array([0.04, 0.04, 0.05], dtype=np.float32)
    out[lens_glare & fg_mask] = np.clip(out[lens_glare & fg_mask] * 0.5 + 0.45, 0.0, 1.0)
    return out, (occl_mask | (lens_glare & fg_mask))


@dataclass
class HeadGBuffer:
    """Pre-rasterized per-pixel 3D head G-buffer enabling millisecond multi-light shading."""

    camera: FaceCameraView
    fg: np.ndarray  # (H, W) bool
    px_uv: np.ndarray  # (H, W, 2) float64
    px_pos: np.ndarray  # (H, W, 3) float64
    px_nrm: np.ndarray  # (H, W, 3) float64
    px_tan: np.ndarray  # (H, W, 3) float64
    px_bit: np.ndarray  # (H, W, 3) float64
    expr_weights: dict[str, float] = field(default_factory=dict)


def rasterize_head_gbuffer(
    template: CanonicalHeadTemplate,
    camera: FaceCameraView,
    *,
    id_coeffs: np.ndarray | None = None,
    expr_weights: dict[str, float] | None = None,
) -> HeadGBuffer:
    """Rasterize 3D head geometry once into a view-space G-buffer (depth, UV, pos, T, B, N)."""
    h, w = camera.height, camera.width
    ew = expr_weights if expr_weights is not None else camera.expr_dict()
    expr_vec: np.ndarray | None = None
    if ew:
        expr_vec = np.array(
            [float(ew.get(name, 0.0)) for name in template.expr_names], dtype=np.float32
        )

    verts = template.deform(id_coeffs=id_coeffs, expr_coeffs=expr_vec).astype(np.float64)
    k = camera.k_array()
    w2c = camera.w2c_array()
    eye = camera.eye_array()

    proj, depth = _project_points(verts, k, w2c)
    f = np.asarray(template.faces, dtype=np.int64)
    uv = np.asarray(template.uvs, dtype=np.float64)
    v_nrm = np.asarray(template.normals, dtype=np.float64)
    v_tan = np.asarray(template.tangents, dtype=np.float64)
    v_bit = np.asarray(template.bitangents, dtype=np.float64)

    zbuf = np.full((h, w), np.inf, dtype=np.float64)
    fg = np.zeros((h, w), dtype=bool)
    px_uv = np.zeros((h, w, 2), dtype=np.float64)
    px_pos = np.zeros((h, w, 3), dtype=np.float64)
    px_nrm = np.zeros((h, w, 3), dtype=np.float64)
    px_tan = np.zeros((h, w, 3), dtype=np.float64)
    px_bit = np.zeros((h, w, 3), dtype=np.float64)

    p0, p1, p2 = proj[f[:, 0]], proj[f[:, 1]], proj[f[:, 2]]
    z0, z1, z2 = depth[f[:, 0]], depth[f[:, 1]], depth[f[:, 2]]
    area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (
        p2[:, 0] - p0[:, 0]
    )

    v0_w, v1_w, v2_w = verts[f[:, 0]], verts[f[:, 1]], verts[f[:, 2]]
    face_c = (v0_w + v1_w + v2_w) / 3.0
    face_n = np.cross(v1_w - v0_w, v2_w - v0_w)
    facing = np.sum(face_n * (eye[None, :] - face_c), axis=-1) > -1e-6

    from synapse.recon.face_tex.uv_bake import _iter_rasterized_triangle_chunks

    valid_tris = np.flatnonzero(
        facing & (np.abs(area) > 1e-4) & (z0 > 0.05) & (z1 > 0.05) & (z2 > 0.05)
    )
    for fi_in, ry, rx, bw0, bw1, bw2 in _iter_rasterized_triangle_chunks(
        p0, p1, p2, area, valid_tris, h, w
    ):
        tri_z = bw0 * z0[fi_in] + bw1 * z1[fi_in] + bw2 * z2[fi_in]
        closer = tri_z < zbuf[ry, rx]
        if not np.any(closer):
            continue
        fi_c = fi_in[closer]
        ry_c = ry[closer]
        rx_c = rx[closer]
        z_c = tri_z[closer]
        bw0_c = bw0[closer]
        bw1_c = bw1[closer]
        bw2_c = bw2[closer]

        np.minimum.at(zbuf, (ry_c, rx_c), z_c)
        win = z_c <= zbuf[ry_c, rx_c] + 1e-12
        fi_w = fi_c[win]
        ry_w = ry_c[win]
        rx_w = rx_c[win]
        w0_w = bw0_c[win][:, None]
        w1_w = bw1_c[win][:, None]
        w2_w = bw2_c[win][:, None]

        fg[ry_w, rx_w] = True
        i0 = f[fi_w, 0]
        i1 = f[fi_w, 1]
        i2 = f[fi_w, 2]
        px_uv[ry_w, rx_w] = w0_w * uv[i0] + w1_w * uv[i1] + w2_w * uv[i2]
        px_pos[ry_w, rx_w] = w0_w * verts[i0] + w1_w * verts[i1] + w2_w * verts[i2]
        px_nrm[ry_w, rx_w] = w0_w * v_nrm[i0] + w1_w * v_nrm[i1] + w2_w * v_nrm[i2]
        px_tan[ry_w, rx_w] = w0_w * v_tan[i0] + w1_w * v_tan[i1] + w2_w * v_tan[i2]
        px_bit[ry_w, rx_w] = w0_w * v_bit[i0] + w1_w * v_bit[i1] + w2_w * v_bit[i2]

    return HeadGBuffer(
        camera=camera,
        fg=fg,
        px_uv=px_uv,
        px_pos=px_pos,
        px_nrm=px_nrm,
        px_tan=px_tan,
        px_bit=px_bit,
        expr_weights=dict(ew),
    )


def shade_head_gbuffer(
    gbuf: HeadGBuffer,
    pbr_pack: FacialPBRPack,
    light_suite: FaceLightSuite,
    *,
    add_glasses_occluder: bool = False,
    background_rgb: tuple[float, float, float] = (0.06, 0.07, 0.09),
    renderer: FaceRendererBackend = "preview_sw",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Shade a pre-rasterized ``HeadGBuffer`` with ``pbr_pack`` and ``light_suite`` (~2 ms)."""
    camera = gbuf.camera
    h, w = camera.height, camera.width
    eye = camera.eye_array()
    fg = gbuf.fg
    ew = gbuf.expr_weights

    active_wrinkle: np.ndarray | None = None
    if ew and pbr_pack.wrinkle_bank.normal_deltas:
        w_map = np.zeros((pbr_pack.resolution, pbr_pack.resolution, 3), dtype=np.float64)
        w_map[..., 2] = 1.0
        has_any = False
        for zone_key in ("brow_raise", "brow_frown", "eye_squint", "nasolabial_smile"):
            z_tex = pbr_pack.wrinkle_bank.normal_deltas.get(zone_key)
            z_wt = float(ew.get(zone_key, 0.0))
            if z_tex is not None and z_wt > 1e-3:
                w_map[..., :2] += z_wt * np.asarray(z_tex[..., :2], dtype=np.float64)
                has_any = True
        if has_any:
            w_map /= np.maximum(np.linalg.norm(w_map, axis=-1, keepdims=True), 1e-8)
            active_wrinkle = w_map

    rgb = np.broadcast_to(np.asarray(background_rgb, dtype=np.float64), (h, w, 3)).copy()
    if np.any(fg):
        u_fg = gbuf.px_uv[fg, 0]
        v_fg = gbuf.px_uv[fg, 1]
        albedo = np.clip(_sample_uv_bilinear(pbr_pack.albedo, u_fg, v_fg), 0.0, 1.0)
        n_ts = _sample_uv_bilinear(pbr_pack.normal, u_fg, v_fg)
        mn_ts = _sample_uv_bilinear(pbr_pack.micro_normal, u_fg, v_fg)
        rough = np.clip(_sample_uv_bilinear(pbr_pack.roughness, u_fg, v_fg), 0.12, 0.98)
        spec_w = np.clip(_sample_uv_bilinear(pbr_pack.specular, u_fg, v_fg), 0.0, 1.0)
        ao = np.clip(_sample_uv_bilinear(pbr_pack.ao_cavity, u_fg, v_fg), 0.15, 1.0)
        thick = np.clip(_sample_uv_bilinear(pbr_pack.thickness, u_fg, v_fg), 0.0, 1.0)
        fuzz = np.clip(_sample_uv_bilinear(pbr_pack.fuzz_mask, u_fg, v_fg), 0.0, 1.0)

        comb_ts = n_ts.copy()
        comb_ts[:, :2] += 0.35 * mn_ts[:, :2]
        if active_wrinkle is not None:
            wr_ts = _sample_uv_bilinear(active_wrinkle, u_fg, v_fg)
            comb_ts[:, :2] += 0.65 * wr_ts[:, :2]
        comb_ts /= np.maximum(np.linalg.norm(comb_ts, axis=-1, keepdims=True), 1e-8)

        n_geo = gbuf.px_nrm[fg] / np.maximum(
            np.linalg.norm(gbuf.px_nrm[fg], axis=-1, keepdims=True), 1e-8
        )
        t_geo = gbuf.px_tan[fg] / np.maximum(
            np.linalg.norm(gbuf.px_tan[fg], axis=-1, keepdims=True), 1e-8
        )
        b_geo = gbuf.px_bit[fg] / np.maximum(
            np.linalg.norm(gbuf.px_bit[fg], axis=-1, keepdims=True), 1e-8
        )
        n_world = comb_ts[:, 0:1] * t_geo + comb_ts[:, 1:2] * b_geo + comb_ts[:, 2:3] * n_geo
        n_world /= np.maximum(np.linalg.norm(n_world, axis=-1, keepdims=True), 1e-8)

        view_vec = eye[None, :] - gbuf.px_pos[fg]
        view_vec /= np.maximum(np.linalg.norm(view_vec, axis=-1, keepdims=True), 1e-8)
        ndotv = np.clip(np.sum(n_world * view_vec, axis=-1), 0.0, 1.0)

        hemi = 0.5 * (n_world[:, 1] + 1.0)
        amb_sky = np.asarray(light_suite.ambient_sky, dtype=np.float64)
        amb_gnd = np.asarray(light_suite.ambient_ground, dtype=np.float64)
        amb = hemi[:, None] * amb_sky[None, :] + (1.0 - hemi[:, None]) * amb_gnd[None, :]
        shaded = albedo * amb * ao[:, None]

        sss_tint = np.array([1.0, 0.32, 0.14], dtype=np.float64)
        for lt in light_suite.lights:
            l_dir = lt.dir_unit()
            l_col = lt.color_rgb()
            ndotl_raw = np.sum(n_world * l_dir[None, :], axis=-1)
            wrap = 0.22 * thick
            ndotl_wrap = np.clip((ndotl_raw + wrap) / (1.0 + wrap), 0.0, 1.0)
            shaded += albedo * l_col[None, :] * (ndotl_wrap * ao)[:, None]

            half_v = view_vec + l_dir[None, :]
            half_v /= np.maximum(np.linalg.norm(half_v, axis=-1, keepdims=True), 1e-8)
            ndoth = np.clip(np.sum(n_world * half_v, axis=-1), 0.0, 1.0)
            ndotl_pos = np.clip(ndotl_raw, 0.0, 1.0)
            exp1 = np.clip(2.0 / np.maximum(rough**2, 0.025) - 2.0, 4.0, 128.0)
            exp2 = np.clip(exp1 * 0.25, 2.0, 32.0)
            fresnel = 0.028 + (1.0 - 0.028) * ((1.0 - ndotv) ** 5)
            spec_lobe = (
                (
                    0.65 * (ndoth**exp1) * ((exp1 + 2.0) / 18.0)
                    + 0.35 * (ndoth**exp2) * ((exp2 + 2.0) / 28.0)
                )
                * ndotl_pos
                * fresnel
                * spec_w
                * light_suite.specular_scale
            )
            shaded += l_col[None, :] * spec_lobe[:, None]

            trans_dir = -l_dir[None, :] + 0.35 * n_world
            trans_dir /= np.maximum(np.linalg.norm(trans_dir, axis=-1, keepdims=True), 1e-8)
            v_dot_t = np.clip(np.sum(view_vec * trans_dir, axis=-1), 0.0, 1.0)
            sss_term = (v_dot_t**2.2) * thick * light_suite.sss_strength
            shaded += (albedo * 0.4 + 0.6) * sss_tint[None, :] * l_col[None, :] * sss_term[:, None]

        sheen = ((1.0 - ndotv) ** 3.2) * fuzz * 0.16
        shaded += sheen[:, None] * amb_sky[None, :]

        rgb[fg] = np.clip(shaded, 0.0, 1.0)

    rgb_f32 = rgb.astype(np.float32)
    occl_mask = np.zeros((h, w), dtype=bool)
    if add_glasses_occluder:
        rgb_f32, occl_mask = _apply_glasses_occluder_2d(rgb_f32, fg)

    meta: dict[str, Any] = {
        "renderer_requested": renderer,
        "renderer_fidelity": "preview_sw" if renderer == "preview_sw" else f"{renderer}_sw_proxy",
        "fg_pixel_ratio": round(float(np.mean(fg)), 4),
        "occluder_pixel_ratio": round(float(np.mean(occl_mask)), 4),
        "light_suite": light_suite.name,
        "view_name": camera.name,
    }
    return rgb_f32, fg, meta


def compute_fitted_mesh_silhouette_iou(
    fitted_vertices: np.ndarray,
    faces: np.ndarray,
    camera_k: np.ndarray,
    extrinsics_w2c: np.ndarray,
    gt_fg_mask: np.ndarray,
) -> float:
    """Compute 2D binary silhouette IoU of a fitted 3D head mesh against a GT foreground mask."""
    from synapse.recon.face_tex.uv_bake import _rasterize_frame_zbuffer

    gt_m = np.asarray(gt_fg_mask, dtype=np.bool_)
    h, w = int(gt_m.shape[0]), int(gt_m.shape[1])
    zbuf = _rasterize_frame_zbuffer(
        np.asarray(fitted_vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        np.asarray(camera_k, dtype=np.float64),
        np.asarray(extrinsics_w2c, dtype=np.float64),
        h,
        w,
    )
    pred_m = np.isfinite(zbuf)
    union = int(np.sum(pred_m | gt_m))
    if union == 0:
        return 0.0
    inter = int(np.sum(pred_m & gt_m))
    return float(inter / union)


def render_textured_head_view(
    template: CanonicalHeadTemplate,
    pbr_pack: FacialPBRPack,
    camera: FaceCameraView,
    light_suite: FaceLightSuite,
    *,
    id_coeffs: np.ndarray | None = None,
    expr_weights: dict[str, float] | None = None,
    add_glasses_occluder: bool = False,
    background_rgb: tuple[float, float, float] = (0.06, 0.07, 0.09),
    renderer: FaceRendererBackend = "preview_sw",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Render a 3D UV-textured facial head under ``camera`` and ``light_suite``."""
    gbuf = rasterize_head_gbuffer(template, camera, id_coeffs=id_coeffs, expr_weights=expr_weights)
    return shade_head_gbuffer(
        gbuf,
        pbr_pack,
        light_suite,
        add_glasses_occluder=add_glasses_occluder,
        background_rgb=background_rgb,
        renderer=renderer,
    )


def build_frame_hints_from_views(
    gt_head: SynthesizedHeadGT,
    views: Sequence[FaceCameraView],
    fg_masks: Sequence[np.ndarray],
    *,
    glasses_occluder_masks: Sequence[np.ndarray] | None = None,
) -> list[FrameHint]:
    """Construct calibrated studio ``FrameHint`` metadata (2D projected landmarks + cameras)."""
    hints: list[FrameHint] = []
    tpl = gt_head.template
    for i, (cam, fg) in enumerate(zip(views, fg_masks, strict=True)):
        ew = cam.expr_dict()
        expr_vec = (
            np.array([float(ew.get(n, 0.0)) for n in tpl.expr_names], dtype=np.float32)
            if ew
            else None
        )
        verts = tpl.deform(id_coeffs=gt_head.id_coeffs, expr_coeffs=expr_vec).astype(np.float64)
        lmk_3d = tpl.evaluate_landmarks(verts)
        lmk_2d, _ = _project_points(lmk_3d, cam.k_array(), cam.w2c_array())
        parsing = np.where(fg, 1, 0).astype(np.uint8)
        if glasses_occluder_masks is not None and i < len(glasses_occluder_masks):
            parsing[glasses_occluder_masks[i]] = 6  # CelebAMask-HQ eyeglasses class
        hints.append(
            FrameHint(
                landmarks_2d=lmk_2d.astype(np.float32),
                parsing_mask=parsing,
                yaw_deg=float(cam.azimuth_deg),
                pitch_deg=float(cam.elevation_deg),
                roll_deg=0.0,
                arkit_weights=ew if ew else None,
                camera_matrix=cam.k_array().astype(np.float32),
                extrinsics_w2c=cam.w2c_array().astype(np.float32),
            )
        )
    return hints


@dataclass
class FaceBenchmarkBundle:
    """Materialized or in-memory Track A 3D->2D input + physically isolated eval bundle."""

    asset_id: str
    gt_head: SynthesizedHeadGT
    input_rig: FaceCameraRigPreset
    input_views: list[FaceCameraView]
    eval_views: list[FaceCameraView]
    input_renders_by_light: dict[str, list[np.ndarray]]
    input_masks_by_light: dict[str, list[np.ndarray]]
    input_hints_by_light: dict[str, list[FrameHint]]
    eval_gt_renders: dict[str, list[np.ndarray]]  # light_name -> list of (H,W,3) for eval_views
    eval_gt_masks: dict[str, list[np.ndarray]]
    min_view_separation_deg: float
    eval_gbuffers: list[HeadGBuffer] = field(default_factory=list)
    input_dir: Path | None = None
    eval_dir: Path | None = None


def render_face_benchmark_bundle(
    gt_head: SynthesizedHeadGT,
    *,
    input_rig: FaceCameraRigPreset = "rig_5v_arc",
    input_lights: Sequence[str] = ("Light-LeftKey", "Light-RightKey"),
    eval_lights: Sequence[str] = (
        "Eval-Studio-3Point",
        "Eval-Opposite-Hard",
        "Eval-Overcast-HDRI",
        "Eval-Rim-Backlight-SSS",
    ),
    render_size: int = 128,
    orbit_frames: int = 8,
    add_glasses_occluder: bool = False,
    output_root: str | Path | None = None,
    renderer: FaceRendererBackend = "preview_sw",
) -> FaceBenchmarkBundle:
    """Render Track A 3D GT head into isolated ``views_input/`` and ``views_eval/`` bundles."""
    in_views = build_face_camera_rig(
        input_rig, width=render_size, height=render_size, orbit_frames=orbit_frames
    )
    ev_views = build_face_camera_rig("rig_eval_novel_8v", width=render_size, height=render_size)

    in_dir: Path | None = None
    ev_dir: Path | None = None
    if output_root is not None:
        root = Path(output_root) / gt_head.asset_id
        in_dir = root / "views_input"
        ev_dir = root / "views_eval"
        in_dir.mkdir(parents=True, exist_ok=True)
        ev_dir.mkdir(parents=True, exist_ok=True)

    # Enforce NEG-FT08 isolation before rendering a single pixel
    min_sep = assert_face_eval_isolated(
        in_views,
        ev_views,
        input_light_names=input_lights,
        eval_light_names=eval_lights,
        input_dir=in_dir,
        eval_dir=ev_dir,
    )

    # Rasterize geometry ONCE per camera view and reuse G-buffer across all lighting suites!
    in_gbuffers = [
        rasterize_head_gbuffer(gt_head.template, cam, id_coeffs=gt_head.id_coeffs)
        for cam in in_views
    ]
    ev_gbuffers = [
        rasterize_head_gbuffer(gt_head.template, cam, id_coeffs=gt_head.id_coeffs)
        for cam in ev_views
    ]

    in_renders: dict[str, list[np.ndarray]] = {}
    in_masks: dict[str, list[np.ndarray]] = {}
    in_hints: dict[str, list[FrameHint]] = {}
    for l_name in input_lights:
        suite = INPUT_LIGHT_SUITES[l_name]
        imgs: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for cam, gbuf in zip(in_views, in_gbuffers, strict=True):
            rgb, fg, _ = shade_head_gbuffer(
                gbuf,
                gt_head.gt_pack,
                suite,
                add_glasses_occluder=add_glasses_occluder,
                renderer=renderer,
            )
            imgs.append(rgb)
            masks.append(fg)
            if in_dir is not None:
                l_dir = in_dir / l_name
                l_dir.mkdir(parents=True, exist_ok=True)
                u8 = np.clip(np.round(linear_to_srgb(rgb) * 255.0), 0, 255).astype(np.uint8)
                _write_png_stdlib(l_dir / f"{cam.view_index:02d}_{cam.name}.png", u8)
        in_renders[l_name] = imgs
        in_masks[l_name] = masks
        in_hints[l_name] = build_frame_hints_from_views(gt_head, in_views, masks)

    ev_renders: dict[str, list[np.ndarray]] = {}
    ev_masks: dict[str, list[np.ndarray]] = {}
    for l_name in eval_lights:
        suite = EVAL_LIGHT_SUITES[l_name]
        imgs = []
        masks = []
        for cam, gbuf in zip(ev_views, ev_gbuffers, strict=True):
            rgb, fg, _ = shade_head_gbuffer(
                gbuf,
                gt_head.gt_pack,
                suite,
                add_glasses_occluder=False,
                renderer=renderer,
            )
            imgs.append(rgb)
            masks.append(fg)
            if ev_dir is not None:
                l_dir = ev_dir / l_name
                l_dir.mkdir(parents=True, exist_ok=True)
                u8 = np.clip(np.round(linear_to_srgb(rgb) * 255.0), 0, 255).astype(np.uint8)
                _write_png_stdlib(l_dir / f"{cam.view_index:02d}_{cam.name}.png", u8)
        ev_renders[l_name] = imgs
        ev_masks[l_name] = masks

    if output_root is not None:
        meta_p = Path(output_root) / gt_head.asset_id / "bundle_meta.json"
        meta_p.write_text(
            json.dumps(
                {
                    "asset_id": gt_head.asset_id,
                    "skin_profile": gt_head.skin_profile,
                    "input_rig": input_rig,
                    "input_lights": list(input_lights),
                    "eval_lights": list(eval_lights),
                    "min_view_separation_deg": round(min_sep, 3),
                    "input_views": [v.to_dict() for v in in_views],
                    "eval_views": [v.to_dict() for v in ev_views],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return FaceBenchmarkBundle(
        asset_id=gt_head.asset_id,
        gt_head=gt_head,
        input_rig=input_rig,
        input_views=in_views,
        eval_views=ev_views,
        input_renders_by_light=in_renders,
        input_masks_by_light=in_masks,
        input_hints_by_light=in_hints,
        eval_gt_renders=ev_renders,
        eval_gt_masks=ev_masks,
        min_view_separation_deg=min_sep,
        eval_gbuffers=ev_gbuffers,
        input_dir=in_dir,
        eval_dir=ev_dir,
    )
