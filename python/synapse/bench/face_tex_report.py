# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Self-contained HTML dashboard, UV heatmaps, 4x macro crops, 360 Light-Sweep/ARKit52 videos & Traceboard export."""

from __future__ import annotations

import base64
import contextlib
import html
import json
import math
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench.face_tex_ablation import (
    ALL_STAGE_RECIPES,
    FaceTexAblationCell,
)
from synapse.bench.face_tex_bench import FaceTexBenchScorecard
from synapse.bench.face_tex_rig import (
    DirectionalLight,
    FaceLightSuite,
    SynthesizedHeadGT,
    build_face_camera_rig,
    rasterize_head_gbuffer,
    render_textured_head_view,
    shade_head_gbuffer,
)
from synapse.inspect.face_jev_critic import FaceJevAuditReport
from synapse.recon._human_glb_io import _write_png_stdlib
from synapse.recon.face_tex.schemas import FacialPBRPack
from synapse.style.aces_color import linear_to_srgb


def _encode_rgb_u8_to_png_data_uri(u8_rgb: np.ndarray) -> str:
    """Encode an ``(H, W, 3)`` uint8 sRGB image to a base64 PNG data URI with zero external deps."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        _write_png_stdlib(tmp_p, np.asarray(u8_rgb, dtype=np.uint8))
        b64 = base64.b64encode(tmp_p.read_bytes()).decode("ascii")
    finally:
        tmp_p.unlink(missing_ok=True)
    return f"data:image/png;base64,{b64}"


def _array_to_srgb_u8(
    img: np.ndarray, *, max_size: int = 128, is_normal: bool = False, already_srgb: bool = False
) -> np.ndarray:
    """Convert float 2D/3D array into downsampled ``(H, W, 3)`` uint8 sRGB."""
    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape[:2]
    step = max(1, max(h, w) // max_size)
    sub = arr[::step, ::step]
    if is_normal and sub.ndim == 3:
        rgb_f = np.clip(sub * 0.5 + 0.5, 0.0, 1.0)
    elif sub.ndim == 2:
        g = np.clip(sub, 0.0, 1.0)
        rgb_f = np.repeat(g[..., None], 3, axis=-1)
    elif already_srgb:
        rgb_f = np.clip(sub[..., :3], 0.0, 1.0)
    else:
        rgb_f = np.clip(linear_to_srgb(np.clip(sub[..., :3], 0.0, 1.0)), 0.0, 1.0)
    return np.asarray(np.clip(np.round(rgb_f * 255.0), 0.0, 255.0), dtype=np.uint8)


def _array_to_png_data_uri(
    img: np.ndarray, *, max_size: int = 128, is_normal: bool = False, already_srgb: bool = False
) -> str:
    """Encode a 2-D/3-D float array into a base64 PNG data URI with zero external deps."""
    u8 = _array_to_srgb_u8(img, max_size=max_size, is_normal=is_normal, already_srgb=already_srgb)
    return _encode_rgb_u8_to_png_data_uri(u8)


def render_uv_error_heatmap_rgb(
    err_map: np.ndarray,
    *,
    vmin: float = 0.0,
    vmax: float = 10.0,
    visible_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Colorize a scalar UV error map (DeltaE00 or normal deg) using blue->green->yellow->red ramp.

    Optionally overlays a crisp white boundary contour separating visible vs occluded UV zones.
    Returns ``(H, W, 3)`` uint8 sRGB image.
    """
    arr = np.asarray(err_map, dtype=np.float64)
    t = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    # 4-stop perceptual ramp: 0.0=deep blue -> 0.35=emerald green -> 0.68=amber -> 1.0=crimson red
    r = np.clip(np.interp(t, [0.0, 0.35, 0.68, 1.0], [0.08, 0.12, 0.96, 0.92]), 0.0, 1.0)
    g = np.clip(np.interp(t, [0.0, 0.35, 0.68, 1.0], [0.22, 0.78, 0.80, 0.14]), 0.0, 1.0)
    b = np.clip(np.interp(t, [0.0, 0.35, 0.68, 1.0], [0.78, 0.38, 0.12, 0.14]), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)

    if visible_mask is not None and visible_mask.shape == arr.shape:
        vm = np.asarray(visible_mask, dtype=np.float64) > 0.35
        edge = np.zeros_like(vm)
        edge[1:, :] |= vm[1:, :] ^ vm[:-1, :]
        edge[:, 1:] |= vm[:, 1:] ^ vm[:, :-1]
        rgb[edge] = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    return np.asarray(np.clip(np.round(rgb * 255.0), 0.0, 255.0), dtype=np.uint8)


def _zoom_nearest(img_u8: np.ndarray, scale: int = 4) -> np.ndarray:
    return np.repeat(np.repeat(img_u8, scale, axis=0), scale, axis=1)


def build_4x_macro_detail_strip(
    albedo_uv: np.ndarray,
    micro_normal_uv: np.ndarray,
    iris_detail: np.ndarray | None = None,
    *,
    crop_size: int = 24,
    zoom: int = 4,
) -> np.ndarray:
    """Build 4x macro detail strip: Nose-Ala Pores | Eye-Corner Wrinkle/MicroNormal | Left Iris."""
    alb_u8 = _array_to_srgb_u8(albedo_uv, max_size=albedo_uv.shape[0], is_normal=False)
    mn_u8 = _array_to_srgb_u8(micro_normal_uv, max_size=micro_normal_uv.shape[0], is_normal=True)
    h, w = alb_u8.shape[:2]
    cs = min(crop_size, h // 2, w // 2)
    half = cs // 2

    def _crop(arr: np.ndarray, cy_frac: float, cx_frac: float) -> np.ndarray:
        cy = int(np.clip(round(cy_frac * arr.shape[0]), half, arr.shape[0] - half))
        cx = int(np.clip(round(cx_frac * arr.shape[1]), half, arr.shape[1] - half))
        patch = arr[cy - half : cy - half + cs, cx - half : cx - half + cs]
        return _zoom_nearest(patch, scale=zoom)

    nose_crop = _crop(alb_u8, 0.52, 0.50)
    eye_pore_crop = _crop(mn_u8, 0.42, 0.62)
    if iris_detail is not None:
        iris_u8 = _array_to_srgb_u8(iris_detail, max_size=iris_detail.shape[0], is_normal=False)
        ih, iw = iris_u8.shape[:2]
        ics = min(cs, ih, iw)
        iy0 = (ih - ics) // 2
        ix0 = (iw - ics) // 2
        iris_patch = iris_u8[iy0 : iy0 + ics, ix0 : ix0 + ics]
        iris_zoom = _zoom_nearest(iris_patch, scale=zoom)
        # Pad or crop to match nose_crop height
        target_h = nose_crop.shape[0]
        if iris_zoom.shape[0] != target_h:
            idx = np.linspace(0, iris_zoom.shape[0] - 1, target_h).astype(np.int64)
            iris_zoom = iris_zoom[idx][:, idx]
    else:
        iris_zoom = np.full_like(nose_crop, 24)

    sep = np.full((nose_crop.shape[0], 3, 3), 51, dtype=np.uint8)
    return np.concatenate([nose_crop, sep, eye_pore_crop, sep, iris_zoom], axis=1)


def build_6panel_comparison_strip(
    panels: Sequence[tuple[str, np.ndarray]],
    *,
    panel_size: int = 96,
) -> np.ndarray:
    """Concatenate up to 6 labeled facial renders side-by-side into one uint8 sRGB strip."""
    tiles: list[np.ndarray] = []
    for _, arr in panels[:6]:
        if arr.dtype == np.uint8 and arr.ndim == 3:
            u8 = arr
        else:
            u8 = _array_to_srgb_u8(arr, max_size=panel_size, is_normal=False)
        if u8.shape[0] != panel_size or u8.shape[1] != panel_size:
            iy = np.linspace(0, u8.shape[0] - 1, panel_size).astype(np.int64)
            ix = np.linspace(0, u8.shape[1] - 1, panel_size).astype(np.int64)
            u8 = u8[iy][:, ix]
        tiles.append(u8)
    if not tiles:
        return np.zeros((panel_size, panel_size, 3), dtype=np.uint8)
    sep = np.full((panel_size, 2, 3), 51, dtype=np.uint8)
    out = tiles[0]
    for tile in tiles[1:]:
        out = np.concatenate([out, sep, tile], axis=1)
    return out


def _find_ffmpeg_binary() -> str | None:
    """Locate system ``ffmpeg`` or ``imageio_ffmpeg`` bundled binary if installed."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
        return None


def _encode_frames_to_h264_mp4(
    frames_u8: Sequence[np.ndarray],
    output_mp4: Path,
    *,
    fps: int = 24,
) -> bool:
    """Encode uint8 RGB frames into H.264 ``yuv420p`` MP4 via ffmpeg; return True if encoded."""
    ffmpeg = _find_ffmpeg_binary()
    if ffmpeg is None or not frames_u8:
        return False
    h, w = frames_u8[0].shape[:2]
    # H.264 yuv420p requires even width & height
    eh = h if h % 2 == 0 else h - 1
    ew = w if w % 2 == 0 else w - 1
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{ew}x{eh}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.run(  # noqa: S603
        cmd,
        input=b"".join(
            np.ascontiguousarray(f[:eh, :ew, :3], dtype=np.uint8).tobytes() for f in frames_u8
        ),
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0 and output_mp4.is_file() and output_mp4.stat().st_size > 0


@dataclass
class DiagnosticVideoArtifact:
    """Result of generating a 360 Light-Sweep or ARKit52 expression diagnostic animation."""

    name: str
    frame_count: int
    fps: int
    column_labels: list[str]
    mp4_path: str | None = None
    mp4_encoded: bool = False
    strip_png_path: str | None = None
    frame_data_uris: list[str] = field(default_factory=list)


def render_light_sweep_360_video(
    gt_head: SynthesizedHeadGT,
    packs_by_label: Sequence[tuple[str, FacialPBRPack]],
    output_dir: str | Path,
    *,
    n_frames: int = 24,
    render_size: int = 96,
    fps: int = 24,
    embed_max_frames: int = 12,
) -> DiagnosticVideoArtifact:
    """Render synchronized multi-column 360 deg horizontal key-light sweep animation & optional MP4."""
    out_d = Path(output_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    cam = build_face_camera_rig("rig_1v_front", width=render_size, height=render_size)[0]
    gbuf = rasterize_head_gbuffer(gt_head.template, cam, id_coeffs=gt_head.id_coeffs)

    frames_u8: list[np.ndarray] = []
    labels = [lbl for lbl, _ in packs_by_label]
    for fi in range(n_frames):
        ang = 2.0 * math.pi * fi / max(n_frames, 1)
        lx, lz = math.sin(ang), math.cos(ang)
        suite = FaceLightSuite(
            name=f"sweep_{fi:02d}",
            role="eval",
            lights=(DirectionalLight((lx, 0.25, lz), (1.0, 0.98, 0.95), intensity=1.18),),
            ambient_sky=(0.12, 0.13, 0.15),
            ambient_ground=(0.07, 0.06, 0.06),
            sss_strength=0.65,
        )
        cols: list[tuple[str, np.ndarray]] = []
        for lbl, pack in packs_by_label:
            rgb, _, _ = shade_head_gbuffer(gbuf, pack, suite)
            cols.append((lbl, rgb))
        frames_u8.append(build_6panel_comparison_strip(cols, panel_size=render_size))

    mp4_p = out_d / f"{gt_head.asset_id}_light_sweep_360.mp4"
    encoded = _encode_frames_to_h264_mp4(frames_u8, mp4_p, fps=fps)

    # Always write a 4-keyframe contact strip PNG + compact embedded frame URIs for HTML playback
    key_idxs = np.linspace(0, len(frames_u8) - 1, min(4, len(frames_u8))).astype(np.int64)
    strip_img = np.concatenate([frames_u8[int(i)] for i in key_idxs], axis=0)
    strip_p = out_d / f"{gt_head.asset_id}_light_sweep_strip.png"
    _write_png_stdlib(strip_p, strip_img)

    emb_idxs = np.linspace(0, len(frames_u8) - 1, min(embed_max_frames, len(frames_u8))).astype(
        np.int64
    )
    uris = [_encode_rgb_u8_to_png_data_uri(frames_u8[int(i)]) for i in emb_idxs]

    return DiagnosticVideoArtifact(
        name=f"{gt_head.asset_id}_light_sweep_360",
        frame_count=len(frames_u8),
        fps=fps,
        column_labels=labels,
        mp4_path=str(mp4_p) if encoded else None,
        mp4_encoded=encoded,
        strip_png_path=str(strip_p),
        frame_data_uris=uris,
    )


def render_expr_turntable_video(
    gt_head: SynthesizedHeadGT,
    recon_pack: FacialPBRPack,
    output_dir: str | Path,
    *,
    n_frames: int = 16,
    render_size: int = 96,
    fps: int = 24,
    embed_max_frames: int = 10,
) -> DiagnosticVideoArtifact:
    """Render ARKit52 expression cycle (brow_raise/frown/smile/squint) + +/-45 deg head turntable."""
    out_d = Path(output_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    suite = FaceLightSuite(
        name="expr_studio",
        role="eval",
        lights=(
            DirectionalLight((0.40, 0.48, 0.78), (1.0, 0.99, 0.96), intensity=0.95),
            DirectionalLight((-0.55, 0.15, 0.80), (0.88, 0.92, 1.0), intensity=0.35),
        ),
    )
    expr_channels = ("brow_raise", "brow_frown", "nasolabial_smile", "eye_squint")
    frames_u8: list[np.ndarray] = []
    for fi in range(n_frames):
        frac = fi / max(n_frames - 1, 1)
        az = 45.0 * math.sin(2.0 * math.pi * frac)
        ch = expr_channels[(fi * len(expr_channels)) // max(n_frames, 1)]
        amp = 0.85 * math.sin(math.pi * ((fi % max(1, n_frames // 4)) / max(1, n_frames // 4)))
        ew = {ch: max(0.15, amp)}
        build_face_camera_rig("rig_1v_front", width=render_size, height=render_size)[0]
        # Construct yaw-rotated camera cleanly via rig helper
        rad_az = math.radians(az)
        radius = 0.46
        eye = np.array(
            [radius * math.sin(rad_az), 0.0, radius * math.cos(rad_az)], dtype=np.float64
        )
        from synapse.bench.face_tex_rig import FaceCameraView, _build_look_at_w2c, _build_pinhole_k

        k_mat = _build_pinhole_k(render_size, render_size, 36.0)
        w2c_mat = _build_look_at_w2c(eye, np.zeros(3, dtype=np.float64))
        rot_cam = FaceCameraView(
            view_index=fi,
            name=f"turn_{fi:02d}",
            azimuth_deg=az,
            elevation_deg=0.0,
            eye=(float(eye[0]), float(eye[1]), float(eye[2])),
            target=(0.0, 0.0, 0.0),
            camera_k=tuple((float(r[0]), float(r[1]), float(r[2])) for r in k_mat),
            w2c=tuple((float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in w2c_mat),
            width=render_size,
            height=render_size,
            fov_deg=36.0,
            expr_weights=tuple(ew.items()),
        )
        rgb_gt, _, _ = render_textured_head_view(
            gt_head.template,
            gt_head.gt_pack,
            rot_cam,
            suite,
            id_coeffs=gt_head.id_coeffs,
            expr_weights=ew,
        )
        rgb_pred, _, _ = render_textured_head_view(
            gt_head.template,
            recon_pack,
            rot_cam,
            suite,
            id_coeffs=gt_head.id_coeffs,
            expr_weights=ew,
        )
        frames_u8.append(
            build_6panel_comparison_strip(
                [("GT 3D", rgb_gt), ("Reconstructed", rgb_pred)], panel_size=render_size
            )
        )

    mp4_p = out_d / f"{gt_head.asset_id}_expr_turntable.mp4"
    encoded = _encode_frames_to_h264_mp4(frames_u8, mp4_p, fps=fps)

    key_idxs = np.linspace(0, len(frames_u8) - 1, min(4, len(frames_u8))).astype(np.int64)
    strip_p = out_d / f"{gt_head.asset_id}_expr_turntable_strip.png"
    _write_png_stdlib(strip_p, np.concatenate([frames_u8[int(i)] for i in key_idxs], axis=0))

    emb_idxs = np.linspace(0, len(frames_u8) - 1, min(embed_max_frames, len(frames_u8))).astype(
        np.int64
    )
    uris = [_encode_rgb_u8_to_png_data_uri(frames_u8[int(i)]) for i in emb_idxs]
    return DiagnosticVideoArtifact(
        name=f"{gt_head.asset_id}_expr_turntable",
        frame_count=len(frames_u8),
        fps=fps,
        column_labels=["GT 3D", "Reconstructed"],
        mp4_path=str(mp4_p) if encoded else None,
        mp4_encoded=encoded,
        strip_png_path=str(strip_p),
        frame_data_uris=uris,
    )


def _build_radar_svg(
    pillars: dict[str, float],
    *,
    overlay_series: Sequence[tuple[str, dict[str, float], str]] = (),
) -> str:
    """Generate a 5-pillar inline SVG radar chart (0..100) with optional multi-series overlay."""
    labels = [
        ("photometric_id", "Photometric & ID"),
        ("delighting_relight", "Delighting & Relight"),
        ("physical_microdetail", "Physical & Micro-Detail"),
        ("uv_seam_wrinkles", "UV Seam & Wrinkles"),
        ("engine_readiness", "FaceJev & Readiness"),
    ]
    cx, cy, r_max = 175.0, 155.0, 102.0
    n = len(labels)
    grid_polys: list[str] = []
    for frac in (0.25, 0.50, 0.75, 1.0):
        pts = []
        for i in range(n):
            ang = -math.pi / 2.0 + 2.0 * math.pi * i / n
            pts.append(
                f"{cx + r_max * frac * math.cos(ang):.1f},{cy + r_max * frac * math.sin(ang):.1f}"
            )
        grid_polys.append(
            f'<polygon points="{" ".join(pts)}" fill="none" stroke="#334155" stroke-width="1"/>'
        )

    axis_elems: list[str] = []
    for i, (key, label) in enumerate(labels):
        ang = -math.pi / 2.0 + 2.0 * math.pi * i / n
        ax = cx + r_max * math.cos(ang)
        ay = cy + r_max * math.sin(ang)
        lx = cx + (r_max + 24.0) * math.cos(ang)
        ly = cy + (r_max + 18.0) * math.sin(ang)
        axis_elems.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="#475569"/>'
        )
        axis_elems.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#e2e8f0" font-size="10.5" text-anchor="middle">'
            f"{html.escape(label)} ({pillars.get(key, 0.0):.0f})</text>"
        )

    def _poly(p_map: dict[str, float], fill: str, stroke: str) -> str:
        dpts = []
        for i, (key, _) in enumerate(labels):
            ang = -math.pi / 2.0 + 2.0 * math.pi * i / n
            val = float(np.clip(p_map.get(key, 0.0), 0.0, 100.0)) / 100.0
            dpts.append(
                f"{cx + r_max * val * math.cos(ang):.1f},{cy + r_max * val * math.sin(ang):.1f}"
            )
        return (
            f'<polygon points="{" ".join(dpts)}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
        )

    polys = [_poly(pillars, "rgba(56,189,248,0.28)", "#38bdf8")]
    legend_items = []
    for idx, (s_name, s_pillars, s_color) in enumerate(overlay_series):
        polys.append(_poly(s_pillars, "none", s_color))
        legend_items.append(
            f'<text x="12" y="{295 + idx * 13}" fill="{s_color}" font-size="10">'
            f"&#9632; {html.escape(s_name)}</text>"
        )

    view_h = 310 + max(0, len(overlay_series) * 14)
    return (
        f'<svg viewBox="0 0 350 {view_h}" width="350" height="{view_h}" xmlns="http://www.w3.org/2000/svg">'
        + "".join(grid_polys)
        + "".join(axis_elems)
        + "".join(polys)
        + "".join(legend_items)
        + "</svg>"
    )


def render_face_tex_bench_html(
    scorecards: list[FaceTexBenchScorecard],
    comparison: dict[str, Any] | None = None,
    *,
    output_path: str | Path | None = None,
) -> str:
    """Render a zero-CDN self-contained HTML dashboard for FaceTexBench-v1 (PR-FT13)."""
    primary = scorecards[0]
    radar_svg = _build_radar_svg(primary.pillar_scores)

    channel_cards: list[str] = []
    relight_cards: list[str] = []
    for out in primary.outcomes:
        if out.preview_pack is not None:
            p = out.preview_pack
            maps: list[tuple[str, np.ndarray, bool]] = [
                ("Albedo (Delit)", p.albedo, False),
                ("Macro Normal", p.normal, True),
                ("Micro Pore Normal", p.micro_normal, True),
                ("Roughness", p.roughness, False),
                ("Specular", p.specular, False),
                ("AO / Cavity", p.ao_cavity, False),
                ("Displacement", p.displacement, False),
                ("SSS Thickness", p.thickness, False),
                ("Peach Fuzz Mask", p.fuzz_mask, False),
                ("Dynamic Wrinkle", p.wrinkle_bank.combined_wrinkle_normal(p.resolution), True),
            ]
            if p.eye_subpack is not None:
                maps.append(("Eye Iris (De-glint)", p.eye_subpack.iris_detail, False))
            for title, arr, is_n in maps:
                uri = _array_to_png_data_uri(arr, is_normal=is_n)
                channel_cards.append(
                    f'<div class="card"><img src="{uri}" alt="{html.escape(title)}"/>'
                    f'<div class="cap">{html.escape(title)}</div></div>'
                )
        if out.relight_strip and not relight_cards:
            for r_title, r_arr in out.relight_strip.items():
                uri = _array_to_png_data_uri(r_arr, is_normal=False)
                relight_cards.append(
                    f'<div class="card"><img src="{uri}" alt="{html.escape(r_title)}"/>'
                    f'<div class="cap">{html.escape(r_title)}</div></div>'
                )
        if channel_cards and relight_cards:
            break

    recipe_rows: list[str] = []
    for sc in scorecards:
        badge = '<span class="ok">PASS</span>' if sc.passed else '<span class="fail">FAIL</span>'
        m = sc.aggregate_metrics
        recipe_rows.append(
            "<tr>"
            f"<td>{html.escape(sc.recipe)}</td>"
            f"<td>{badge}</td>"
            f"<td>{sc.composite_score:.2f}</td>"
            f"<td>{m.get('light_flip_albedo_delta_e00', 0.0):.2f}</td>"
            f"<td>{m.get('relight_ssim', 0.0):.3f}</td>"
            f"<td>{m.get('id_cosine_sim', 0.0):.3f}</td>"
            f"<td>{m.get('transfer_normal_err_deg', 0.0):.2f}&deg;</td>"
            f"<td>{m.get('uv_valid_coverage', 0.0) * 100.0:.1f}%</td>"
            "</tr>"
        )

    violations = list(primary.hard_violations)
    if comparison:
        violations.extend(str(r) for r in comparison.get("regressions", []))
    viol_html = (
        "<ul>" + "".join(f"<li>{html.escape(v)}</li>" for v in violations) + "</ul>"
        if violations
        else '<p class="ok">0 Hard Gate violations &amp; 0 baseline regressions.</p>'
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>FaceTexBench-v1 Dashboard ({html.escape(primary.suite_mode)})</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0f172a; color:#e2e8f0; margin:24px; }}
h1,h2 {{ color:#f8fafc; }}
.grid {{ display:flex; flex-wrap:wrap; gap:12px; margin:12px 0; }}
.card {{ background:#1e293b; border:1px solid #334155; border-radius:8px; padding:8px; width:136px; text-align:center; }}
.card img {{ width:120px; height:120px; object-fit:contain; border-radius:4px; background:#020617; }}
.cap {{ font-size:11px; margin-top:6px; color:#cbd5e1; }}
table {{ border-collapse:collapse; width:100%; background:#1e293b; margin:12px 0; }}
th,td {{ border:1px solid #334155; padding:8px 10px; text-align:left; font-size:13px; }}
th {{ background:#0f172a; color:#94a3b8; }}
.ok {{ color:#4ade80; font-weight:600; }}
.fail {{ color:#f87171; font-weight:600; }}
.hero {{ display:flex; gap:24px; align-items:center; flex-wrap:wrap; background:#1e293b; padding:16px; border-radius:10px; border:1px solid #334155; }}
</style>
</head>
<body>
<h1>FaceTexBench-v1 Facial PBR Texture Benchmark</h1>
<div class="hero">
  <div>{radar_svg}</div>
  <div>
    <h2>Suite: {html.escape(primary.suite_mode)} &middot; Primary Recipe: {html.escape(primary.recipe)}</h2>
    <p>Composite Score: <strong>{primary.composite_score:.2f} / 100</strong></p>
    {viol_html}
  </div>
</div>
<h2>Recipe Ablation Summary</h2>
<table>
<thead><tr><th>Recipe</th><th>Gate</th><th>Composite</th><th>Light-Flip &Delta;E00 &darr;</th><th>Relight SSIM &uarr;</th><th>ID Cosine &uarr;</th><th>UV Transfer Err &darr;</th><th>UV Coverage &uarr;</th></tr></thead>
<tbody>{"".join(recipe_rows)}</tbody>
</table>
<h2>Multi-Light Relighting Strip</h2>
<div class="grid">{"".join(relight_cards)}</div>
<h2>10+1 Channel OpenPBR / MaterialIR v2 UV Preview Matrix</h2>
<div class="grid">{"".join(channel_cards)}</div>
</body>
</html>
"""
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(doc, encoding="utf-8")
    return doc


def render_face_tex_bench_v2_html(
    *,
    suite_mode: str,
    cells: Sequence[FaceTexAblationCell],
    ablation_matrix: dict[str, Any],
    fairness_summary: dict[str, Any],
    jev_reports: Sequence[FaceJevAuditReport] = (),
    videos: Sequence[DiagnosticVideoArtifact] = (),
    baseline_comparison: dict[str, Any] | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Render zero-CDN interactive FaceTexBench-v2 HTML dashboard (Phase E3, DESIGN §6)."""
    if not cells:
        raise ValueError("render_face_tex_bench_v2_html requires at least one FaceTexAblationCell.")

    # Pick highest-stage cells for primary radar, plus R0 overlay if present
    primary_stage = max(
        {c.stage_recipe for c in cells},
        key=lambda r: ALL_STAGE_RECIPES.index(r) if r in ALL_STAGE_RECIPES else 0,
    )
    prim_cells = [c for c in cells if c.stage_recipe == primary_stage]
    r0_cells = [c for c in cells if c.stage_recipe == "R0_raw_uv_bake"]

    def _mean_pillars(grp: Sequence[FaceTexAblationCell]) -> dict[str, float]:
        keys = (
            "photometric_id",
            "delighting_relight",
            "physical_microdetail",
            "uv_seam_wrinkles",
            "engine_readiness",
        )
        return {
            k: round(float(np.mean([c.report.pillar_scores.get(k, 0.0) for c in grp])), 2)
            for k in keys
        }

    prim_pillars = _mean_pillars(prim_cells)
    prim_score = round(float(np.mean([c.report.composite_score for c in prim_cells])), 2)
    overlays: list[tuple[str, dict[str, float], str]] = []
    if r0_cells and primary_stage != "R0_raw_uv_bake":
        overlays.append(("R0 Raw Bake", _mean_pillars(r0_cells), "#f97316"))
    radar_svg = _build_radar_svg(prim_pillars, overlay_series=overlays)

    # 2D Model x Stage Recipe ablation heatmap rows
    ablation_rows: list[str] = []
    for lane, stage_map in ablation_matrix.get("lanes", {}).items():
        for stage_id, info in stage_map.items():
            m = info.get("metrics", {})
            d = info.get("delta_vs_anchor", {})

            def _badge(val: float, lower_better: bool = False) -> str:
                if abs(val) < 1e-4:
                    return '<span class="muted">0.00</span>'
                good = (val < 0.0) if lower_better else (val > 0.0)
                cls = "ok" if good else "fail"
                sign = "+" if val > 0 else ""
                return f'<span class="{cls}">{sign}{val:.2f}</span>'

            ablation_rows.append(
                "<tr>"
                f"<td>{html.escape(lane)}</td>"
                f"<td><strong>{html.escape(stage_id)}</strong></td>"
                f"<td>{info.get('asset_count', 0)}</td>"
                f"<td>{m.get('composite_score', 0.0):.2f} ({_badge(d.get('composite_score', 0.0))})</td>"
                f"<td>{m.get('light_flip_albedo_delta_e00', 0.0):.2f} ({_badge(d.get('light_flip_albedo_delta_e00', 0.0), True)})</td>"
                f"<td>{m.get('relight_ssim', 0.0):.3f} ({_badge(d.get('relight_ssim', 0.0))})</td>"
                f"<td>{m.get('sss_rim_backlight_ssim', 0.0):.3f} ({_badge(d.get('sss_rim_backlight_ssim', 0.0))})</td>"
                f"<td>{m.get('uv_albedo_visible_delta_e00', 0.0):.2f}</td>"
                f"<td>{m.get('transfer_normal_err_deg', 0.0):.2f}&deg;</td>"
                "</tr>"
            )

    # Fitzpatrick I-VI fairness table (NEG-FT09)
    fair_ok = bool(fairness_summary.get("fairness_passed", True))
    fair_rows = "".join(
        f"<tr><td>{html.escape(sk)}</td><td>{val:.3f}</td></tr>"
        for sk, val in sorted(fairness_summary.get("group_means", {}).items())
    )
    fair_badge = (
        f'<span class="ok">PASS (spread={fairness_summary.get("max_min_spread", 0.0):.2f} &le; {fairness_summary.get("max_allowed_spread", 2.5):.1f})</span>'
        if fair_ok
        else f'<span class="fail">FAIL (spread={fairness_summary.get("max_min_spread", 0.0):.2f} &gt; {fairness_summary.get("max_allowed_spread", 2.5):.1f})</span>'
    )

    # FaceJevCritic 10-probe audit rows
    jev_rows: list[str] = []
    for jr in jev_reports:
        defects_str = ", ".join(jr.flagged_defects) if jr.flagged_defects else "None"
        jev_rows.append(
            "<tr>"
            f"<td>{html.escape(jr.asset_id)}</td>"
            f"<td>{html.escape(jr.transport_id)}</td>"
            f"<td><strong>{jr.cleanliness_score:.3f}</strong></td>"
            f"<td>{html.escape(defects_str)}</td>"
            "</tr>"
        )
    jev_section = (
        "<h2>FaceJevCritic 10-Probe Facial Defect Audit (NEG-FT09)</h2>"
        "<table><thead><tr><th>Asset</th><th>Transport</th><th>Cleanliness &uarr;</th><th>Flagged Probes</th></tr></thead>"
        f"<tbody>{''.join(jev_rows)}</tbody></table>"
        if jev_rows
        else ""
    )

    # Interactive 360 Light-Sweep & ARKit52 Expression Video Players (HTML5 <video> or zero-CDN JS frame flipper)
    video_cards: list[str] = []
    anim_payloads: dict[str, list[str]] = {}
    for vid in videos:
        vid_id = f"anim_{html.escape(vid.name)}"
        if vid.mp4_encoded and vid.mp4_path:
            mp4_rel = Path(vid.mp4_path).name
            media_html = (
                f'<video controls loop muted playsinline width="360">'
                f'<source src="videos/{html.escape(mp4_rel)}" type="video/mp4"/>'
                "</video>"
            )
        elif vid.frame_data_uris:
            anim_payloads[vid_id] = vid.frame_data_uris
            media_html = (
                f'<img id="{vid_id}" src="{vid.frame_data_uris[0]}" alt="{html.escape(vid.name)}" '
                'style="max-width:100%;border-radius:6px;background:#020617;"/>'
                f'<div class="cap">Animated {len(vid.frame_data_uris)}-frame interactive sweep '
                f"({' | '.join(html.escape(c) for c in vid.column_labels)})</div>"
            )
        else:
            media_html = '<div class="muted">No frames rendered.</div>'
        video_cards.append(f'<div class="vcard"><h3>{html.escape(vid.name)}</h3>{media_html}</div>')
    video_section = (
        "<h2>360&deg; Light-Sweep &amp; ARKit52 Expression Diagnostic Animations</h2>"
        f'<div class="grid">{"".join(video_cards)}</div>'
        if video_cards
        else ""
    )

    # Per-asset diagnostic gallery (6-panel strip + UV ΔE00 / Normal heatmaps + 4x Macro crops)
    gallery_cards: list[str] = []
    for c in prim_cells:
        status_cls = "pass" if c.passed else "fail"
        status_txt = "PASS" if c.passed else "FAIL"
        strips_html: list[str] = []
        panels: list[tuple[str, np.ndarray]] = []
        if c.input_preview_rgb is not None:
            panels.append(("Input", c.input_preview_rgb))
        for k_l in ("Eval-Studio-3Point", "Eval-Opposite-Hard", "Eval-Rim-Backlight-SSS"):
            if k_l in c.gt_eval_renders:
                panels.append((f"GT {k_l}", c.gt_eval_renders[k_l]))
            if k_l in c.pred_eval_renders:
                panels.append((f"Pred {k_l}", c.pred_eval_renders[k_l]))
        if panels:
            comp_strip = build_6panel_comparison_strip(panels[:6], panel_size=96)
            strips_html.append(
                f'<div><div class="cap">Multi-Light Relight Comparison ({" | ".join(html.escape(p[0]) for p in panels[:6])})</div>'
                f'<img src="{_encode_rgb_u8_to_png_data_uri(comp_strip)}" style="max-width:100%;border-radius:4px;"/></div>'
            )
        hm_items: list[str] = []
        if c.albedo_delta_e00_map is not None:
            de_hm = render_uv_error_heatmap_rgb(
                c.albedo_delta_e00_map,
                vmin=0.0,
                vmax=10.0,
                visible_mask=c.reconstructed_pack.visibility_mask if c.reconstructed_pack else None,
            )
            hm_items.append(
                f'<div class="mini"><img src="{_encode_rgb_u8_to_png_data_uri(de_hm)}"/><div class="cap">UV Albedo &Delta;E00 (0&rarr;10)</div></div>'
            )
        if c.normal_angle_err_deg_map is not None:
            n_hm = render_uv_error_heatmap_rgb(c.normal_angle_err_deg_map, vmin=0.0, vmax=25.0)
            hm_items.append(
                f'<div class="mini"><img src="{_encode_rgb_u8_to_png_data_uri(n_hm)}"/><div class="cap">UV Normal Err (0&deg;&rarr;25&deg;)</div></div>'
            )
        if c.reconstructed_pack is not None:
            macro = build_4x_macro_detail_strip(
                c.reconstructed_pack.albedo,
                c.reconstructed_pack.micro_normal,
                c.reconstructed_pack.eye_subpack.iris_detail
                if c.reconstructed_pack.eye_subpack is not None
                else None,
            )
            hm_items.append(
                f'<div class="mini" style="width:auto;"><img src="{_encode_rgb_u8_to_png_data_uri(macro)}" style="width:auto;height:96px;"/><div class="cap">4&times; Macro: Nose Pores | Eye MicroNormal | Iris</div></div>'
            )

        gallery_cards.append(
            f'<div class="acard" data-track="{html.escape(c.track)}" data-status="{status_cls}">'
            f"<h3>{html.escape(c.asset_id)} &middot; {html.escape(c.tier)} ({html.escape(c.skin_profile)}) "
            f'<span class="{("ok" if c.passed else "fail")}">{status_txt}</span></h3>'
            f'<p class="muted">Score: <strong>{c.report.composite_score:.2f}</strong> | '
            f"Light-Flip &Delta;E00: {c.report.light_flip_albedo_delta_e00:.2f} | "
            f"Relight SSIM: {c.report.relight_ssim:.3f} | "
            f"SSS Rim: {c.report.sss_rim_backlight_ssim:.3f} | "
            f"ID Cos: {c.report.id_cosine_sim:.3f}</p>"
            + "".join(strips_html)
            + f'<div class="grid">{"".join(hm_items)}</div>'
            + "</div>"
        )

    reg_list = baseline_comparison.get("regressions", []) if baseline_comparison else []
    reg_html = (
        "<ul>" + "".join(f"<li class='fail'>{html.escape(str(r))}</li>" for r in reg_list) + "</ul>"
        if reg_list
        else '<p class="ok">0 baseline regressions detected.</p>'
    )

    anim_js = (
        f"const ANIMS = {json.dumps(anim_payloads)};\n"
        "Object.keys(ANIMS).forEach(id => { let idx = 0; const frames = ANIMS[id]; "
        "const el = document.getElementById(id); if (!el || frames.length < 2) return; "
        "setInterval(() => { idx = (idx + 1) % frames.length; el.src = frames[idx]; }, 160); });\n"
        "function filterCards(mode) { document.querySelectorAll('.acard').forEach(el => { "
        "const show = mode === 'all' || el.dataset.track === mode || el.dataset.status === mode; "
        "el.style.display = show ? 'block' : 'none'; }); }"
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>FaceTexBench-v2 Dashboard ({html.escape(suite_mode)})</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0f172a; color:#e2e8f0; margin:24px; }}
h1,h2,h3 {{ color:#f8fafc; }}
.hero {{ display:flex; gap:24px; align-items:center; flex-wrap:wrap; background:#1e293b; padding:16px; border-radius:10px; border:1px solid #334155; }}
.grid {{ display:flex; flex-wrap:wrap; gap:12px; margin:12px 0; }}
.vcard {{ background:#1e293b; border:1px solid #334155; border-radius:8px; padding:12px; max-width:440px; }}
.acard {{ background:#1e293b; border:1px solid #334155; border-radius:8px; padding:14px; margin:12px 0; }}
.mini {{ background:#0f172a; border:1px solid #334155; border-radius:6px; padding:6px; width:112px; text-align:center; }}
.mini img {{ width:96px; height:96px; object-fit:contain; border-radius:4px; }}
.cap {{ font-size:11px; margin-top:4px; color:#cbd5e1; }}
.muted {{ color:#94a3b8; font-size:12.5px; }}
table {{ border-collapse:collapse; width:100%; background:#1e293b; margin:12px 0; }}
th,td {{ border:1px solid #334155; padding:7px 10px; text-align:left; font-size:13px; }}
th {{ background:#0f172a; color:#94a3b8; }}
.ok {{ color:#4ade80; font-weight:600; }}
.fail {{ color:#f87171; font-weight:600; }}
button {{ background:#1e293b; color:#e2e8f0; border:1px solid #475569; border-radius:6px; padding:6px 12px; cursor:pointer; margin-right:6px; }}
button:hover {{ background:#334155; }}
</style>
</head>
<body>
<h1>FaceTexBench-v2 Dual-Track Facial PBR Evaluation Dashboard</h1>
<div class="hero">
  <div>{radar_svg}</div>
  <div>
    <h2>Suite: {html.escape(suite_mode)} &middot; Primary Stage: {html.escape(primary_stage)}</h2>
    <p>Composite Score: <strong>{prim_score:.2f} / 100</strong> &middot; Evaluated Assets: <strong>{len(prim_cells)}</strong></p>
    <p>Fitzpatrick I&ndash;VI Fairness (NEG-FT09): {fair_badge}</p>
    {reg_html}
  </div>
</div>
<h2>2D Ablation Matrix (Model Lane &times; Stage Recipe R0..R5)</h2>
<table>
<thead><tr><th>Model Lane</th><th>Stage Recipe</th><th>N</th><th>Composite (&Delta;R0)</th><th>Light-Flip &Delta;E00 &darr;</th><th>Relight SSIM &uarr;</th><th>SSS Rim &uarr;</th><th>UV Albedo &Delta;E00 &darr;</th><th>UV Transfer &darr;</th></tr></thead>
<tbody>{"".join(ablation_rows)}</tbody>
</table>
<h2>Fitzpatrick I&ndash;VI Cross-Skin-Tone Fairness (NEG-FT09)</h2>
<table><thead><tr><th>Skin Profile</th><th>Mean Light-Flip &Delta;E00 &darr;</th></tr></thead><tbody>{fair_rows}</tbody></table>
{jev_section}
{video_section}
<h2>Per-Asset Diagnostic Gallery (Heatmaps &amp; 4&times; Macro Crops)</h2>
<div>
  <button onclick="filterCards('all')">All ({len(prim_cells)})</button>
  <button onclick="filterCards('track_a_3d_gt')">Track A (3D GT)</button>
  <button onclick="filterCards('track_b_real_capture')">Track B (Real Capture)</button>
  <button onclick="filterCards('pass')">PASS Only</button>
  <button onclick="filterCards('fail')">FAIL Only</button>
</div>
{"".join(gallery_cards)}
<script>{anim_js}</script>
</body>
</html>
"""
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(doc, encoding="utf-8")
    return doc


def export_face_tex_scorecard_to_traceboard(
    scorecard: FaceTexBenchScorecard, log_dir: str | Path, *, step: int = 0
) -> bool:
    """Export FaceTexBench scalar metrics to aether-traceboard ``.tbevt`` if installed."""
    try:
        from aether_traceboard import FileCollector, Probe
    except ImportError:
        return False
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = Probe()
    probe.add_collector(FileCollector(out_dir))
    probe.activate()
    probe.begin_run(f"face_tex_bench_{scorecard.recipe}")
    try:
        for k, v in scorecard.aggregate_metrics.items():
            probe.log_scalar(f"face_tex_bench/{scorecard.recipe}/{k}", float(v), step=step)
        for pk, pv in scorecard.pillar_scores.items():
            probe.log_scalar(f"face_tex_bench/pillar/{pk}", float(pv), step=step)
        probe.end_run("finished")
        return True
    except Exception:
        with contextlib.suppress(Exception):
            probe.end_run("failed")
        return False
