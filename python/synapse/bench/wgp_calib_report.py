# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Zero-CDN Engineering Inspection HTML Dashboard for ``WGP-Calib-v1`` (PR-WC03).

Generates inline base64 PNG diagnostic tiles per standard calibration model (``WC01..WC10``):
  1. 3/4 Isometric Shaded View (azimuth 35 deg, elevation 26 deg).
  2. Front + Top Orthographic Shaded Views.
  3. Normal Orientation Diagnostic Map (outward front-facing green vs inverted red).
  4. Mid-Plane Cutaway Cross-Section (solid cyan + interior enclosed cavity holes amber).
"""

from __future__ import annotations

import base64
import html
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from synapse.bench.wgp_calib_models import WgpCalibSpec
from synapse.bench.wgp_roundtrip_gt import (
    extract_exact_mesh_slice_stack,
    render_turntable_shaded_depth,
)
from synapse.io.png import encode_png_stdlib
from synapse.recon.wgp_geo import CompiledWgpAsset

if TYPE_CHECKING:
    from synapse.bench.wgp_calib_verifier import WgpCalibSuiteReport


def _png_data_uri(rgb_u8: np.ndarray) -> str:
    b64 = base64.b64encode(encode_png_stdlib(rgb_u8)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _shaded_tile_rgb(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    azimuth_deg: float,
    elevation_deg: float,
    grid_size: int = 128,
) -> np.ndarray:
    depth, mask = render_turntable_shaded_depth(
        vertices,
        faces,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        grid_size=grid_size,
    )
    canvas = np.full((grid_size, grid_size, 3), 18, dtype=np.uint8)
    # Soft studio blue-slate shading for foreground
    shade = np.clip(depth, 0.0, 1.0)
    r = np.clip(np.rint(75.0 + 165.0 * shade), 0, 255).astype(np.uint8)
    g = np.clip(np.rint(115.0 + 130.0 * shade), 0, 255).astype(np.uint8)
    b = np.clip(np.rint(165.0 + 85.0 * shade), 0, 255).astype(np.uint8)
    canvas[mask, 0] = r[mask]
    canvas[mask, 1] = g[mask]
    canvas[mask, 2] = b[mask]
    return canvas


def _normal_orientation_diagnostic_rgb(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    azimuth_deg: float = 35.0,
    elevation_deg: float = 26.0,
    grid_size: int = 128,
) -> np.ndarray:
    """Color outward-facing triangles emerald green and inverted/back-facing triangles crimson."""
    canvas = np.full((grid_size, grid_size, 3), 18, dtype=np.uint8)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return canvas

    center = 0.5 * (np.min(v, axis=0) + np.max(v, axis=0))
    rad = max(float(np.max(np.linalg.norm(v - center[None, :], axis=1))), 1e-5) * 1.08

    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    fwd = np.array(
        [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)],
        dtype=np.float64,
    )
    right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(fwd, right)

    rel = v - center[None, :]
    px = ((rel @ right) / (2.0 * rad) + 0.5) * float(grid_size - 1)
    py = (0.5 - (rel @ up) / (2.0 * rad)) * float(grid_size - 1)
    pz = (rel @ fwd) / (2.0 * rad) + 0.5

    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    ndotv = fn_unit @ fwd  # > 0 means outward CCW facing camera

    zbuf = np.full((grid_size, grid_size), -1e9, dtype=np.float64)
    tx, ty, tz = px[f], py[f], pz[f]

    # Rasterize front-facing (ndotv > 0) and back-facing (ndotv < 0) with signed Z-buffer
    for fi in range(len(f)):
        x0, x1, x2 = float(tx[fi, 0]), float(tx[fi, 1]), float(tx[fi, 2])
        y0, y1, y2 = float(ty[fi, 0]), float(ty[fi, 1]), float(ty[fi, 2])
        min_x = max(0, math.floor(min(x0, x1, x2)))
        max_x = min(grid_size - 1, math.ceil(max(x0, x1, x2)))
        min_y = max(0, math.floor(min(y0, y1, y2)))
        max_y = min(grid_size - 1, math.ceil(max(y0, y1, y2)))
        if max_x < min_x or max_y < min_y:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-9:
            continue
        gx, gy = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float64),
            np.arange(min_y, max_y + 1, dtype=np.float64),
        )
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        zi = w0 * float(tz[fi, 0]) + w1 * float(tz[fi, 1]) + w2 * float(tz[fi, 2])
        patch_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        closer = inside & (zi > patch_z)
        if np.any(closer):
            patch_z[closer] = zi[closer]
            lum = 0.45 + 0.55 * min(1.0, abs(float(ndotv[fi])))
            if float(ndotv[fi]) >= 0.0:
                col = np.array([int(34 * lum), int(215 * lum), int(125 * lum)], dtype=np.uint8)
            else:
                col = np.array([int(240 * lum), int(55 * lum), int(65 * lum)], dtype=np.uint8)
            patch_c = canvas[min_y : max_y + 1, min_x : max_x + 1]
            patch_c[closer] = col
    return canvas


def _cutaway_slice_rgb(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    slice_t: float = 0.50,
    grid_size: int = 128,
) -> np.ndarray:
    """Render mid-plane cross-section highlighting solid wall (cyan) & interior cavities (amber)."""
    slices, _, _ = extract_exact_mesh_slice_stack(
        vertices,
        faces,
        axis="Y",
        num_slices=1,
        grid_size=grid_size,
        t_range=(slice_t, slice_t),
    )
    m = slices[0]
    h, w = m.shape
    # Flood-fill exterior background to isolate enclosed interior cavities
    ext = np.zeros((h, w), dtype=bool)
    queue: list[tuple[int, int]] = []
    for x in range(w):
        if not m[0, x]:
            ext[0, x] = True
            queue.append((0, x))
        if not m[h - 1, x] and not ext[h - 1, x]:
            ext[h - 1, x] = True
            queue.append((h - 1, x))
    for y in range(h):
        if not m[y, 0] and not ext[y, 0]:
            ext[y, 0] = True
            queue.append((y, 0))
        if not m[y, w - 1] and not ext[y, w - 1]:
            ext[y, w - 1] = True
            queue.append((y, w - 1))
    head = 0
    while head < len(queue):
        cy, cx = queue[head]
        head += 1
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not m[ny, nx] and not ext[ny, nx]:
                ext[ny, nx] = True
                queue.append((ny, nx))
    cavity = (~m) & (~ext)

    canvas = np.full((h, w, 3), 18, dtype=np.uint8)
    canvas[m] = np.array([56, 189, 248], dtype=np.uint8)  # cyan solid wall
    canvas[cavity] = np.array([245, 158, 11], dtype=np.uint8)  # amber interior cavity
    return canvas


def render_wgp_calib_inspection_html(
    report: WgpCalibSuiteReport,
    specs: dict[str, WgpCalibSpec],
    compiled_assets: dict[str, CompiledWgpAsset],
) -> str:
    """Render a zero-CDN interactive engineering inspection HTML report for ``WGP-Calib-v1``."""
    cards: list[str] = []
    for item in report.results:
        spec = specs[item.calib_id]
        asset = compiled_assets[item.calib_id]
        iso_uri = _png_data_uri(
            _shaded_tile_rgb(
                asset.merged_vertices, asset.merged_faces, azimuth_deg=35.0, elevation_deg=26.0
            )
        )
        front_uri = _png_data_uri(
            _shaded_tile_rgb(
                asset.merged_vertices, asset.merged_faces, azimuth_deg=0.0, elevation_deg=0.0
            )
        )
        norm_uri = _png_data_uri(
            _normal_orientation_diagnostic_rgb(asset.merged_vertices, asset.merged_faces)
        )
        slice_uri = _png_data_uri(
            _cutaway_slice_rgb(
                asset.merged_vertices, asset.merged_faces, slice_t=spec.cavity_slice_t
            )
        )

        badge_col = "#10b981" if item.passed else "#ef4444"
        badge_txt = "PASS" if item.passed else "FAIL"
        an = item.analytic_oracle
        cpp_parts = item.cpp_diff_oracle.get("checked_parts", [])
        cpp_str = (
            ", ".join(
                f"{p['part_id']}: CD={p['chamfer_mm']:.2f}mm (χ={p['cpp_euler_chi']})"
                for p in cpp_parts
            )
            if cpp_parts
            else "n/a"
        )
        glb = item.glb_oracle
        vol_err = an.get("total_volume_err_pct")
        vol_err_s = f"{vol_err:.3f}%" if vol_err is not None else "n/a"
        fail_html = (
            "<div class='fail-box'>"
            + "<br/>".join(html.escape(f) for f in item.failures)
            + "</div>"
            if item.failures
            else ""
        )
        cards.append(
            "<section class='card'>"
            f"<div class='card-hdr'><h2><code>{html.escape(item.calib_id)}</code> &mdash; "
            f"{html.escape(item.title)}</h2>"
            f"<span class='badge' style='background:{badge_col}'>{badge_txt}</span></div>"
            "<div class='grid4'>"
            f"<figure><img src='{iso_uri}' alt='iso'/><figcaption>3/4 Iso Shaded</figcaption></figure>"
            f"<figure><img src='{front_uri}' alt='front'/><figcaption>Front Ortho</figcaption></figure>"
            f"<figure><img src='{norm_uri}' alt='normals'/><figcaption>Normals (Green=Out / Red=Inv)</figcaption></figure>"
            f"<figure><img src='{slice_uri}' alt='slice'/><figcaption>Cutaway Y={spec.cavity_slice_t:.2f} (Amber=Cavity)</figcaption></figure>"
            "</div>"
            "<div class='meta'>"
            f"<span><b>Volume:</b> {an['total_signed_volume_m3']:.6e} m&sup3; (err {vol_err_s})</span>"
            f"<span><b>Euler &chi;:</b> {an['total_euler_chi']}</span>"
            f"<span><b>Non-Manifold Edges:</b> {an['non_manifold_edges']}</span>"
            f"<span><b>GLB ({html.escape(str(glb.get('validator', 'none')))}):</b> "
            f"{glb.get('glb_bytes', 0)} B (drift {glb.get('max_vertex_drift_m', 0.0):.1e} m)</span>"
            f"<span><b>C++20 Diff:</b> {html.escape(cpp_str)}</span>"
            f"<span><b>Param Sweeps:</b> {len(item.param_sweep_oracle)}</span>"
            "</div>"
            f"{fail_html}"
            "</section>"
        )

    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'/>"
        "<title>WGP-Calib-v1 Engineering Inspection Dashboard</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;background:#0b1120;color:#e2e8f0;margin:0;padding:24px}"
        "h1{margin:0 0 8px}code{color:#7dd3fc}"
        ".summary{background:#111827;border:1px solid #1e293b;border-radius:10px;padding:14px 18px;margin-bottom:20px;display:flex;gap:24px;flex-wrap:wrap}"
        ".card{background:#111827;border:1px solid #1e293b;border-radius:10px;padding:16px;margin-bottom:18px}"
        ".card-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}"
        ".card-hdr h2{margin:0;font-size:16px}.badge{padding:4px 10px;border-radius:6px;font-weight:700;font-size:12px;color:#0b1120}"
        ".grid4{display:grid;grid-template-columns:repeat(4,minmax(120px,180px));gap:12px}"
        "figure{margin:0;text-align:center}img{width:100%;border-radius:6px;border:1px solid #334155;image-rendering:pixelated}"
        "figcaption{font-size:11px;color:#94a3b8;margin-top:4px}"
        ".meta{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:#cbd5e1;margin-top:12px;border-top:1px solid #1e293b;padding-top:10px}"
        ".fail-box{margin-top:10px;padding:10px;background:#450a0a;border:1px solid #ef4444;border-radius:6px;color:#fecaca;font-size:12px}"
        "</style></head><body>"
        "<h1>WGP-Calib-v1 &mdash; Four-Oracle WGP&rarr;3D Verification Dashboard</h1>"
        "<div class='summary'>"
        f"<span><b>Passed:</b> {report.passed_count}/{report.model_count}</span>"
        f"<span><b>@aether C++20 Differential Oracle:</b> {'ENABLED' if report.cpp_oracle_enabled else 'OFFLINE'}</span>"
        f"<span><b>Elapsed:</b> {report.elapsed_ms:.1f} ms</span>"
        "</div>" + "\n".join(cards) + "</body></html>\n"
    )


def render_wgp_calib_inspection_markdown(
    report: WgpCalibSuiteReport,
    specs: dict[str, WgpCalibSpec],
    compiled_by_id: dict[str, CompiledWgpAsset],
    *,
    output_dir: Path,
) -> str:
    """Render an Antigravity-native Markdown four-oracle dashboard with PNG previews."""
    prev_dir = output_dir / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# WGP-Calib-v1 — Four-Oracle WGP→3D Verification Dashboard",
        "",
        f"- **Passed**: `{report.passed_count}/{report.model_count}` "
        f"(`{'ALL PASSED' if report.all_passed else 'FAIL'}`)",
        f"- **@aether C++20 Differential Oracle**: `{'ENABLED' if report.cpp_oracle_enabled else 'OFFLINE'}`",
        f"- **Elapsed**: `{report.elapsed_ms:.1f} ms`",
        "",
        "| Calib ID | Title | Volume (m³) | Euler χ | Non-Manifold | GLB Drift | Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for item in report.results:
        an = item.analytic_oracle
        glb = item.glb_oracle
        lines.append(
            f"| `{item.calib_id}` | {item.title} | `{an['total_signed_volume_m3']:.3e}` | "
            f"`{an['total_euler_chi']}` | `{an['non_manifold_edges']}` | "
            f"`{glb.get('max_vertex_drift_m', 0.0):.1e} m` | `{'PASS' if item.passed else 'FAIL'}` |"
        )
    lines.append("")
    for item in report.results:
        spec = specs[item.calib_id]
        comp = compiled_by_id[item.calib_id]
        v = comp.merged_vertices
        f = comp.merged_faces
        iso_p = prev_dir / f"{item.calib_id}_iso.png"
        front_p = prev_dir / f"{item.calib_id}_front.png"
        norm_p = prev_dir / f"{item.calib_id}_normals.png"
        slice_p = prev_dir / f"{item.calib_id}_cutaway.png"
        iso_p.write_bytes(
            encode_png_stdlib(_shaded_tile_rgb(v, f, azimuth_deg=35.0, elevation_deg=26.0))
        )
        front_p.write_bytes(
            encode_png_stdlib(_shaded_tile_rgb(v, f, azimuth_deg=0.0, elevation_deg=0.0))
        )
        norm_p.write_bytes(encode_png_stdlib(_normal_orientation_diagnostic_rgb(v, f)))
        slice_p.write_bytes(
            encode_png_stdlib(_cutaway_slice_rgb(v, f, slice_t=spec.cavity_slice_t))
        )
        lines.extend(
            [
                f"## `{item.calib_id}` — {item.title} (`{'PASS' if item.passed else 'FAIL'}`)",
                "",
                "| 3/4 Iso | Front | Normals | Cutaway |",
                "| :---: | :---: | :---: | :---: |",
                f"| ![iso](previews/{iso_p.name}) | ![front](previews/{front_p.name}) | "
                f"![normals](previews/{norm_p.name}) | ![cutaway](previews/{slice_p.name}) |",
                "",
            ]
        )
    return "\n".join(lines) + "\n"
