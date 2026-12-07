# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Self-contained HTML dashboard & Traceboard .tbevt exporter for FaceTexBench-v1 (PR-FT13)."""

from __future__ import annotations

import base64
import contextlib
import html
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench.face_tex_bench import FaceTexBenchScorecard
from synapse.recon._human_glb_io import _write_png_stdlib
from synapse.style.aces_color import linear_to_srgb


def _array_to_png_data_uri(img: np.ndarray, *, max_size: int = 128, is_normal: bool = False) -> str:
    """Encode a 2-D/3-D float array into a base64 PNG data URI with zero external deps."""
    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape[:2]
    step = max(1, max(h, w) // max_size)
    sub = arr[::step, ::step]
    if is_normal and sub.ndim == 3:
        rgb_f = np.clip(sub * 0.5 + 0.5, 0.0, 1.0)
    elif sub.ndim == 2:
        g = np.clip(sub, 0.0, 1.0)
        rgb_f = np.repeat(g[..., None], 3, axis=-1)
    else:
        rgb_f = np.clip(linear_to_srgb(np.clip(sub[..., :3], 0.0, 1.0)), 0.0, 1.0)
    u8 = np.clip(np.round(rgb_f * 255.0), 0.0, 255.0).astype(np.uint8)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        _write_png_stdlib(tmp_p, u8)
        b64 = base64.b64encode(tmp_p.read_bytes()).decode("ascii")
    finally:
        tmp_p.unlink(missing_ok=True)
    return f"data:image/png;base64,{b64}"


def _build_radar_svg(pillars: dict[str, float]) -> str:
    """Generate a 5-pillar inline SVG radar chart (0..100)."""
    labels = [
        ("photometric_id", "Photometric & ID"),
        ("delighting_relight", "Delighting & Relight"),
        ("physical_microdetail", "Physical & Micro-Detail"),
        ("uv_seam_wrinkles", "UV Seam & Wrinkles"),
        ("engine_readiness", "Engine Readiness"),
    ]
    cx, cy, r_max = 170.0, 150.0, 105.0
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

    data_pts: list[str] = []
    axis_elems: list[str] = []
    for i, (key, label) in enumerate(labels):
        ang = -math.pi / 2.0 + 2.0 * math.pi * i / n
        val = float(np.clip(pillars.get(key, 0.0), 0.0, 100.0)) / 100.0
        px = cx + r_max * val * math.cos(ang)
        py = cy + r_max * val * math.sin(ang)
        data_pts.append(f"{px:.1f},{py:.1f}")
        ax = cx + r_max * math.cos(ang)
        ay = cy + r_max * math.sin(ang)
        lx = cx + (r_max + 22.0) * math.cos(ang)
        ly = cy + (r_max + 18.0) * math.sin(ang)
        axis_elems.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="#475569"/>'
        )
        axis_elems.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#e2e8f0" font-size="11" text-anchor="middle">'
            f"{html.escape(label)} ({pillars.get(key, 0.0):.0f})</text>"
        )

    return (
        '<svg viewBox="0 0 340 310" width="340" height="310" xmlns="http://www.w3.org/2000/svg">'
        + "".join(grid_polys)
        + "".join(axis_elems)
        + f'<polygon points="{" ".join(data_pts)}" fill="rgba(56,189,248,0.28)" stroke="#38bdf8" stroke-width="2"/>'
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

    # 10+1 channel UV texture preview matrix from first outcome that holds a FacialPBRPack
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

    # Recipe comparison rows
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


def export_face_tex_scorecard_to_traceboard(
    scorecard: FaceTexBenchScorecard,
    log_dir: str | Path,
    *,
    step: int = 0,
) -> bool:
    """Export FaceTexBench-v1 scalar metrics to aether-traceboard ``.tbevt`` if installed."""
    try:
        from aether_traceboard import FileCollector, Probe
    except ImportError:
        return False

    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = Probe()
    collector = FileCollector(out_dir)
    run_opened = False
    had_error = False
    try:
        probe.add_collector(collector)
        probe.activate()
        probe.begin_run(
            f"face_tex_bench_{scorecard.recipe}",
            engine="synapse-face-tex-bench",
            suite_mode=scorecard.suite_mode,
        )
        run_opened = True
        for k, v in scorecard.aggregate_metrics.items():
            fv = float(v)
            if math.isfinite(fv):
                probe.log_scalar(f"face_tex_bench/{scorecard.recipe}/{k}", fv, step=step)
        for pk, pv in scorecard.pillar_scores.items():
            fpv = float(pv)
            if math.isfinite(fpv):
                probe.log_scalar(f"face_tex_bench/pillar/{pk}", fpv, step=step)
        return True
    except Exception:
        had_error = True
        return False
    finally:
        if run_opened:
            with contextlib.suppress(Exception):
                probe.end_run("failed" if had_error else "finished")
        else:
            with contextlib.suppress(Exception):
                collector.on_run_close()
