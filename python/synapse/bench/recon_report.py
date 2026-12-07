"""Self-contained HTML ablation dashboard (SVG radar + heatmap + trend) & Traceboard export (PR-RB11)."""

from __future__ import annotations

import contextlib
import html
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from synapse.bench.recon_bench import ReconBaselineComparisonResult, ReconBenchScorecard

_B64_RE = re.compile(r"^[A-Za-z0-9+/=\s]*$")

_PILLAR_ORDER: tuple[str, ...] = (
    "3D Geometry",
    "Multi-View Fidelity",
    "Topology & Mesh Health",
    "Anatomy & Detail",
    "Visual-JEV & Readiness",
)


_RADAR_PALETTE: tuple[tuple[str, str], ...] = (
    ("#38bdf8", "rgba(56,189,248,0.22)"),
    ("#a78bfa", "rgba(167,139,250,0.20)"),
    ("#34d399", "rgba(52,211,153,0.18)"),
    ("#fbbf24", "rgba(251,191,36,0.18)"),
    ("#f87171", "rgba(248,113,113,0.18)"),
    ("#f472b6", "rgba(244,114,182,0.18)"),
)


def _render_radar_svg(
    pillars: dict[str, float | None],
    size: int = 300,
    *,
    overlays: Sequence[tuple[str, dict[str, float | None]]] | None = None,
) -> str:
    axes = [(name, pillars.get(name)) for name in _PILLAR_ORDER]
    cx = cy = size / 2.0
    radius = size * 0.31
    n = len(axes)

    def _pt(idx: int, frac: float) -> tuple[float, float]:
        ang = -math.pi / 2.0 + 2.0 * math.pi * idx / n
        return cx + radius * frac * math.cos(ang), cy + radius * frac * math.sin(ang)

    rings = [
        f'<polygon points="{" ".join(f"{_pt(i, lvl)[0]:.1f},{_pt(i, lvl)[1]:.1f}" for i in range(n))}" '
        'fill="none" stroke="#334155" stroke-width="1"/>'
        for lvl in (0.25, 0.5, 0.75, 1.0)
    ]
    spokes: list[str] = []
    labels: list[str] = []
    for i, (name, val) in enumerate(axes):
        px, py = _pt(i, 1.0)
        spokes.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{px:.1f}" y2="{py:.1f}" '
            'stroke="#334155" stroke-width="1"/>'
        )
        lx, ly = _pt(i, 1.26)
        val_txt = f"{val:.0f}" if val is not None else "N/A"
        col = "#cbd5e1" if val is not None else "#64748b"
        labels.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" fill="{col}" '
            f'font-size="10.5">{html.escape(name)} ({val_txt})</text>'
        )

    series = list(overlays) if overlays else [("primary", pillars)]
    polys: list[str] = []
    legend_items: list[str] = []
    for si, (label, pdict) in enumerate(series[: len(_RADAR_PALETTE)]):
        stroke, fill = _RADAR_PALETTE[si]
        poly_pts = " ".join(
            f"{_pt(i, max(0.0, min(1.0, (pdict.get(name) or 0.0) / 100.0)))[0]:.1f},"
            f"{_pt(i, max(0.0, min(1.0, (pdict.get(name) or 0.0) / 100.0)))[1]:.1f}"
            for i, (name, _) in enumerate(axes)
        )
        polys.append(
            f'<polygon points="{poly_pts}" fill="{fill}" stroke="{stroke}" stroke-width="2">'
            f"<title>{html.escape(label)}</title></polygon>"
        )
        if len(series) > 1:
            legend_items.append(
                f'<span style="display:inline-flex;align-items:center;gap:4px;margin-right:10px;font-size:11px;">'
                f'<i style="width:10px;height:10px;background:{stroke};display:inline-block;border-radius:2px;"></i>'
                f"{html.escape(label)}</span>"
            )

    legend_html = (
        f'<div style="margin-top:6px;display:flex;flex-wrap:wrap;">{"".join(legend_items)}</div>'
        if legend_items
        else ""
    )
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        'xmlns="http://www.w3.org/2000/svg">'
        + "".join(rings + spokes)
        + "".join(polys)
        + "".join(labels)
        + "</svg>"
        + legend_html
    )


def _render_trend_svg(
    history: Sequence[dict[str, Any]], width: int = 440, height: int = 150
) -> str:
    pts: list[tuple[str, float]] = []
    for item in list(history)[-20:]:
        lbl = str(item.get("git_sha", item.get("timestamp_utc", "")))[:8]
        agg = item.get("aggregate_metrics") or {}
        if "composite_score" in agg:
            pts.append((lbl, float(agg["composite_score"])))
    if not pts:
        return '<div class="muted">No historical ReconBench runs loaded yet.</div>'

    pad_l, pad_r, pad_t, pad_b = 36.0, 14.0, 14.0, 24.0
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    n = len(pts)
    coords: list[str] = []
    dots: list[str] = []
    for i, (lbl, val) in enumerate(pts):
        x = pad_l + (pw * i / max(n - 1, 1)) if n > 1 else pad_l + pw * 0.5
        y = pad_t + ph * (1.0 - max(0.0, min(100.0, val)) / 100.0)
        coords.append(f"{x:.1f},{y:.1f}")
        dots.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#38bdf8">'
            f"<title>{html.escape(lbl)}: {val:.1f}</title></circle>"
        )
    poly = f'<polyline points="{" ".join(coords)}" fill="none" stroke="#38bdf8" stroke-width="2"/>'
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'xmlns="http://www.w3.org/2000/svg">'
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#0f172a" stroke="#334155"/>'
        f"{poly}{''.join(dots)}</svg>"
    )


def _render_ablation_table(scorecards: Sequence[ReconBenchScorecard]) -> str:
    # Group raw_baseline composite scores by model_id for delta badges
    raw_by_model: dict[str, float] = {}
    for sc in scorecards:
        if sc.recipe_id == "raw_baseline":
            raw_by_model[sc.model_id] = float(sc.aggregate_metrics.get("composite_score", 0.0))

    rows: list[str] = []
    for sc in scorecards:
        agg = sc.aggregate_metrics
        comp = float(agg.get("composite_score", 0.0))
        base_comp = raw_by_model.get(sc.model_id)
        if base_comp is not None and sc.recipe_id != "raw_baseline":
            diff = comp - base_comp
            cls = "badge-up" if diff >= 0.25 else ("badge-down" if diff <= -0.25 else "badge-flat")
            delta_html = f'<span class="{cls}">{diff:+.2f}</span>'
        else:
            delta_html = '<span class="muted">base</span>'

        def _fmt(k: str, fmt: str = "{:.2f}", _agg: dict[str, float] = agg) -> str:
            v = _agg.get(k)
            return fmt.format(v) if isinstance(v, (int, float)) else "N/A"

        status_badge = (
            '<span class="badge-up">PASS</span>'
            if sc.passed
            else f'<span class="badge-down">FAIL ({len(sc.hard_violations)})</span>'
        )
        rows.append(
            "<tr>"
            f"<td>{html.escape(sc.model_id)}</td>"
            f"<td>{html.escape(sc.recipe_id)}</td>"
            f"<td>{status_badge}</td>"
            f"<td><b>{comp:.2f}</b> {delta_html}</td>"
            f"<td>{_fmt('sim3_chamfer_mm')} / {_fmt('sim3_chamfer_median_mm')} / {_fmt('sim3_chamfer_p90_mm')}</td>"
            f"<td>{_fmt('f_score_1pct', '{:.3f}')}</td>"
            f"<td>{_fmt('volumetric_iou_3d', '{:.3f}')}</td>"
            f"<td>{_fmt('novel_silhouette_iou', '{:.3f}')}</td>"
            f"<td>{_fmt('is_manifold', '{:.2f}')}</td>"
            f"<td>{_fmt('roi_head_hand_foot_chamfer_mm')}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Model</th><th>Recipe</th><th>Gate</th><th>Composite (Δ)</th>"
        "<th>Chamfer Mean / Med / P90 (mm)</th><th>F-Score@1%</th><th>3D Vol IoU</th>"
        "<th>Novel 2D IoU</th><th>Manifold</th><th>Humanoid ROI (mm)</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _render_tier_comparison_table(best_per_model: Sequence[ReconBenchScorecard]) -> str:
    all_tiers = sorted({t for sc in best_per_model for t in sc.tier_scores})
    if not all_tiers:
        return '<div class="muted">No tier scores recorded.</div>'
    hdr = "".join(
        f"<th>{html.escape(sc.model_id)}<br><span class='muted'>{html.escape(sc.recipe_id)}</span></th>"
        for sc in best_per_model
    )
    rows: list[str] = []
    for tier in all_tiers:
        vals = [sc.tier_scores.get(tier) for sc in best_per_model]
        best_v = max((v for v in vals if v is not None), default=None)
        cells = []
        for v in vals:
            if v is None:
                cells.append("<td>N/A</td>")
            elif best_v is not None and abs(v - best_v) < 1e-6 and len(best_per_model) > 1:
                cells.append(f"<td><b>{v:.2f}</b></td>")
            else:
                cells.append(f"<td>{v:.2f}</td>")
        rows.append(f"<tr><td>{html.escape(tier)}</td>{''.join(cells)}</tr>")
    return (
        f"<table><thead><tr><th>Tier</th>{hdr}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _render_thumbnails_section(scorecard: ReconBenchScorecard) -> str:
    cards: list[str] = []
    tiers_seen: list[str] = []
    for out in scorecard.outcomes:
        if out.tier not in tiers_seen:
            tiers_seen.append(out.tier)
        imgs: list[str] = []
        for label, b64 in out.preview_thumbnails_b64.items():
            if not b64 or not _B64_RE.match(b64):
                continue
            imgs.append(
                f'<figure><img src="data:image/png;base64,{b64}" alt="{html.escape(label)}"/>'
                f"<figcaption>{html.escape(label)}</figcaption></figure>"
            )
        if imgs:
            warn_badge = ""
            if out.failure_category:
                warn_badge = (
                    f' <span class="badge-down">{html.escape(out.failure_category)}</span>'
                )
            elif out.alignment_warning:
                warn_badge = ' <span class="badge-down">alignment_warning</span>'
            cards.append(
                f'<div class="thumb-card" data-tier="{html.escape(out.tier)}">'
                f"<h4>{html.escape(out.asset_id)} ({html.escape(out.asset_name)}) "
                f"— {out.report.composite_score:.1f}{warn_badge}</h4>"
                f'<div class="thumb-row">{"".join(imgs)}</div></div>'
            )
    if not cards:
        return '<div class="muted">No preview thumbnails embedded in this run.</div>'
    filter_btns = (
        '<div style="margin-bottom:12px;display:flex;gap:6px;flex-wrap:wrap;">'
        '<button type="button" class="tier-btn" onclick="filterTier(\'all\')">All Tiers</button>'
        + "".join(
            f'<button type="button" class="tier-btn" onclick="filterTier(\'{html.escape(t)}\')">'
            f"{html.escape(t)}</button>"
            for t in sorted(tiers_seen)
        )
        + "</div>"
    )
    return filter_btns + "".join(cards)


def render_recon_bench_html(
    scorecards: Sequence[ReconBenchScorecard],
    comparison: ReconBaselineComparisonResult | None = None,
    *,
    history: Sequence[dict[str, Any]] | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Render a zero-external-dependency HTML ablation dashboard for ReconBench-v1."""
    if not scorecards:
        raise ValueError("render_recon_bench_html requires at least one ReconBenchScorecard.")

    # Select best recipe per distinct model for multi-model radar & Tier comparison
    best_by_model: dict[str, ReconBenchScorecard] = {}
    for sc in scorecards:
        cur = best_by_model.get(sc.model_id)
        if cur is None or sc.aggregate_metrics.get(
            "composite_score", -1.0
        ) > cur.aggregate_metrics.get("composite_score", -1.0):
            best_by_model[sc.model_id] = sc
    best_list = list(best_by_model.values())

    primary = scorecards[0]
    radar_overlays = [
        (f"{sc.model_id} ({sc.recipe_id})", sc.pillar_scores) for sc in best_list
    ]
    radar_svg = _render_radar_svg(primary.pillar_scores, overlays=radar_overlays)
    trend_svg = _render_trend_svg(history or [])
    ablation_tbl = _render_ablation_table(scorecards)
    tier_tbl = _render_tier_comparison_table(best_list)
    thumbs_html = _render_thumbnails_section(primary)

    viols = list(comparison.hard_violations) if comparison else list(primary.hard_violations)
    regs = list(comparison.delta_regressions) if comparison else []
    issues_html = (
        "<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in (viols + regs)) + "</ul>"
        if (viols or regs)
        else '<div class="badge-up">All Hard Gates & Baseline Delta Gates Passed</div>'
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>ReconBench-v1 Report — {html.escape(primary.model_id)} / {html.escape(primary.recipe_id)}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0b1120; color:#e2e8f0; margin:24px; }}
h1, h2, h3, h4 {{ color:#f8fafc; margin-top:0; }}
.grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap:18px; margin-bottom:20px; }}
.card {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:16px; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th, td {{ border-bottom:1px solid #334155; padding:8px 10px; text-align:left; }}
th {{ color:#94a3b8; font-weight:600; }}
.badge-up {{ background:#065f46; color:#a7f3d0; padding:2px 7px; border-radius:999px; font-size:12px; }}
.badge-down {{ background:#7f1d1d; color:#fecaca; padding:2px 7px; border-radius:999px; font-size:12px; }}
.badge-flat {{ background:#334155; color:#cbd5e1; padding:2px 7px; border-radius:999px; font-size:12px; }}
.muted {{ color:#94a3b8; font-size:12px; }}
.thumb-card {{ margin-bottom:14px; }}
.thumb-row {{ display:flex; gap:10px; flex-wrap:wrap; }}
figure {{ margin:0; text-align:center; }}
figure img {{ width:96px; height:96px; border-radius:6px; border:1px solid #334155; }}
figcaption {{ font-size:11px; color:#94a3b8; margin-top:4px; }}
.tier-btn {{ background:#0f172a; color:#cbd5e1; border:1px solid #334155; border-radius:6px; padding:4px 10px; cursor:pointer; font-size:12px; }}
.tier-btn:hover {{ border-color:#38bdf8; color:#f8fafc; }}
</style>
<script>
function filterTier(tier) {{
  document.querySelectorAll('.thumb-card').forEach(function(el) {{
    el.style.display = (tier === 'all' || el.getAttribute('data-tier') === tier) ? '' : 'none';
  }});
}}
</script>
</head>
<body>
<h1>ReconBench-v1 Evaluation &amp; Ablation Dashboard</h1>
<p class="muted">Suite: <b>{html.escape(primary.suite_mode)}</b> · Renderer: <b>{html.escape(primary.renderer)}</b> · Shading: <b>{html.escape(primary.shading_mode)}</b> · Git: <b>{html.escape(primary.git_sha)}</b> · Timestamp: {html.escape(primary.timestamp_utc)}</p>

<div class="grid">
  <div class="card">
    <h3>5-Pillar Radar Overlay (Best Recipe per Model)</h3>
    {radar_svg}
  </div>
  <div class="card">
    <h3>Historical Trend (Composite Score)</h3>
    {trend_svg}
    <h3 style="margin-top:14px;">Gate Verdict</h3>
    {issues_html}
  </div>
  <div class="card">
    <h3>Per-Tier Comparison (Tier A–F)</h3>
    {tier_tbl}
  </div>
</div>

<div class="card" style="margin-bottom:20px;">
  <h2>Model × Pre/Post-Processing Ablation Leaderboard</h2>
  {ablation_tbl}
</div>

<div class="card">
  <h2>Per-Asset Multi-View Comparison Strip</h2>
  {thumbs_html}
</div>
</body>
</html>
"""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
    return doc


def export_recon_scorecard_to_traceboard(
    scorecard: ReconBenchScorecard,
    *,
    log_dir: str | Path,
    run_name: str | None = None,
) -> bool:
    """Export ReconBench-v1 scorecard scalars to Traceboard ``.tbevt`` events (best-effort)."""
    try:
        from aether_traceboard import FileCollector, Probe
    except ImportError:
        return False

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    probe = Probe()
    collector = FileCollector(log_path)
    probe.add_collector(collector)
    probe.activate()
    try:
        probe.begin_run(
            run_name or f"recon-bench-{scorecard.model_id}-{scorecard.recipe_id}",
            engine="recon-bench-v1",
            model_id=scorecard.model_id,
            recipe_id=scorecard.recipe_id,
            suite_mode=scorecard.suite_mode,
        )
        for k, v in scorecard.aggregate_metrics.items():
            probe.log_scalar(f"recon_bench/summary/{k}", float(v), step=0)
        for pk, pv in scorecard.pillar_scores.items():
            if pv is not None:
                slug = pk.lower().replace(" ", "_").replace("&", "and")
                probe.log_scalar(f"recon_bench/pillar/{slug}", float(pv), step=0)
        for idx, out in enumerate(scorecard.outcomes):
            probe.log_scalar(
                f"recon_bench/asset/{out.asset_id}/composite_score",
                float(out.report.composite_score),
                step=idx,
            )
            if out.report.sim3_chamfer_mm is not None:
                probe.log_scalar(
                    f"recon_bench/asset/{out.asset_id}/sim3_chamfer_mm",
                    float(out.report.sim3_chamfer_mm),
                    step=idx,
                )
        return True
    finally:
        with contextlib.suppress(Exception):
            probe.end_run()
            collector.close()


__all__ = [
    "export_recon_scorecard_to_traceboard",
    "render_recon_bench_html",
]
