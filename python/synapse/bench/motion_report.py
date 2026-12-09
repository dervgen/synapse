"""Self-contained HTML dashboard (SVG radar + trend sparklines) & Traceboard export for MotionBench-v1."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

from synapse.bench.motion_bench import BaselineComparisonResult, MotionBenchScorecard


def _pillar_scores_for_radar(scorecard: MotionBenchScorecard) -> list[tuple[str, float | None]]:
    """Derive 5 normalized 0..100 pillar axes for the SVG radar chart (``None`` when unmeasured)."""
    m = scorecard.aggregate_metrics

    def _low(k: str, ideal: float, ceil: float) -> float | None:
        if k not in m:
            return None
        v = float(m[k])
        if v <= ideal:
            return 100.0
        if v >= ceil:
            return 0.0
        return 100.0 * (ceil - v) / max(ceil - ideal, 1e-8)

    def _high(k: str, floor: float, ideal: float) -> float | None:
        if k not in m:
            return None
        v = float(m[k])
        if v >= ideal:
            return 100.0
        if v <= floor:
            return 0.0
        return 100.0 * (v - floor) / max(ideal - floor, 1e-8)

    def _mean_opt(vals: list[float | None]) -> float | None:
        present = [v for v in vals if v is not None]
        if not present:
            return None
        return round(sum(present) / len(present), 1)

    acc_3d = _mean_opt(
        [
            _low("pa_mpjpe_mm", 30.0, 110.0),
            _low("mpjpe_pelvis_rigid_mm", 40.0, 140.0),
            _low("wa_mpjpe_mm", 45.0, 220.0),
            _low("local_joint_geodesic_err_deg", 6.0, 35.0),
        ]
    )
    dynamics = _mean_opt(
        [
            _low("foot_sliding_cm", 0.15, 1.5),
            _high("gait_ankle_z_corr", 0.65, 0.99),
        ]
    )
    reproj = _mean_opt(
        [
            _high("reprojection_pck_05", 0.65, 0.95),
            _high("silhouette_iou_mean", 0.60, 0.92),
        ]
    )
    retarget = _mean_opt(
        [
            _high("retarget_facing_cos", 0.60, 0.99),
            _low("max_bone_length_drift_mm", 0.01, 1.5),
        ]
    )
    stability = _mean_opt(
        [
            _low("rms_jerk_mps3", 100.0, 600.0),
            _high("swing_lift_preservation", 0.55, 0.95),
        ]
    )
    ssae_semantic = _high("ssae_score", 0.0, 100.0)
    return [
        ("3D Accuracy", acc_3d),
        ("Dynamics/Gait", dynamics),
        ("Reprojection", reproj),
        ("Retarget/Rig", retarget),
        ("Stability", stability),
        ("Semantic (SSAE)", ssae_semantic),
    ]


def _render_radar_svg(axes: list[tuple[str, float | None]], size: int = 280) -> str:
    cx = cy = size / 2.0
    radius = size * 0.34
    n = len(axes)

    def _pt(idx: int, frac: float) -> tuple[float, float]:
        ang = -math.pi / 2.0 + 2.0 * math.pi * idx / n
        return cx + radius * frac * math.cos(ang), cy + radius * frac * math.sin(ang)

    rings = []
    for lvl in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{_pt(i, lvl)[0]:.1f},{_pt(i, lvl)[1]:.1f}" for i in range(n))
        rings.append(f'<polygon points="{pts}" fill="none" stroke="#334155" stroke-width="1"/>')

    spokes = []
    labels = []
    for i, (name, val) in enumerate(axes):
        px, py = _pt(i, 1.0)
        spokes.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{px:.1f}" y2="{py:.1f}" '
            'stroke="#334155" stroke-width="1"/>'
        )
        lx, ly = _pt(i, 1.24)
        val_txt = f"{val:.0f}" if val is not None else "N/A"
        fill_col = "#cbd5e1" if val is not None else "#64748b"
        labels.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" fill="{fill_col}" '
            f'font-size="11">{html.escape(name)} ({val_txt})</text>'
        )

    poly_pts = " ".join(
        f"{_pt(i, max(0.0, min(1.0, (val if val is not None else 0.0) / 100.0)))[0]:.1f},"
        f"{_pt(i, max(0.0, min(1.0, (val if val is not None else 0.0) / 100.0)))[1]:.1f}"
        for i, (_, val) in enumerate(axes)
    )
    data_poly = (
        f'<polygon points="{poly_pts}" fill="rgba(56,189,248,0.28)" '
        'stroke="#38bdf8" stroke-width="2"/>'
    )
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        'xmlns="http://www.w3.org/2000/svg">'
        + "".join(rings + spokes)
        + data_poly
        + "".join(labels)
        + "</svg>"
    )


def _render_trend_svg(history: list[dict[str, Any]], width: int = 440, height: int = 160) -> str:
    if not history:
        return '<div class="muted">No historical runs loaded yet.</div>'
    pts_score: list[tuple[str, float]] = []
    for item in history[-20:]:
        lbl = str(item.get("git_sha", item.get("timestamp_utc", "")))[:8]
        agg = item.get("aggregate_metrics") or {}
        if "composite_score" in agg:
            pts_score.append((lbl, float(agg["composite_score"])))
    if not pts_score:
        return '<div class="muted">No composite_score history available.</div>'

    pad_l, pad_r, pad_t, pad_b = 38.0, 16.0, 16.0, 26.0
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    n = len(pts_score)
    coords = []
    dots = []
    for i, (lbl, val) in enumerate(pts_score):
        x = pad_l + (pw * i / max(n - 1, 1)) if n > 1 else pad_l + pw * 0.5
        y = pad_t + ph * (1.0 - max(0.0, min(100.0, val)) / 100.0)
        coords.append(f"{x:.1f},{y:.1f}")
        dots.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#34d399">'
            f"<title>{html.escape(lbl)}: {val:.1f}</title></circle>"
        )
    poly = (
        f'<polyline points="{" ".join(coords)}" fill="none" stroke="#34d399" stroke-width="2"/>'
        if len(coords) >= 2
        else ""
    )
    grid = (
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{width - pad_r}" y2="{pad_t}" stroke="#334155"/>'
        f'<line x1="{pad_l}" y1="{pad_t + ph * 0.5}" x2="{width - pad_r}" y2="{pad_t + ph * 0.5}" '
        'stroke="#334155" stroke-dasharray="3,3"/>'
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{width - pad_r}" y2="{pad_t + ph}" stroke="#475569"/>'
        f'<text x="6" y="{pad_t + 4}" fill="#94a3b8" font-size="10">100</text>'
        f'<text x="12" y="{pad_t + ph * 0.5 + 4}" fill="#94a3b8" font-size="10">50</text>'
        f'<text x="18" y="{pad_t + ph + 4}" fill="#94a3b8" font-size="10">0</text>'
    )
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'xmlns="http://www.w3.org/2000/svg">' + grid + poly + "".join(dots) + "</svg>"
    )


def render_motion_bench_html(
    scorecard: MotionBenchScorecard,
    *,
    comparison: BaselineComparisonResult | None = None,
    history: list[dict[str, Any]] | None = None,
    extra_scorecards: list[MotionBenchScorecard] | None = None,
) -> str:
    """Render a self-contained HTML engineering scorecard with SVG radar & trend charts."""
    overall_pass = comparison.passed if comparison is not None else scorecard.passed
    badge_cls = "pass" if overall_pass else "fail"
    badge_txt = "PASS" if overall_pass else "FAIL"
    comp_score = scorecard.aggregate_metrics.get("composite_score", 0.0)

    radar_svg = _render_radar_svg(_pillar_scores_for_radar(scorecard))
    hist_list = list(history or [])
    hist_list.append(scorecard.to_dict())
    trend_svg = _render_trend_svg(hist_list)

    # Delta vs baseline rows
    delta_rows = ""
    if comparison is not None and comparison.items:
        for it in comparison.items:
            cls = (
                "ok"
                if it.status == "improved"
                else ("err" if it.status == "regressed" else "muted")
            )
            sign = "+" if it.delta > 0 else ""
            delta_rows += (
                f"<tr><td>{html.escape(it.metric)}</td>"
                f"<td>{it.baseline:.4f}</td>"
                f"<td>{it.current:.4f}</td>"
                f'<td class="{cls}">{sign}{it.delta:.4f}</td>'
                f'<td class="{cls}">{html.escape(it.status.upper())}</td></tr>'
            )

    # Multi-backend leaderboard table
    lb_section = ""
    all_cards = [scorecard, *(extra_scorecards or [])]
    if len(all_cards) > 1:
        lb_rows = ""
        for sc in sorted(
            all_cards,
            key=lambda c: float(c.aggregate_metrics.get("composite_score", 0.0)),
            reverse=True,
        ):
            m = sc.aggregate_metrics
            lb_rows += (
                f"<tr><td><strong>{html.escape(sc.backend)}</strong></td>"
                f"<td>{html.escape(sc.renderer)}</td>"
                f"<td>{m.get('composite_score', 0.0):.2f}</td>"
                f"<td>{m.get('pa_mpjpe_mm', float('nan')):.2f}</td>"
                f"<td>{m.get('mpjpe_pelvis_rigid_mm', float('nan')):.2f}</td>"
                f"<td>{m.get('foot_sliding_cm', 0.0):.3f}</td>"
                f"<td>{'PASS' if sc.passed else 'FAIL'}</td></tr>"
            )
        lb_section = (
            "<h2>Multi-Backend Algorithm Leaderboard</h2>"
            "<table><thead><tr><th>Backend</th><th>Renderer</th><th>Composite</th>"
            "<th>PA-MPJPE (mm)</th><th>MPJPE Rigid (mm)</th><th>Foot Slide (cm/s)</th>"
            f"<th>Gate</th></tr></thead><tbody>{lb_rows}</tbody></table>"
        )

    # Per-clip outcome rows
    clip_rows = ""
    for out in scorecard.outcomes:
        r = out.report
        st_cls = "ok" if (not out.hard_violations and out.usd_glb_contract_pass) else "err"
        st_txt = "PASS" if st_cls == "ok" else "FAIL"
        pa_txt = f"{r.pa_mpjpe_mm:.2f}" if r.pa_mpjpe_mm is not None else "—"
        mp_txt = f"{r.mpjpe_pelvis_rigid_mm:.2f}" if r.mpjpe_pelvis_rigid_mm is not None else "—"
        wa_txt = f"{r.wa_mpjpe_mm:.2f}" if r.wa_mpjpe_mm is not None else "—"
        so3_txt = (
            f"{r.local_joint_geodesic_err_deg:.2f}°"
            if r.local_joint_geodesic_err_deg is not None
            else (
                f"{r.joint_geodesic_err_deg:.2f}°" if r.joint_geodesic_err_deg is not None else "—"
            )
        )
        gait_txt = f"{r.gait_ankle_z_corr:.4f}" if r.gait_ankle_z_corr is not None else "—"
        ssae_txt = f"{r.ssae_score:.1f}" if r.ssae_score is not None else "N/A"
        sc_txt = f"{r.composite_score:.1f}" if r.composite_score is not None else "—"
        viol_txt = html.escape("; ".join(out.hard_violations)) if out.hard_violations else "—"
        clip_rows += (
            f"<tr><td>{html.escape(out.clip_id)}</td><td>{html.escape(out.clip_name)}</td>"
            f"<td>{html.escape(out.tier)}</td><td>{pa_txt}</td><td>{mp_txt}</td>"
            f"<td>{wa_txt}</td><td>{so3_txt}</td>"
            f"<td>{gait_txt}</td><td>{r.foot_sliding_cm:.3f}</td><td>{ssae_txt}</td>"
            f"<td>{sc_txt}</td>"
            f'<td class="{st_cls}">{st_txt}</td><td class="err">{viol_txt}</td></tr>'
        )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>MotionBench-v1 Report ({html.escape(scorecard.backend)} / {html.escape(scorecard.git_sha)})</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;margin:24px;}}
h1,h2{{color:#f8fafc;}}
.badge{{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:700;font-size:13px;}}
.pass{{background:#065f46;color:#a7f3d0;}} .fail{{background:#7f1d1d;color:#fecaca;}}
.grid{{display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start;margin:16px 0;}}
.card{{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:16px;}}
table{{border-collapse:collapse;width:100%;margin-top:12px;background:#1e293b;}}
th,td{{border:1px solid #334155;padding:8px 10px;text-align:left;font-size:13px;}}
th{{background:#0f172a;color:#94a3b8;}}
.ok{{color:#34d399;font-weight:600;}} .err{{color:#f87171;font-weight:600;}} .muted{{color:#94a3b8;}}
</style></head><body>
<h1>MotionBench-v1 Scorecard <span class="badge {badge_cls}">{badge_txt}</span></h1>
<p class="muted">Backend: <b>{html.escape(scorecard.backend)}</b> |
Renderer: <b>{html.escape(scorecard.renderer)}</b> |
Suite: <b>{html.escape(scorecard.suite_mode)}</b> |
Commit: <b>{html.escape(scorecard.git_sha)}</b> |
Composite Score: <b>{comp_score:.2f} / 100</b></p>
<div class="grid">
  <div class="card"><h2>5-Pillar Radar</h2>{radar_svg}</div>
  <div class="card"><h2>Composite Score Trend</h2>{trend_svg}</div>
</div>
{lb_section}
{"<h2>Baseline Delta Gate</h2><table><thead><tr><th>Metric</th><th>Baseline</th><th>Current</th><th>Delta</th><th>Status</th></tr></thead><tbody>" + delta_rows + "</tbody></table>" if delta_rows else ""}
<h2>Per-Clip Results ({len(scorecard.outcomes)} clips)</h2>
<table><thead><tr><th>ID</th><th>Scene</th><th>Tier</th><th>PA-MPJPE (mm)</th>
<th>MPJPE Rigid (mm)</th><th>WA-MPJPE (mm)</th><th>Local SO(3)</th><th>Gait Corr</th>
<th>Foot Slide (cm/s)</th><th>SSAE</th><th>Score</th><th>Status</th><th>Violations</th></tr></thead>
<tbody>{clip_rows}</tbody></table>
</body></html>
"""


def export_motion_scorecard_to_traceboard(
    scorecard: MotionBenchScorecard,
    *,
    log_dir: str | Path,
    run_name: str = "motion-bench",
) -> bool:
    """Export MotionBench-v1 scorecard metrics to Traceboard ``.tbevt`` if installed."""
    try:
        from aether_traceboard import FileCollector, Probe
    except ImportError:
        return False

    try:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        probe = Probe()
        collector = FileCollector(log_path)
        probe.add_collector(collector)
        probe.activate()
        probe.begin_run(
            f"{run_name}-{scorecard.backend}-{scorecard.git_sha}",
            engine="motion-bench-v1",
        )
        for k, v in scorecard.aggregate_metrics.items():
            probe.log_scalar(f"motion_bench/summary/{k}", float(v))
        for tier_k, tier_v in scorecard.tier_scores.items():
            probe.log_scalar(f"motion_bench/tier/{tier_k}", float(tier_v))
        for out in scorecard.outcomes:
            d = out.report.to_dict()
            for mk in (
                "pa_mpjpe_mm",
                "mpjpe_pelvis_rigid_mm",
                "foot_sliding_cm",
                "composite_score",
            ):
                mv = d.get(mk)
                if isinstance(mv, (int, float)):
                    probe.log_scalar(f"motion_bench/clip/{out.clip_id}/{mk}", float(mv))
        probe.end_run()
        return True
    except Exception:
        return False


__all__ = [
    "export_motion_scorecard_to_traceboard",
    "render_motion_bench_html",
]
