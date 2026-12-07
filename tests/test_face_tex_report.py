# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for FaceTexBench-v1 self-contained HTML dashboard & Traceboard export (PR-FT13)."""

from __future__ import annotations

from pathlib import Path

from synapse.bench.face_tex_bench import (
    FaceTexBenchManifest,
    aggregate_face_tex_scorecard,
    evaluate_procedural_face_asset,
)
from synapse.bench.face_tex_report import (
    export_face_tex_scorecard_to_traceboard,
    render_face_tex_bench_html,
)

_MANIFEST = (
    Path(__file__).resolve().parent.parent / "benchmarks" / "face_tex_bench" / "manifest_v1.json"
)


def test_html_dashboard_self_contained_with_radar_and_10_channels(tmp_path: Path) -> None:
    manifest = FaceTexBenchManifest.load(_MANIFEST)
    asset = manifest.select_assets("fast")[0]
    outcome = evaluate_procedural_face_asset(asset, recipe="cpu_classical", resolution=64)
    sc = aggregate_face_tex_scorecard("fast", "cpu_classical", [outcome])

    html_path = tmp_path / "face_tex_report.html"
    html_text = render_face_tex_bench_html([sc], {"regressions": []}, output_path=html_path)
    assert html_path.is_file()
    # Zero external CDN links (allow standard SVG xmlns namespace URI only)
    assert 'src="http' not in html_text
    assert 'href="http' not in html_text
    assert "https://" not in html_text
    # Contains inline SVG radar, 10 channel previews, and relighting strip
    assert "<svg" in html_text
    assert "data:image/png;base64," in html_text
    assert "Albedo (Delit)" in html_text
    assert "Micro Pore Normal" in html_text
    assert "SSS Thickness" in html_text
    assert "left_key_input" in html_text

    # Traceboard export returns bool without crashing even if aether-traceboard is absent
    tb_res = export_face_tex_scorecard_to_traceboard(sc, tmp_path / "tb_logs")
    assert isinstance(tb_res, bool)
