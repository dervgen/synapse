"""Unit tests for ReconBench-v1 self-contained HTML dashboard & Traceboard export (PR-RB11)."""

from __future__ import annotations

import base64
from pathlib import Path

from synapse.bench.recon_bench import (
    AssetEvalOutcome,
    ReconBenchScorecard,
    compare_recon_scorecard_to_baseline,
)
from synapse.bench.recon_report import (
    export_recon_scorecard_to_traceboard,
    render_recon_bench_html,
)
from synapse.metrics.recon_fidelity import ReconFidelityReport


def _make_scorecard(
    model_id: str, recipe_id: str, comp: float, chamfer: float
) -> ReconBenchScorecard:
    rep = ReconFidelityReport(
        sim3_chamfer_mm=chamfer,
        f_score_1pct=0.88,
        novel_silhouette_iou=0.92,
        roi_head_hand_foot_chamfer_mm=10.5,
        is_manifold=1.0,
        is_watertight=1.0,
        glb_export_contract_pass=1.0,
        pillar_scores={
            "3D Geometry": 86.0,
            "Multi-View Fidelity": 92.0,
            "Topology & Mesh Health": 95.0,
            "Anatomy & Detail": 84.0,
            "Visual-JEV & Readiness": 90.0,
        },
        composite_score=comp,
        tier0_topology_passed=True,
    )
    sc = ReconBenchScorecard(
        manifest_version="1.0.0",
        suite_mode="fast",
        model_id=model_id,
        recipe_id=recipe_id,
        renderer="fulgur",
        shading_mode="clay_matte",
        git_sha="72e157c",
        timestamp_utc="2026-12-07T01:50:00Z",
        outcomes=[
            AssetEvalOutcome(
                asset_id="R15",
                asset_name="human_apose_mpfb2",
                tier="tier_e_humanoid",
                report=rep,
                preview_thumbnails_b64={
                    "GT": base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii"),
                    "Unsafe": "<script>alert(1)</script>",
                },
            )
        ],
    )
    sc.recompute_aggregates()
    return sc


def test_g_rb07_html_dashboard_is_self_contained_with_radar_ablation_and_trend(
    tmp_path: Path,
) -> None:
    sc_raw = _make_scorecard("trellis2", "raw_baseline", comp=82.0, chamfer=8.5)
    sc_opt = _make_scorecard("trellis2", "post_meshopt_quad", comp=89.5, chamfer=6.2)
    cmp = compare_recon_scorecard_to_baseline(sc_opt, {"composite_score": 82.0})

    out_html = tmp_path / "report.html"
    doc = render_recon_bench_html(
        [sc_raw, sc_opt],
        cmp,
        history=[
            {"git_sha": "aaa1111", "aggregate_metrics": {"composite_score": 78.0}},
            {"git_sha": "bbb2222", "aggregate_metrics": {"composite_score": 85.0}},
        ],
        output_path=out_html,
    )
    assert out_html.is_file()
    assert "<svg" in doc
    assert "3D Geometry" in doc
    assert "post_meshopt_quad" in doc
    assert "+7.50" in doc
    # Zero external CDN links (ignoring standard SVG XML namespace) and malicious base64 sanitized
    assert 'href="http' not in doc and 'src="http' not in doc
    assert "<script>alert(1)</script>" not in doc


def test_traceboard_export_graceful_fallback_or_success(tmp_path: Path) -> None:
    sc = _make_scorecard("replay", "raw_baseline", comp=88.0, chamfer=4.0)
    ok = export_recon_scorecard_to_traceboard(sc, log_dir=tmp_path / "tb")
    assert isinstance(ok, bool)
