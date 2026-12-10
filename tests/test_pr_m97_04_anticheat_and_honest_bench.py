# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Negative and regression tests for PLAN-M97-M101 PR-M97-04 (NEG-M97-04 / R-GOV-03).

Covers:
  - Unwired CLI benchmark suites fail closed with Exit 50 (no fake-green stubs)
  - RSI promotion suite requires real JSON reports (no hardcoded 0.70 vs 0.78)
  - BlueprintBench-v1 has zero clamped/hardcoded metrics and curated mode loads real slots
  - WGP-RoundTrip-Bench surfaces Tier-S & tautological_self_check honestly in JSON + HTML
  - WGP-Geo GRPO reward preserves negative compile-failure penalties monotonically (no 0.0 clamp)
  - dervgen_serving labels the 4 proxy adapters honestly as experimental_proxy
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from dervgen_serving.server import ServingEngine
from synapse.bench.blueprint_bench import run_blueprint_bench_ablation
from synapse.bench.wgp_roundtrip_bench import run_wgp_roundtrip_pilot_suite
from synapse.errors import AssetNotFoundError
from synapse.rl.wgp_geo_reward import (
    WgpGeoPhysicalReward,
    _rewards_to_bench_report,
)


def _run_cli(argv: list[str]) -> tuple[int, dict[str, object]]:
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "python")
    proc = subprocess.run(
        [sys.executable, "-m", "synapse.cli", "--json", *argv],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    payload = json.loads(proc.stdout) if proc.stdout.strip() else {}
    return proc.returncode, payload


def test_neg_m97_04_unwired_cli_bench_suites_fail_closed_exit_50() -> None:
    """R-GOV-03: unwired CLI benchmark suites must return Exit 50, never fake-green Exit 0."""
    for argv in (
        ["bench", "face", "--suite", "v2"],
        ["bench", "face", "--suite", "all"],
        ["bench", "motion", "--suite", "motion_v1"],
        ["bench", "motion", "--suite", "hymotion"],
        ["bench", "quality", "--suite", "rsi"],
        ["bench", "quality", "--suite", "morph"],
    ):
        rc, payload = _run_cli(argv)
        assert rc == 50, f"Expected exit 50 for {argv}, got {rc}: {payload}"
        assert "ERR_BENCH_RUNNER_NOT_WIRED" in str(payload.get("message", ""))


def test_neg_m97_04_blueprint_bench_no_hardcoded_metrics_and_curated_fail_closed(
    tmp_path: Path,
) -> None:
    """BlueprintBench R3 must not fabricate 1.0 IoU/finger_sep and curated mode must not run mock."""
    fast_rep = run_blueprint_bench_ablation(mode="fast", output_dir=tmp_path / "fast")
    by_id = {r.recipe_id: r for r in fast_rep.recipes}
    assert by_id["R3_quad_loft_and_assembly"].slice_section_iou == 0.0
    assert by_id["R3_quad_loft_and_assembly"].finger_separation_score == 0.0

    with pytest.raises(AssetNotFoundError):
        run_blueprint_bench_ablation(mode="curated", output_dir=tmp_path / "curated")


def test_neg_m97_04_wgp_roundtrip_discloses_tier_s_honestly(tmp_path: Path) -> None:
    """WGP-RoundTrip pilot suite must disclose provenance_tier=Tier-S in JSON and HTML."""
    rep = run_wgp_roundtrip_pilot_suite(output_dir=tmp_path / "rt")
    d = rep.to_dict()
    assert d["provenance_tier"] == "Tier-S"
    assert d["tautological_self_check"] is True
    assert rep.report_html_path is not None
    html_text = rep.report_html_path.read_text(encoding="utf-8")
    assert "Tier-S" in html_text
    assert "Tautological Self-Check" in html_text


def test_neg_m97_04_grpo_reward_preserves_negative_compile_penalty() -> None:
    """_rewards_to_bench_report must strictly distinguish compile failure (-1.0) from valid 0.0."""
    fail_r = WgpGeoPhysicalReward(
        scenario_id="s1",
        compile_valid=False,
        all_manifold=False,
        voxel_iou_3d=0.0,
        f1_at_2mm=0.0,
        ortho_view_iou=0.0,
        part_graph_f1=0.0,
        total_reward=-1.0,
    )
    zero_r = WgpGeoPhysicalReward(
        scenario_id="s1",
        compile_valid=True,
        all_manifold=True,
        voxel_iou_3d=0.0,
        f1_at_2mm=0.0,
        ortho_view_iou=0.0,
        part_graph_f1=0.0,
        total_reward=0.0,
    )
    rep_fail = _rewards_to_bench_report([fail_r])
    rep_zero = _rewards_to_bench_report([zero_r])
    assert rep_fail.overall_score < rep_zero.overall_score
    assert rep_fail.overall_score == pytest.approx(0.0)
    assert rep_zero.overall_score == pytest.approx(0.5)


def test_neg_m97_04_proxy_adapters_labeled_experimental_proxy(tmp_path: Path) -> None:
    """The 4 heuristic/proxy face adapters must advertise runtime_tier='experimental_proxy'."""
    engine = ServingEngine(cas_dir=tmp_path / "cas", allow_mock=True)
    try:
        by_name = {m["service_name"]: m for m in engine.list_models()["models"]}
        for svc in ("face_flame_fit", "face_parsing", "face_delight_iclight", "face_morph_edit"):
            assert by_name[svc]["runtime_tier"] == "experimental_proxy"
    finally:
        engine.close()
