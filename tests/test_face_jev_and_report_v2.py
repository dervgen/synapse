# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Phase E3 tests: FaceJevCritic 10 probes, NEG-FT09 non-override, heatmaps, 4x macro & HTML v2."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from synapse.bench.face_tex_ablation import (
    DEFAULT_STAGE_RECIPES,
    FaceTexBenchManifestV2,
    compute_ablation_delta_matrix,
    evaluate_fitzpatrick_fairness_gate,
    run_stage_recipe_on_bundle,
)
from synapse.bench.face_tex_report import (
    build_4x_macro_detail_strip,
    render_expr_turntable_video,
    render_face_tex_bench_v2_html,
    render_light_sweep_360_video,
    render_uv_error_heatmap_rgb,
)
from synapse.bench.face_tex_rig import build_gt_facial_head, render_face_benchmark_bundle
from synapse.errors import BackendUnavailableError
from synapse.inspect.face_jev_critic import (
    FACE_JEV_PROBES,
    FaceJevCritic,
    FaceJevObservation,
    HttpFaceJevTransport,
    MockFaceJevTransport,
    merge_face_jev_with_hard_gates,
)
from synapse.metrics.face_texture import FaceTexMetricsReport

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_face_jev_critic_10_probes_and_defect_sensitivity() -> None:
    """Verify all 10 facial probes score clean vs defective PBR metrics accurately."""
    critic = FaceJevCritic()
    clean_metrics = FaceTexMetricsReport(
        id_cosine_sim=0.92,
        light_flip_albedo_delta_e00=1.8,
        relight_ssim=0.91,
        specular_leak_ratio=0.002,
        pore_psd_score=0.72,
        tzone_roughness_contrast=0.08,
        eye_glint_residual=0.001,
        uv_seam_discontinuity_ratio=1.1,
        visible_protect_delta_e00=0.2,
        normal_unit_err=0.001,
        uv_valid_coverage=0.99,
        wrinkle_corr=0.65,
    )
    clean_rep = critic.audit(FaceJevObservation(asset_id="FT01", metrics=clean_metrics))
    assert len(clean_rep.probes) == 10
    assert tuple(clean_rep.probes.keys()) == FACE_JEV_PROBES
    assert clean_rep.cleanliness_score == 1.0
    assert clean_rep.flagged_defects == []

    # Inject baked shadows, plastic skin, identity drift, eye catchlight & UV seam defects
    bad_metrics = FaceTexMetricsReport(
        id_cosine_sim=0.52,
        light_flip_albedo_delta_e00=12.5,
        relight_ssim=0.55,
        specular_leak_ratio=0.09,
        pore_psd_score=0.05,
        tzone_roughness_contrast=0.0,
        eye_glint_residual=0.08,
        uv_seam_discontinuity_ratio=3.1,
        visible_protect_delta_e00=4.2,
        normal_unit_err=0.08,
        uv_valid_coverage=0.82,
    )
    bad_rep = critic.audit(FaceJevObservation(asset_id="FT_BAD", metrics=bad_metrics))
    assert bad_rep.cleanliness_score < 0.25
    assert "baked_shadow_or_highlight" in bad_rep.flagged_defects
    assert "plastic_wax_skin" in bad_rep.flagged_defects
    assert "eye_catchlight_baked" in bad_rep.flagged_defects


def test_neg_ft09_vlm_perfect_score_cannot_override_hard_gate() -> None:
    """NEG-FT09: cleanliness_score=1.0 MUST NOT override any failed physical/relight hard gate."""
    critic = FaceJevCritic(transport=MockFaceJevTransport())
    rep = critic.audit(FaceJevObservation(asset_id="FT_HARD", metrics=FaceTexMetricsReport()))
    assert rep.cleanliness_score == 1.0

    passed, violations = merge_face_jev_with_hard_gates(
        rep, hard_violations=["light_flip_albedo_delta_e00=9.40 > 4.5"]
    )
    assert passed is False
    assert any("light_flip_albedo_delta_e00" in v for v in violations)


def test_http_face_jev_transport_mock_and_fail_closed() -> None:
    """Verify HttpFaceJevTransport parses Qwen2.5-VL JSON and fails closed when unreachable."""
    vlm_payload = {
        pid: {"severity": 0.5 if pid == "baked_shadow_or_highlight" else 0.0, "rationale": "ok"}
        for pid in FACE_JEV_PROBES
    }
    fake_body = json.dumps({"choices": [{"message": {"content": json.dumps(vlm_payload)}}]}).encode(
        "utf-8"
    )

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    transport = HttpFaceJevTransport("http://127.0.0.1:8000")
    critic = FaceJevCritic(transport=transport)
    with patch("synapse.bridge.http_security.safe_urlopen", return_value=_FakeResp(fake_body)):
        rep = critic.audit(
            FaceJevObservation(
                asset_id="FT01",
                metrics=FaceTexMetricsReport(),
                panel_data_uris=["data:image/png;base64,AAAA"],
            )
        )
    assert rep.probes["baked_shadow_or_highlight"].severity == 0.5
    assert rep.cleanliness_score < 1.0

    with pytest.raises(BackendUnavailableError):
        critic.audit(FaceJevObservation(asset_id="FT01", metrics=FaceTexMetricsReport()))


def test_heatmaps_macro_crops_360_videos_and_html_v2_dashboard(tmp_path: Path) -> None:
    """Verify UV heatmaps, 4x macro crops, 360 Light-Sweep/ARKit52 animations & zero-CDN HTML v2."""
    manifest = FaceTexBenchManifestV2.load(
        _REPO_ROOT / "benchmarks/face_tex_bench/manifest_v2.json"
    )
    asset = manifest.select_assets("fast")[1]  # FT02 single_image (fast)
    gt = build_gt_facial_head(asset.asset_id, skin_profile=asset.skin_profile, resolution=64)
    bundle = render_face_benchmark_bundle(gt, input_rig=asset.input_rig, render_size=96)

    cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
    c_r0 = run_stage_recipe_on_bundle(
        asset,
        bundle,
        stage_spec=DEFAULT_STAGE_RECIPES["R0_raw_uv_bake"],
        uv_resolution=64,
        eval_view_indices=(1,),
        stage123_cache=cache,
    )
    c_r5 = run_stage_recipe_on_bundle(
        asset,
        bundle,
        stage_spec=DEFAULT_STAGE_RECIPES["R5_cross_topo_glb"],
        uv_resolution=64,
        eval_view_indices=(1,),
        stage123_cache=cache,
    )
    assert c_r5.reconstructed_pack is not None and c_r0.reconstructed_pack is not None
    assert c_r5.albedo_delta_e00_map is not None

    hm = render_uv_error_heatmap_rgb(
        c_r5.albedo_delta_e00_map, visible_mask=c_r5.reconstructed_pack.visibility_mask
    )
    assert hm.shape == (64, 64, 3) and hm.dtype == np.uint8

    macro = build_4x_macro_detail_strip(
        c_r5.reconstructed_pack.albedo,
        c_r5.reconstructed_pack.micro_normal,
        c_r5.reconstructed_pack.eye_subpack.iris_detail
        if c_r5.reconstructed_pack.eye_subpack
        else None,
    )
    assert macro.ndim == 3 and macro.shape[2] == 3

    vid_dir = tmp_path / "videos"
    sweep_vid = render_light_sweep_360_video(
        gt,
        [
            ("GT", gt.gt_pack),
            ("R0 Raw", c_r0.reconstructed_pack),
            ("R5 Full", c_r5.reconstructed_pack),
        ],
        vid_dir,
        n_frames=8,
        render_size=64,
    )
    assert sweep_vid.frame_count == 8
    assert sweep_vid.strip_png_path is not None and Path(sweep_vid.strip_png_path).is_file()
    assert len(sweep_vid.frame_data_uris) >= 4

    expr_vid = render_expr_turntable_video(
        gt, c_r5.reconstructed_pack, vid_dir, n_frames=8, render_size=64
    )
    assert expr_vid.frame_count == 8
    assert expr_vid.strip_png_path is not None and Path(expr_vid.strip_png_path).is_file()

    jev = FaceJevCritic().audit(FaceJevObservation(asset_id=asset.asset_id, metrics=c_r5.report))
    ablation = compute_ablation_delta_matrix([c_r0, c_r5])
    fairness = evaluate_fitzpatrick_fairness_gate([c_r5])

    html_p = tmp_path / "report_v2.html"
    html_text = render_face_tex_bench_v2_html(
        suite_mode="fast",
        cells=[c_r0, c_r5],
        ablation_matrix=ablation,
        fairness_summary=fairness,
        jev_reports=[jev],
        videos=[sweep_vid, expr_vid],
        output_path=html_p,
    )
    assert html_p.is_file()
    assert 'src="http' not in html_text
    assert 'href="http' not in html_text
    assert "https://" not in html_text
    assert "FaceTexBench-v2" in html_text
    assert "FaceJevCritic" in html_text
    assert "UV Albedo &Delta;E00" in html_text
    assert "4&times; Macro" in html_text
    assert "light_sweep_360" in html_text
