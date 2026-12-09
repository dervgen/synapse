# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-M90 PR-M90-03 tests: De-proceduralize Recon-E2E, FaceTexBench-v2 Track B & Domain Recon."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from synapse.bench import face_tex_ablation as fta
from synapse.bench.domain_recon_bench import _make_uv_sphere, run_domain_recon_bench
from synapse.bench.face_tex_ablation import (
    DEFAULT_STAGE_RECIPES,
    FaceTexBenchManifestV2,
    evaluate_track_b_real_capture,
)
from synapse.bench.face_tex_rig import (
    build_gt_facial_head,
    render_face_benchmark_bundle,
    render_textured_head_view,
)
from synapse.errors import AssetNotFoundError, ExitCode
from synapse.pipeline.recon_e2e_eval import E2EEvalRequest, run_e2e_eval
from synapse.recon.domains import AssetReconSpec, DomainReconContext
from synapse.style.aces_color import linear_to_srgb

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DOMAINS_DIR = _REPO_ROOT / "benchmarks" / "recon_bench" / "domains"
_MANIFEST_V2_PATH = _REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v2.json"


def _save_linear_rgb_png(path: Path, linear_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    srgb = np.clip(linear_to_srgb(np.clip(linear_rgb, 0.0, 1.0)), 0.0, 1.0)
    u8 = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path)


def _write_obj_sphere(
    path: Path,
    *,
    radius: float = 0.45,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    noise_sigma: float = 0.0,
    seed: int = 7,
) -> Path:
    verts, faces = _make_uv_sphere((0.0, 0.5, 0.0), radius, n_lat=10, n_lon=14)
    if noise_sigma > 0.0:
        rng = np.random.default_rng(seed)
        verts = verts + rng.normal(0.0, noise_sigma, verts.shape)
    verts = verts + np.asarray(offset, dtype=np.float64)[None, :]
    lines = ["# synthetic sphere for E2E live test\n"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    for f in faces:
        lines.append(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. FaceTexBench-v2 Track B: Fail-Closed Real Captures, No Hardcoded 1.5, Renderer Forwarding
# ---------------------------------------------------------------------------


def test_face_tex_track_b_fails_closed_when_real_captures_missing(tmp_path: Path) -> None:
    """NEG-M90-03: Track B with allow_synthetic_fallback=False raises AssetNotFoundError(20)."""
    manifest = FaceTexBenchManifestV2.load(_MANIFEST_V2_PATH)
    rb01 = next(a for a in manifest.assets if a.asset_id == "RB01")

    # Missing data_dir -> ExitCode 20
    with pytest.raises(AssetNotFoundError) as exc_none:
        evaluate_track_b_real_capture(
            rb01,
            uv_resolution=64,
            render_size=64,
            data_dir=None,
            allow_synthetic_fallback=False,
        )
    assert exc_none.value.exit_code == ExitCode.RESOURCE_MISSING

    # Empty data_dir -> ExitCode 20
    empty_dir = tmp_path / "empty_track_b"
    empty_dir.mkdir()
    with pytest.raises(AssetNotFoundError) as exc_empty:
        evaluate_track_b_real_capture(
            rb01,
            uv_resolution=64,
            render_size=64,
            data_dir=empty_dir,
            allow_synthetic_fallback=False,
        )
    assert exc_empty.value.exit_code == ExitCode.RESOURCE_MISSING


def test_face_tex_track_b_loads_real_staged_png_captures_and_cli_forwards_data_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Track B loads real PNG captures from data_dir and run_face_tex_bench.py forwards --data-dir."""
    manifest = FaceTexBenchManifestV2.load(_MANIFEST_V2_PATH)
    rb01 = next(a for a in manifest.assets if a.asset_id == "RB01")

    # Render realistic face pair PNGs on disk (simulating staged studio captures)
    gt = build_gt_facial_head("RB01_STUDIO_PHOTO", skin_profile=rb01.skin_profile, resolution=64)
    bundle = render_face_benchmark_bundle(
        gt,
        input_rig="rig_1v_front",
        input_lights=("Light-LeftKey", "Light-RightKey"),
        eval_lights=("Eval-Studio-3Point",),
        render_size=96,
    )
    staged_root = tmp_path / "staged_ftb"
    _save_linear_rgb_png(
        staged_root / "captures" / "RB01" / "light_left.png",
        bundle.input_renders_by_light["Light-LeftKey"][0],
    )
    _save_linear_rgb_png(
        staged_root / "captures" / "RB01" / "light_right.png",
        bundle.input_renders_by_light["Light-RightKey"][0],
    )

    cell = evaluate_track_b_real_capture(
        rb01,
        stage_spec=DEFAULT_STAGE_RECIPES["R5_cross_topo_glb"],
        uv_resolution=64,
        render_size=96,
        data_dir=staged_root,
        allow_synthetic_fallback=False,
    )
    assert cell.capture_source == "real_capture"
    assert cell.light_flip_source == "dual_light_pair"
    assert np.isfinite(cell.report.light_flip_albedo_delta_e00)
    assert cell.report.light_flip_albedo_delta_e00 >= 0.0
    assert cell.report.composite_score > 0.0

    # CLI _run_v2 in cpu-replay mode MUST fail with ExitCode 20 when --data-dir is omitted/empty
    scripts_dir = str(_REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    runner: Any = importlib.import_module("run_face_tex_bench")

    rc_missing = runner.main(
        [
            "--version",
            "v2",
            "--mode",
            "cpu-replay",
            "--tracks",
            "track_b_real_capture",
            "--tiers",
            "tier_b1_cross_light_pair",
            "--resolution",
            "64",
            "--render-size",
            "64",
            "--stage-recipes",
            "R5_cross_topo_glb",
            "--data-dir",
            str(tmp_path / "missing_dir"),
            "--no-enable-face-jev",
            "--json",
        ]
    )
    err_payload = json.loads(capsys.readouterr().out)
    assert rc_missing == int(ExitCode.RESOURCE_MISSING)
    assert err_payload["exit_code"] == 20


def test_face_tex_track_b2_never_hardcodes_1_5_and_b1_b3_forwards_renderer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B2 computes real cross-view albedo consistency (never hardcoded 1.5); B1/B3 forwards renderer."""
    manifest = FaceTexBenchManifestV2.load(_MANIFEST_V2_PATH)
    rb05 = next(a for a in manifest.assets if a.asset_id == "RB05")
    rb01 = next(a for a in manifest.assets if a.asset_id == "RB01")
    rb07 = next(a for a in manifest.assets if a.asset_id == "RB07")

    cell_b2_r0 = evaluate_track_b_real_capture(
        rb05,
        stage_spec=DEFAULT_STAGE_RECIPES["R0_raw_uv_bake"],
        uv_resolution=64,
        render_size=64,
        allow_synthetic_fallback=True,
    )
    cell_b2_r5 = evaluate_track_b_real_capture(
        rb05,
        stage_spec=DEFAULT_STAGE_RECIPES["R5_cross_topo_glb"],
        uv_resolution=64,
        render_size=64,
        allow_synthetic_fallback=True,
    )
    assert cell_b2_r0.light_flip_source == "cross_view_orbit_consistency"
    assert cell_b2_r5.light_flip_source == "cross_view_orbit_consistency"
    assert cell_b2_r0.report.light_flip_albedo_delta_e00 != 1.5
    assert cell_b2_r5.report.light_flip_albedo_delta_e00 != 1.5
    assert (
        cell_b2_r0.report.light_flip_albedo_delta_e00
        != cell_b2_r5.report.light_flip_albedo_delta_e00
    )

    # Spy on render_textured_head_view inside face_tex_ablation to verify B1 & B3 forward renderer=
    seen_renderers: list[Any] = []
    orig_render = render_textured_head_view

    def _spy_render(*args: Any, **kwargs: Any) -> Any:
        seen_renderers.append(kwargs.get("renderer"))
        return orig_render(*args, **kwargs)

    monkeypatch.setattr(fta, "render_textured_head_view", _spy_render)

    evaluate_track_b_real_capture(
        rb01,
        uv_resolution=64,
        render_size=64,
        renderer="preview_sw",
        allow_synthetic_fallback=True,
    )
    evaluate_track_b_real_capture(
        rb07,
        uv_resolution=64,
        render_size=64,
        renderer="preview_sw",
        allow_synthetic_fallback=True,
    )
    assert len(seen_renderers) >= 2
    assert all(r == "preview_sw" for r in seen_renderers), (
        f"Missing renderer= forwarding: {seen_renderers}"
    )


# ---------------------------------------------------------------------------
# 2. Recon-E2E: Close 1/5 Stage Loophole + Real Live Stage 1->5 Execution
# ---------------------------------------------------------------------------


def test_recon_e2e_partial_1_of_5_stages_fails_with_missing_stages() -> None:
    """Default require_all_stages=True blocks the 1/5 stages fake-green loophole."""
    report = run_e2e_eval(
        E2EEvalRequest(
            task_id="T-M90-PARTIAL",
            suite_bucket="E2",
            stage_metrics_override={"stage1_recon": {"passed": True, "score": 0.95}},
        )
    )
    assert report["passed"] is False
    assert report["execution_mode"] == "override_summary"
    assert report["measured_stage_count"] == 1
    assert report["total_stage_count"] == 5
    assert report["coverage_ratio"] == pytest.approx(0.2)
    assert report["missing_stages"] == [
        "stage2_retopo",
        "stage3_bake",
        "stage4_rig",
        "stage5_visual",
    ]
    assert "ERR_INCOMPLETE_STAGES" in report["failure_codes"]


def test_recon_e2e_live_stage_1_to_5_execution_and_script_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Live mode runs real Stage 1->5 computation on distinct pred/gt meshes without overrides."""
    gt_mesh = _write_obj_sphere(tmp_path / "gt_head.obj", radius=0.45, noise_sigma=0.0)
    pred_mesh = _write_obj_sphere(
        tmp_path / "pred_head.obj", radius=0.45, noise_sigma=0.0015, seed=99
    )

    report = run_e2e_eval(
        E2EEvalRequest(
            task_id="T-M90-LIVE-01",
            suite_bucket="E2",
            pred_mesh_path=pred_mesh,
            gt_mesh_path=gt_mesh,
            execute_live=True,
            render_size=64,
            output_dir=tmp_path / "live_out",
            emit_html=True,
        )
    )
    assert report["execution_mode"] == "live_pipeline"
    assert report["missing_stages"] == []
    assert report["measured_stage_count"] == 5
    assert report["coverage_ratio"] == 1.0
    assert report["passed"] is True
    assert report["composite_score"] is not None and report["composite_score"] >= 0.70

    # Verify every stage computed real non-trivial metrics
    assert "sim3_chamfer_mm" in report["stages"]["stage1_recon"]["metrics"]
    assert "intrinsic_quality" in report["stages"]["stage2_retopo"]["metrics"]
    assert "uv_area_distortion_ratio" in report["stages"]["stage3_bake"]["metrics"]
    assert "stress_edge_stretch_p95" in report["stages"]["stage4_rig"]["metrics"]
    assert report["stages"]["stage5_visual"]["metrics"]["renderer"] == "SoftwareRasterizer"
    assert Path(report["report_html_path"]).is_file()

    # Live mode without mesh paths fails closed with AssetNotFoundError(20)
    with pytest.raises(AssetNotFoundError) as exc_live:
        run_e2e_eval(E2EEvalRequest(task_id="T-M90-LIVE-MISS", execute_live=True))
    assert exc_live.value.exit_code == ExitCode.RESOURCE_MISSING

    # Standalone script scripts/evaluate_recon_e2e.py --execute-live works end-to-end
    scripts_dir = str(_REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    e2e_script: Any = importlib.import_module("evaluate_recon_e2e")

    rc = e2e_script.main(
        [
            "--task-id",
            "T-M90-SCRIPT-LIVE",
            "--pred-mesh",
            str(pred_mesh),
            "--gt-mesh",
            str(gt_mesh),
            "--execute-live",
            "--render-size",
            "48",
            "--json",
        ]
    )
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["status"] == "ok"
    assert cli_payload["result"]["execution_mode"] == "live_pipeline"
    assert cli_payload["result"]["passed"] is True


# ---------------------------------------------------------------------------
# 3. Domain Recon Bench: Fail-Closed Real Staged Assets & Generator Dispatch
# ---------------------------------------------------------------------------


def test_domain_recon_bench_fails_closed_without_data_dir_when_strict() -> None:
    """NEG-M90-03: allow_procedural_fallback=False or gpu-*/cpu-replay without data_dir -> Exit 20."""
    suites = [_DOMAINS_DIR / "hair_suite_v1.json"]

    with pytest.raises(AssetNotFoundError) as exc_no_fb:
        run_domain_recon_bench(suites, mode="fast", allow_procedural_fallback=False)
    assert exc_no_fb.value.exit_code == ExitCode.RESOURCE_MISSING

    with pytest.raises(AssetNotFoundError) as exc_gpu:
        run_domain_recon_bench(suites, mode="gpu-nightly")
    assert exc_gpu.value.exit_code == ExitCode.RESOURCE_MISSING

    with pytest.raises(AssetNotFoundError) as exc_replay:
        run_domain_recon_bench(suites, mode="cpu-replay")
    assert exc_replay.value.exit_code == ExitCode.RESOURCE_MISSING


def test_domain_recon_bench_loads_staged_pack_and_invokes_generator_fn(tmp_path: Path) -> None:
    """Stage all 4 domains via fetch_domain_recon_assets.py, load real assets, and run generator_fn."""
    scripts_dir = str(_REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    fetch_mod: Any = importlib.import_module("fetch_domain_recon_assets")

    staged_dir = tmp_path / "staged_domain_recon"
    stage_res = fetch_mod.stage_domain_recon_assets(
        "all",
        staged_dir,
        suites_dir=_DOMAINS_DIR,
        stage_procedural_pack=True,
    )
    assert stage_res["total_assets"] == 32

    suites = [
        _DOMAINS_DIR / "hair_suite_v1.json",
        _DOMAINS_DIR / "apparel_suite_v1.json",
        _DOMAINS_DIR / "footwear_suite_v1.json",
        _DOMAINS_DIR / "jewelry_suite_v1.json",
    ]
    called_assets: list[str] = []

    def _spy_generator(ctx: DomainReconContext, spec: AssetReconSpec) -> DomainReconContext:
        called_assets.append(spec.asset_id)
        ctx.provenance["spy_generator_invoked"] = True
        return ctx

    res = run_domain_recon_bench(
        suites,
        mode="fast",
        data_dir=staged_dir,
        generator_fn=_spy_generator,
        allow_procedural_fallback=False,
        output_dir=tmp_path / "bench_out",
    )
    assert res["execution_mode"] == "staged_assets"
    assert res["allow_procedural_fallback"] is False
    assert res["passed"] is True, f"Staged domain recon failed: {res}"
    assert len(res["suites"]) == 4
    assert len(called_assets) == 8  # 2 fast assets x 4 domains
    for s in res["suites"]:
        for r in s["results"]:
            assert r["provenance"]["asset_source"] == "staged_disk_assets"
            assert r["provenance"]["procedural_smoke"] is False
            assert r["provenance"]["spy_generator_invoked"] is True

    # Tampering a staged .obj asset must fail closed with AssetNotFoundError(20)
    tamper_target = staged_dir / "jewelry" / "gt" / "J01_gold_bangle_60mm.obj"
    tamper_target.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(AssetNotFoundError) as exc_tamper:
        run_domain_recon_bench(
            [_DOMAINS_DIR / "jewelry_suite_v1.json"],
            mode="fast",
            data_dir=staged_dir,
            allow_procedural_fallback=False,
        )
    assert exc_tamper.value.exit_code == ExitCode.RESOURCE_MISSING
