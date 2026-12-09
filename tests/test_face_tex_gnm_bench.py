# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""FaceTexBench-v2 GNM-v3 unbiased ablation, silhouette IoU & fetch_gnm_assets tests (PR-GNM05)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from synapse.bench.face_tex_ablation import (
    DEFAULT_STAGE_RECIPES,
    FaceTexBenchManifestV2,
    run_stage_recipe_on_bundle,
)
from synapse.bench.face_tex_rig import (
    build_face_camera_rig,
    build_gt_facial_head,
    compute_fitted_mesh_silhouette_iou,
    render_face_benchmark_bundle,
    render_textured_head_view,
)
from synapse.errors import AssetNotFoundError, ExitCode
from synapse.recon.face_tex.gnm_model import resolve_gnm_weights_path

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_recipes_v2_yaml_contains_commercial_gnm_lanes() -> None:
    raw = yaml.safe_load(
        (_REPO_ROOT / "benchmarks/face_tex_bench/recipes_v2.yaml").read_text(encoding="utf-8")
    )
    lanes = raw["model_lanes"]
    assert "cpu_gnm" in lanes and lanes["cpu_gnm"]["commercial_allowed"] is True
    assert (
        "gpu_commercial_gnm" in lanes and lanes["gpu_commercial_gnm"]["commercial_allowed"] is True
    )


def test_fetch_gnm_assets_verify_missing_returns_exit_20(tmp_path: Path) -> None:
    script = _REPO_ROOT / "scripts/fetch_gnm_assets.py"
    missing = tmp_path / "gnm_head.npz"
    proc = subprocess.run(
        [sys.executable, str(script), "--verify", "--dest", str(missing), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == int(ExitCode.RESOURCE_MISSING)
    payload = json.loads(proc.stdout)
    assert payload["status"] == "missing"
    assert "agent_fix_hint" in payload


def test_compute_fitted_mesh_silhouette_iou_exact_vs_shifted() -> None:
    gt = build_gt_facial_head("FT_SIL", resolution=64)
    cam = build_face_camera_rig("rig_1v_front", width=96, height=96)[0]
    from synapse.bench.face_tex_rig import EVAL_LIGHT_SUITES

    _rgb, gt_fg, _ = render_textured_head_view(
        gt.template,
        gt.gt_pack,
        cam,
        EVAL_LIGHT_SUITES["Eval-Studio-3Point"],
        id_coeffs=gt.id_coeffs,
    )
    exact_v = gt.template.deform(id_coeffs=gt.id_coeffs)
    iou_exact = compute_fitted_mesh_silhouette_iou(
        exact_v, gt.template.faces, cam.k_array(), cam.w2c_array(), gt_fg
    )
    assert iou_exact > 0.90

    shifted_v = exact_v + np.array([0.08, 0.0, 0.0], dtype=np.float32)
    iou_shifted = compute_fitted_mesh_silhouette_iou(
        shifted_v, gt.template.faces, cam.k_array(), cam.w2c_array(), gt_fg
    )
    assert iou_shifted < iou_exact - 0.25


def _try_resolve_real_gnm() -> Path | None:
    try:
        return resolve_gnm_weights_path(verify_sha256=True)
    except AssetNotFoundError:
        return None


@pytest.mark.external_data
def test_unbiased_dual_gt_ablation_cpu_classical_vs_cpu_gnm() -> None:
    """Verify cpu_classical vs cpu_gnm runs cleanly on BOTH dervgen_head_v1 GT and gnm_v3 GT."""
    real_path = _try_resolve_real_gnm()
    if real_path is None:
        pytest.skip("Official gnm_head.npz not present in local CAS cache")

    # Verify fetch_gnm_assets --verify exits 0 on real CAS file
    script = _REPO_ROOT / "scripts/fetch_gnm_assets.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--verify", "--dest", str(real_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["status"] == "verified"

    manifest = FaceTexBenchManifestV2.load(
        _REPO_ROOT / "benchmarks/face_tex_bench/manifest_v2.json"
    )
    asset = manifest.select_assets("fast")[0]
    stage = DEFAULT_STAGE_RECIPES["R5_cross_topo_glb"]

    for gt_uv in ("dervgen_head_v1", "gnm_v3"):
        gt = build_gt_facial_head(
            asset.asset_id,
            skin_profile=asset.skin_profile,
            resolution=64,
            uv_space=gt_uv,
            gnm_weights_path=real_path,
        )
        bundle = render_face_benchmark_bundle(
            gt,
            input_rig="rig_1v_front",
            input_lights=("Light-LeftKey",),
            eval_lights=("Eval-Studio-3Point",),
            render_size=64,
        )
        cache: dict[tuple[object, ...], tuple[object, object, object]] = {}
        for lane in ("cpu_classical", "cpu_gnm"):
            cell = run_stage_recipe_on_bundle(
                asset,
                bundle,
                stage_spec=stage,
                model_lane=lane,
                uv_resolution=64,
                eval_view_indices=(1,),
                stage123_cache=cache,
                gnm_weights_path=str(real_path),
            )
            assert np.isfinite(cell.report.composite_score)
            assert cell.report.composite_score > 0.0
            assert cell.report.fitted_silhouette_iou > 0.50
            assert cell.reconstructed_pack is not None
            assert cell.reconstructed_pack.uv_space == gt_uv
