"""Unit tests for dual-renderer parity check and CPU replay pack builder (PR-RB06)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.bench.recon_bench import ReconBenchManifest
from synapse.bench.whitebox_rig import RenderedWhiteboxView
from synapse.errors import BackendUnavailableError

from scripts.build_recon_bench_dataset import (
    build_dataset_for_manifest,
    compute_dual_renderer_parity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_build_dataset_fast_mode_emits_views_isolated_eval_and_replay_pack(tmp_path: Path) -> None:
    manifest = ReconBenchManifest.from_json(
        REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json"
    )
    res = build_dataset_for_manifest(
        manifest,
        tmp_path,
        suite_mode="fast",
        renderer="both",
        shading_mode="clay_matte",
        resolution=64,
        allow_software_fast=True,
        emit_replay_pack=True,
    )
    assert res["status"] == "ok"
    assert res["asset_count"] == 4
    assert res["replay_count"] == 4
    assert res["renderer_fidelity"] == "preview_sw"

    built_manifest = ReconBenchManifest.from_json(tmp_path / "manifest_v1.json")
    assert built_manifest.verify_local_assets(tmp_path, suite_mode="fast") == []

    # Verify isolated eval views directory is separate from input views directory
    for asset in built_manifest.assets:
        assert asset.views_dir_relpath != asset.eval_views_dir_relpath
        assert (tmp_path / asset.views_dir_relpath).is_dir()
        assert (tmp_path / asset.eval_views_dir_relpath).is_dir()
        assert (tmp_path / asset.replay_mesh_relpath).is_file()

    parity = json.loads((tmp_path / "parity_report.json").read_text(encoding="utf-8"))
    assert len(parity) == 4
    assert all(v["passed"] and v["cross_renderer_iou"] >= 0.95 for v in parity.values())


def test_build_dataset_fails_closed_when_fulgur_missing_and_not_software_fast(
    tmp_path: Path,
) -> None:
    manifest = ReconBenchManifest.from_json(
        REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json"
    )
    with pytest.raises(BackendUnavailableError) as exc_info:
        build_dataset_for_manifest(
            manifest,
            tmp_path,
            suite_mode="fast",
            renderer="fulgur",
            allow_software_fast=False,
            fulgur_bin=str(tmp_path / "nonexistent_asset_viewer"),
        )
    assert int(exc_info.value.exit_code) == 30


def test_dual_renderer_parity_detects_silhouette_mismatch() -> None:
    mask_a = np.zeros((32, 32), dtype=bool)
    mask_a[6:26, 6:26] = True
    mask_b = np.roll(mask_a, 8, axis=1)
    rgba = np.full((32, 32, 4), 180, dtype=np.uint8)
    depth = np.ones((32, 32), dtype=np.float32)
    nrm = np.zeros((32, 32, 3), dtype=np.float32)

    va = [RenderedWhiteboxView(0, "v0", rgba, depth, nrm, mask_a, "gpu_fulgur")]
    vb = [RenderedWhiteboxView(0, "v0", rgba, depth, nrm, mask_b, "pathtrace_caelum")]
    rep = compute_dual_renderer_parity(va, vb, min_iou=0.95)
    assert rep["passed"] is False
    assert rep["cross_renderer_iou"] < 0.70
