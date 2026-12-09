# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for synapse recon face-texture CLI, JobBundle Stage & dervgen_serving routes (PR-FT11)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from dervgen_serving.studio_adapters import (
    FACE_TEX_ADAPTER_CLASSES,
    FACE_TEX_SERVING_SPECS,
)
from synapse.cli import main_synapse
from synapse.errors import ExitCode
from synapse.pipeline.bundle_worker import BundleManifest, JobBundleWorker


def _save_portrait_npy(path: Path) -> Path:
    h, w = 128, 128
    img = np.full((h, w, 3), 0.01, dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    ell = ((xx - w * 0.5) / (0.32 * w)) ** 2 + ((yy - h * 0.5) / (0.38 * h)) ** 2 <= 1.0
    for c, base in enumerate((0.58, 0.41, 0.31)):
        img[..., c] = np.where(ell, base, 0.01)
    np.save(path, img)
    return path


def test_cli_recon_face_texture_json_and_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inp = _save_portrait_npy(tmp_path / "portrait.npy")
    out_dir = tmp_path / "cli_out"

    # 1. Success (ExitCode 0)
    rc = main_synapse(
        [
            "recon",
            "face-texture",
            "--input",
            str(inp),
            "--mode",
            "single_image",
            "--recipe",
            "cpu_classical",
            "--resolution",
            "64",
            "--output",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == int(ExitCode.OK)
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["uv_space"] == "dervgen_head_v1"
    assert payload["resolution"] == 64
    assert Path(payload["output_paths"]["material_ir_v2"]).is_file()

    # 2. Missing input -> ExitCode 20 (AssetNotFoundError)
    rc_miss = main_synapse(
        ["recon", "face-texture", "--input", str(tmp_path / "missing.png"), "--json"]
    )
    assert rc_miss == int(ExitCode.RESOURCE_MISSING)
    err_miss = json.loads(capsys.readouterr().out)
    assert "agent_fix_hint" in err_miss

    # 3. Non-commercial recipe under --commercial-only -> ExitCode 10 (NEG-FT01)
    rc_lic = main_synapse(
        [
            "recon",
            "face-texture",
            "--input",
            str(inp),
            "--recipe",
            "gpu_sota_research",
            "--commercial-only",
            "--resolution",
            "64",
            "--json",
        ]
    )
    assert rc_lic == int(ExitCode.CONTRACT_ERROR)
    _ = capsys.readouterr()

    # 4. GPU recipe without serving backend -> ExitCode 30 (NEG-FT02)
    rc_gpu = main_synapse(
        [
            "recon",
            "face-texture",
            "--input",
            str(inp),
            "--recipe",
            "gpu_commercial",
            "--resolution",
            "64",
            "--json",
        ]
    )
    assert rc_gpu == int(ExitCode.BACKEND_UNAVAILABLE)
    _ = capsys.readouterr()


def test_job_bundle_stage_and_serving_adapters_registration(tmp_path: Path) -> None:
    inp = _save_portrait_npy(tmp_path / "stage_portrait.npy")
    out_dir = tmp_path / "stage_out"

    manifest = BundleManifest(
        job_id="job-face-tex-01",
        stage="face_texture_recon",
        inputs={"face_input": str(inp)},
        outputs={"face_texture_dir": str(out_dir)},
        params={"modality": "single_image", "recipe": "cpu_classical", "resolution": 64},
    )
    worker = JobBundleWorker()
    result = worker.execute(manifest)
    assert result.exit_code == 0
    assert Path(result.output_files["material_ir_v2"].path).is_file()

    # Verify all 6 dervgen_serving GPU routes are registered
    expected = {
        "face_parsing",
        "face_flame_fit",
        "face_gnm_fit",
        "face_delight_iclight",
        "face_uv_inpaint",
        "face_pbr_decompose",
    }
    assert set(FACE_TEX_SERVING_SPECS) == expected
    assert set(FACE_TEX_ADAPTER_CLASSES) == expected
