# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""End-to-end and negative contract tests for PR-M106-02 (terrain & nb3-bridge CLI/stages)."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from synapse.cli import main as cli_main
from synapse.io.png import encode_png_stdlib
from synapse.pipeline.bundle_worker import JobBundleWorker, get_registered_stages
from synapse.pipeline.manifest import BundleManifest

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_rgba_png(path: Path, rgba: np.ndarray) -> None:
    path.write_bytes(encode_png_stdlib(rgba))


def test_neg_m106_02_terrain_nb3_reverse_stages_and_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """NEG-M106-02: JobBundleWorker executes terrain_generate, reverse_extract, scene_layer_nb3_edit."""
    registered = get_registered_stages()
    for stage in ("terrain_generate", "reverse_extract", "scene_layer_nb3_edit"):
        assert stage in registered

    worker = JobBundleWorker(workspace_root=str(tmp_path))

    # 1. terrain_generate emits schema-valid TerrainIR with honest generator_backend
    t_res = worker.execute(
        BundleManifest(
            job_id="job-terrain-01",
            stage="terrain_generate",
            inputs={},
            outputs={},
            params={"terrain_id": "valley_01", "tiles_per_axis": 2, "tile_cells": 8},
        )
    )
    assert t_res.exit_code == 0
    assert "terrain_ir" in t_res.output_files
    assert "flst" in t_res.output_files
    terrain_ir = json.loads(Path(t_res.output_files["terrain_ir"].path).read_text(encoding="utf-8"))
    schema = json.loads(
        (_REPO_ROOT / "schemas" / "terrain_ir.v1.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(instance=terrain_ir, schema=schema)
    assert terrain_ir["generator_backend"] == "procedural_fbm_baseline"

    # CLI invalid config -> ExitCode 10 JSON
    rc_bad = cli_main(["terrain", "generate", "--octaves", "99", "--json"])
    bad_payload = json.loads(capsys.readouterr().out.strip())
    assert rc_bad == 10
    assert bad_payload["exit_code"] == 10

    # 2. scene_layer_nb3_edit: unanchored moving camera MUST fail closed with ExitCode 43
    img_path = tmp_path / "layer.png"
    mask_path = tmp_path / "mask.png"
    rgba = np.full((16, 16, 4), 120, dtype=np.uint8)
    rgba[..., 3] = 255
    mask = np.zeros((16, 16, 4), dtype=np.uint8)
    mask[4:12, 4:12, :3] = 255
    mask[..., 3] = 255
    _write_rgba_png(img_path, rgba)
    _write_rgba_png(mask_path, mask)

    nb3_bad = worker.execute(
        BundleManifest(
            job_id="job-nb3-unanchored",
            stage="scene_layer_nb3_edit",
            inputs={"target_layer_rgba": str(img_path), "cryptomatte_mask": str(mask_path)},
            outputs={},
            params={
                "stack_id": "shot_moving_01",
                "edit_mode": "hard_mask_recomposite_2d",
                "camera_is_moving": True,
                "frame_count": 24,
            },
        )
    )
    assert nb3_bad.exit_code == 43

    # 3. scene_layer_nb3_edit: training_allowed=True MUST fail closed with ExitCode 42
    nb3_distill = worker.execute(
        BundleManifest(
            job_id="job-nb3-distill",
            stage="scene_layer_nb3_edit",
            inputs={"target_layer_rgba": str(img_path), "cryptomatte_mask": str(mask_path)},
            outputs={},
            params={
                "stack_id": "shot_static_01",
                "edit_mode": "hard_mask_recomposite_2d",
                "training_allowed": True,
            },
        )
    )
    assert nb3_distill.exit_code == 42

    # 4. reverse_extract works end-to-end via JobBundleWorker
    corpus = tmp_path / "mini.txt"
    corpus.write_text("第一章 山雨\n\n阿明在古桥旁拾起一枚铜印。\n", encoding="utf-8")
    r_res = worker.execute(
        BundleManifest(
            job_id="job-rev-01",
            stage="reverse_extract",
            inputs={"corpus": str(corpus)},
            outputs={},
            params={"provider": "offline", "model": "gemini-4-hydrogen"},
        )
    )
    assert r_res.exit_code == 0
    assert "bundle_json" in r_res.output_files
