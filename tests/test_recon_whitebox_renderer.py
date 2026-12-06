"""Unit tests for deterministic whitebox camera rigs, NEG-RB03 isolation, and clay rasterizer (PR-RB05)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.bench.whitebox_rig import (
    CameraRigPreset,
    assert_novel_views_disjoint,
    build_camera_rig,
    generate_recon_bench_procedural_mesh,
    render_whitebox_views_software,
)
from synapse.errors import ContractValidationError

from scripts.build_recon_bench_dataset import build_fulgur_render_command


@pytest.mark.parametrize(
    ("preset", "expected_views"),
    [
        ("rig_1v_front", 1),
        ("rig_4v_ortho", 4),
        ("rig_6v_hex", 6),
        ("rig_8v_studio", 8),
        ("rig_12v_multielev", 12),
        ("rig_orbit_60f", 60),
        ("rig_eval_novel_12v", 12),
    ],
)
def test_all_7_camera_rig_presets_and_neg_rb03_disjointness(
    preset: CameraRigPreset,
    expected_views: int,
) -> None:
    rig = build_camera_rig(preset, width=128, height=128)
    assert len(rig.views) == expected_views
    assert rig.convention == "opengl_y_up"

    eval_rig = build_camera_rig("rig_eval_novel_12v", width=128, height=128)
    if preset != "rig_eval_novel_12v":
        sep = assert_novel_views_disjoint(rig, eval_rig, min_angle_deg=15.0)
        assert sep >= 15.0
    else:
        with pytest.raises(ContractValidationError) as exc_info:
            assert_novel_views_disjoint(rig, eval_rig, min_angle_deg=15.0)
        assert int(exc_info.value.exit_code) == 10


def test_whitebox_software_renderer_produces_valid_nonempty_clay_and_normal_views() -> None:
    verts, faces = generate_recon_bench_procedural_mesh("chamfer_cube", metric_height_m=1.0)
    rig = build_camera_rig(
        "rig_4v_ortho", bbox_center=(0.0, 0.5, 0.0), bsphere_radius=0.87, width=96, height=96
    )

    clay_views = render_whitebox_views_software(verts, faces, rig, shading_mode="clay_matte")
    assert len(clay_views) == 4
    for vw in clay_views:
        assert vw.renderer_fidelity == "preview_sw"
        assert vw.rgba.shape == (96, 96, 4)
        fg_frac = float(np.mean(vw.mask))
        assert 0.05 < fg_frac < 0.90
        # Non-trivial shading variance (anti-blank / anti-constant guard)
        assert float(np.var(vw.rgba[..., :3].astype(np.float32) / 255.0)) > 1e-4
        assert float(np.max(vw.depth[vw.mask])) > 0.5

    nrm_views = render_whitebox_views_software(verts, faces, rig, shading_mode="clay_normal")
    assert len(nrm_views) == 4
    assert float(np.var(nrm_views[0].rgba[..., :3].astype(np.float32) / 255.0)) > 1e-3


def test_fulgur_render_command_protocol() -> None:
    cmd = build_fulgur_render_command(
        Path("/usr/bin/asset-viewer"),
        Path("/data/R01.glb"),
        Path("/data/R01_rig.json"),
        Path("/out/views"),
        shading_mode="clay_matte",
        width=512,
        height=512,
    )
    assert "--headless" in cmd
    assert "--require-rhi" in cmd
    assert "--camera-path-json" in cmd
    assert "--override-material" in cmd and "clay_matte_d65" in cmd
