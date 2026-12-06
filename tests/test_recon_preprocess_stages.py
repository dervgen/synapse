"""Unit tests for pluggable classical & neural pre-processing stages (PR-RB07)."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.bench.whitebox_rig import (
    build_camera_rig,
    generate_recon_bench_procedural_mesh,
    render_whitebox_views_software,
)
from synapse.errors import BackendUnavailableError
from synapse.recon.preprocess import ReconStageContext, run_preprocess_chain


def _make_context(rig_preset: str = "rig_4v_ortho", res: int = 64) -> ReconStageContext:
    verts, faces = generate_recon_bench_procedural_mesh("chamfer_cube", metric_height_m=1.0)
    rig = build_camera_rig(
        rig_preset,  # type: ignore[arg-type]
        bbox_center=(0.0, 0.5, 0.0),
        bsphere_radius=0.87,
        width=res,
        height=res,
    )
    views = render_whitebox_views_software(verts, faces, rig, shading_mode="clay_matte")
    return ReconStageContext(
        asset_id="R01",
        views_rgba=[v.rgba for v in views],
        camera_rig=rig.to_dict(),
    )


def test_alpha_crop_center_updates_pinhole_intrinsics_exactly() -> None:
    ctx = _make_context("rig_4v_ortho", res=96)
    orig_rig = ctx.camera_rig
    orig_intr = orig_rig["intrinsics"]
    w2c = np.asarray(orig_rig["views"][0]["w2c"], dtype=np.float64)

    # Project 3D cube center (0, 0.5, 0) before and after crop
    pt = np.array([0.0, 0.5, 0.0, 1.0], dtype=np.float64)
    vc = (w2c @ pt)[:3]
    z = -vc[2]
    u0 = orig_intr["fx"] * (vc[0] / z) + orig_intr["cx"]
    v0 = orig_intr["cy"] - orig_intr["fy"] * (vc[1] / z)

    out = run_preprocess_chain(ctx, ["alpha_crop_center"])
    assert "pre:alpha_crop_center" in out.stage_timings_sec
    upd = out.camera_rig["views"][0]
    u1 = upd["fx"] * (vc[0] / z) + upd["cx"]
    v1 = upd["cy"] - upd["fy"] * (vc[1] / z)

    # Exact analytical pinhole consistency under crop + scale (< 1e-4 px error)
    exp_u1 = (u0 - upd["crop_left"]) * upd["crop_sx"]
    exp_v1 = (v0 - upd["crop_top"]) * upd["crop_sy"]
    assert abs(u1 - exp_u1) < 1e-4
    assert abs(v1 - exp_v1) < 1e-4
    # Projected center lands inside opaque foreground mask & focal length scales by crop_sx
    assert out.views_rgba[0][round(v1), round(u1), 3] > 127
    assert abs(upd["fx"] - orig_intr["fx"] * upd["crop_sx"]) < 1e-4


def test_classical_chain_d65_clahe_bilateral_and_keyframe_selection() -> None:
    ctx = _make_context("rig_12v_multielev", res=64)
    out = run_preprocess_chain(
        ctx,
        [
            "d65_exposure_norm",
            "clahe_clay_enhance",
            "bilateral_denoise",
            {"id": "video_sharp_keyframe", "params": {"max_views": 6}},
        ],
    )
    assert len(out.views_rgba) == 6
    assert len(out.camera_rig["views"]) == 6
    assert out.camera_rig["view_count"] == 6
    assert len(out.stage_timings_sec) == 4


def test_neural_preprocess_stage_fails_closed_without_transport() -> None:
    ctx = _make_context("rig_4v_ortho", res=48)
    with pytest.raises(BackendUnavailableError) as exc_info:
        run_preprocess_chain(ctx, ["sam2_mask"])
    assert int(exc_info.value.exit_code) == 30
