"""Unit tests for ReconModelAdapter registry, CPU Visual Hull baseline (G-RB04), and NEG-RB04 (PR-RB08)."""

from __future__ import annotations

import pytest
from synapse.bench.whitebox_rig import (
    build_camera_rig,
    generate_recon_bench_procedural_mesh,
    render_whitebox_views_software,
)
from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.metrics.recon_fidelity import compute_novel_view_visual_metrics
from synapse.recon.bench_adapters import RECON_ADAPTER_REGISTRY, run_recon_adapter
from synapse.recon.preprocess import ReconStageContext


def test_g_rb04_visual_hull_cpu_reconstructs_3d_mesh_with_high_novel_view_iou() -> None:
    gt_v, gt_f = generate_recon_bench_procedural_mesh("chamfer_cube", metric_height_m=1.0)
    in_rig = build_camera_rig(
        "rig_12v_multielev", bbox_center=(0.0, 0.5, 0.0), bsphere_radius=0.87, width=96, height=96
    )
    ev_rig = build_camera_rig(
        "rig_eval_novel_12v", bbox_center=(0.0, 0.5, 0.0), bsphere_radius=0.87, width=96, height=96
    )

    in_views = render_whitebox_views_software(gt_v, gt_f, in_rig, shading_mode="clay_matte")
    gt_ev_views = render_whitebox_views_software(gt_v, gt_f, ev_rig, shading_mode="clay_matte")

    ctx = ReconStageContext(
        asset_id="R01",
        views_rgba=[v.rgba for v in in_views],
        camera_rig=in_rig.to_dict(),
    )
    out = run_recon_adapter(ctx, "visual_hull_sdf", params={"grid_res": 28, "smooth_iters": 2})
    assert out.mesh_vertices is not None and out.mesh_faces is not None
    assert len(out.mesh_vertices) > 50 and len(out.mesh_faces) > 100
    assert "recon:visual_hull_sdf" in out.stage_timings_sec

    pred_ev_views = render_whitebox_views_software(
        out.mesh_vertices, out.mesh_faces, ev_rig, shading_mode="clay_matte"
    )
    vis = compute_novel_view_visual_metrics(
        [v.rgba[..., :3] for v in pred_ev_views],
        [v.rgba[..., :3] for v in gt_ev_views],
        [v.mask for v in pred_ev_views],
        [v.mask for v in gt_ev_views],
    )
    assert vis["novel_silhouette_iou"] >= 0.85


def test_neg_rb01_and_neg_rb04_commercial_filter_and_gpu_fail_closed() -> None:
    ctx = ReconStageContext(asset_id="R01", views_rgba=[], camera_rig={"views": []})

    # hunyuan3d / dust3r_sam2 are Tier-R non-commercial -> blocked under commercial_only=True
    assert RECON_ADAPTER_REGISTRY["hunyuan3d"].commercial_allowed is False
    assert RECON_ADAPTER_REGISTRY["trellis2"].commercial_allowed is True
    with pytest.raises(ContractValidationError) as lic_exc:
        run_recon_adapter(ctx, "hunyuan3d", commercial_only=True)
    assert int(lic_exc.value.exit_code) == 10

    # GPU model with no serving_url / transport must fail closed with ExitCode 30 (NEG-RB04)
    with pytest.raises(BackendUnavailableError) as gpu_exc:
        run_recon_adapter(ctx, "trellis2")
    assert int(gpu_exc.value.exit_code) == 30
