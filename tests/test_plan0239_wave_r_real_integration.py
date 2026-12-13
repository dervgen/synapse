# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0239 Wave R real cross-repo contract, bridge, worker IPC, and anti-cheat tests."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench._motion_runner.evaluators import _evaluate_clip
from synapse.bench.motion_bench import MotionBenchClip, MotionBenchGatePolicy
from synapse.bench.recon_runner import _measure_cross_renderer_iou
from synapse.bridge.aether_classical_ops import (
    native_bake_high_to_low_pbr,
    native_bevel_creases,
    native_compute_mikktspace_tangents,
    native_generate_lod_chain,
    native_select_lod_level,
)
from synapse.bridge.fulgur_bridge import (
    render_multiview_pbr_aovs_via_fulgur,
    verify_ground_contact_and_equilibrium_via_fulgur,
)
from synapse.cli import main_synapse
from synapse.composite.blend import composite_optical_increments
from synapse.errors import BackendUnavailableError, ContractValidationError, RewardHackingError
from synapse.fgpp.frame import CameraConvention, FGPPFrame
from synapse.metrics.perceptual import dino_cosine_sim_with_meta
from synapse.physics.analytical_evaluator import AnalyticalPhysicsEvaluator
from synapse.pipeline.bundle_worker import get_registered_stages
from synapse.pipeline.hybrid_3d_pipelines import (
    DRIVE_COMMERCIAL_WEIGHT_CATALOG,
    run_pipeline_a_recon_and_classical_post,
    run_pipeline_b_mocap_and_zero_slip_ik,
)
from synapse.pipeline.manifest import BundleManifest
from synapse.recon.gravity_dermal.contracts import GravityInversionConfig
from synapse.recon.gravity_dermal.gravity_inversion import (
    build_soft_tissue_phantom_tet_mesh,
    invert_gravity_rest_pose,
)
from synapse.recon.loop.texture_extractor import bake_uv_normal_map
from synapse.recon.wgp_geo import (
    GeoPart,
    GeoSocket,
    PrimOp,
    WgpGeoBlueprint,
    compile_wgp_geo_blueprint,
)
from synapse.render_core.ortho_clay import rasterize_turntable_shaded_depth
from synapse.render_core.provenance_guard import assert_real_pbr_for_perceptual_judge
from synapse.rl.reward_model import CompositeRewardModel
from synapse.rl.schemas import CompositeRewardConfig
from synapse.style.aces_color import (
    soft_knee_bounded_forward_tonemap,
    soft_knee_bounded_inverse_tonemap,
)


def _unit_cube() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [-0.5, 0.0, -0.5],
            [0.5, 0.0, -0.5],
            [0.5, 1.0, -0.5],
            [-0.5, 1.0, -0.5],
            [-0.5, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 1.0, 0.5],
            [-0.5, 1.0, 0.5],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    uvs = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    nrms = verts - np.array([0.0, 0.5, 0.0], dtype=np.float32)
    nrms /= np.maximum(np.linalg.norm(nrms, axis=-1, keepdims=True), 1e-8)
    return verts, faces, uvs, nrms


# ---------------------------------------------------------------------------
# 1. Cross-repo Aether & Fulgur bridge exact contract parity (real + strict double)
# ---------------------------------------------------------------------------


def test_aether_classical_ops_exact_upstream_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify wrappers match exact aether_geo C++20 signatures & return dicts (no KeyError/TypeError)."""
    verts, faces, uvs, nrms = _unit_cube()

    class _ExactAetherGeoStub:
        def generate_lod_chain(
            self,
            vertices: Any,
            faces_in: Any,
            *,
            lod_ratios: list[float],
            lod_screen_coverages: list[float],
        ) -> dict[str, Any]:
            assert len(lod_ratios) == len(lod_screen_coverages)
            return {
                "vertices": np.asarray(vertices, dtype=np.float64),
                "lods": [
                    {
                        "level_index": i,
                        "triangle_count": len(faces_in),
                        "local_geometric_error": 0.001 * i,
                        "screen_coverage": cov,
                        "acmr": 0.65,
                        "faces": np.asarray(faces_in, dtype=np.int64),
                    }
                    for i, cov in enumerate(lod_screen_coverages)
                ],
            }

        def select_lod_level(
            self,
            lod_errors: list[float],
            distance: float,
            *,
            world_scale: float = 1.0,
            screen_height: float = 1080.0,
            fov_y_rad: float = 0.785398,
            error_threshold_px: float = 1.0,
            lod_bias: float = 0.0,
            hysteresis_ratio: float = 0.15,
            fade_band_width: float = 0.2,
            previous_lod: int = 0,
            min_lod: int = 0,
            max_lod: int = 255,
            force_lod0: bool = False,
        ) -> dict[str, Any]:
            _ = (
                distance,
                world_scale,
                screen_height,
                fov_y_rad,
                error_threshold_px,
                lod_bias,
                hysteresis_ratio,
                fade_band_width,
                previous_lod,
                min_lod,
                max_lod,
                force_lod0,
            )
            return {
                "selected_lod": 1 if len(lod_errors) > 1 else 0,
                "fade_factor": 1.0,
                "projected_errors_px": [e * 100.0 for e in lod_errors],
            }

        def compute_mikktspace_tangents(
            self,
            vertices_in: Any,
            normals_in: Any,
            uvs_in: Any,
            faces_in: Any,
            *,
            angular_threshold_deg: float = 180.0,
            split_uv_seams: bool = True,
        ) -> dict[str, Any]:
            _ = (normals_in, uvs_in, angular_threshold_deg, split_uv_seams)
            nv = len(vertices_in)
            tan = np.zeros((nv, 4), dtype=np.float32)
            tan[:, 0] = 1.0
            tan[:, 3] = 1.0
            return {
                "tangents": tan,
                "faces": np.asarray(faces_in, dtype=np.int64),
                "source_vertex_map": np.arange(nv, dtype=np.int64),
                "split_vertex_count": 0,
            }

        def bake_high_to_low_pbr(
            self,
            high_glb_or_mesh: str,
            low_mesh_path: str,
            output_dir: str,
            *,
            width: int = 2048,
            height: int = 2048,
            gutter_px: int = 8,
            normal_convention: str = "opengl",
            use_mikktspace_tangents: bool = True,
            ao_sample_rays: int = 16,
            bake_height: bool = False,
        ) -> dict[str, Any]:
            from PIL import Image

            assert Path(high_glb_or_mesh).is_file()
            assert Path(low_mesh_path).is_file()
            _ = (gutter_px, normal_convention, ao_sample_rays, bake_height)
            out_p = Path(output_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            nrm_img = np.zeros((height, width, 4), dtype=np.uint8)
            nrm_img[..., 0] = 128
            nrm_img[..., 1] = 128
            nrm_img[..., 2] = 255
            nrm_img[..., 3] = 255
            nrm_path = out_p / "normal.png"
            Image.fromarray(nrm_img, mode="RGBA").save(nrm_path)
            return {
                "width": width,
                "height": height,
                "baked_texels": width * height,
                "missed_texels": 0,
                "used_mikktspace_tangents": use_mikktspace_tangents,
                "baked_maps": {"tangent_normal": str(nrm_path)},
            }

        def bevel_creases(
            self,
            vertices_in: Any,
            faces_in: Any,
            *,
            chamfer_width_m: float = 0.002,
            crease_angle_deg: float = 40.0,
            normals: Any = None,
            uvs: Any = None,
            reject_self_intersecting: bool = True,
        ) -> dict[str, Any]:
            assert reject_self_intersecting is True
            _ = (chamfer_width_m, crease_angle_deg, normals, uvs)
            return {"vertices": vertices_in, "faces": faces_in}

    monkeypatch.setattr(
        "synapse.bridge.aether_classical_ops.get_aether_geo", lambda: _ExactAetherGeoStub()
    )

    lods = native_generate_lod_chain(
        verts, faces, lod_ratios=(1.0, 0.5), lod_screen_coverages=(1.0, 0.5)
    )
    assert lods is not None and len(lods) == 2
    assert lods[0]["level_index"] == 0 and lods[0]["vertices"].shape == verts.shape

    sel = native_select_lod_level([0.0, 0.01, 0.05], 5.0)
    assert sel is not None and sel["selected_lod"] == 1

    mikk = native_compute_mikktspace_tangents(verts, nrms, uvs, faces)
    assert mikk is not None
    assert mikk["vertices"].shape == verts.shape
    assert mikk["tangents"].shape == (len(verts), 4)

    baked = native_bake_high_to_low_pbr(verts, faces, uvs, verts, faces, resolution=64)
    assert baked is not None and baked["baked_texels"] == 64 * 64
    assert baked["tangent_normal"].shape == (64, 64, 3)

    bev = native_bevel_creases(verts, faces)
    assert bev is not None and bev[0].shape == verts.shape

    # Texture extractor must succeed cleanly with real aether_geo
    wn_views = np.zeros((1, 16, 16, 3), dtype=np.float32)
    wn_views[..., 2] = 1.0
    uv_views = np.zeros((1, 16, 16, 2), dtype=np.float32)
    ts_map = bake_uv_normal_map(
        wn_views,
        uv_views,
        resolution=16,
        low_vertices=verts,
        low_faces=faces,
        low_uvs=uvs,
        high_vertices=verts,
        high_faces=faces,
    )
    assert ts_map.shape == (16, 16, 3) and np.all(np.isfinite(ts_map))


def test_fulgur_bridge_exact_upstream_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fulgur_bridge matches exact fulgur.headless and fulgur.physics_verify contracts."""
    from dataclasses import dataclass, field
    from enum import Enum

    class _AovKind(Enum):
        STAGE1_LINEAR_DEPTH = 1
        STAGE3_SHADING_NORMAL = 3
        STAGE4_ALBEDO_ORM = 4

    @dataclass(frozen=True)
    class _MultiviewCameraSpec:
        view_id: str = "view_0"
        position: tuple[float, float, float] = (0.0, 1.0, 2.5)
        target: tuple[float, float, float] = (0.0, 0.5, 0.0)
        up: tuple[float, float, float] = (0.0, 1.0, 0.0)
        yfov_rad: float = 0.78539816339
        znear: float = 0.05
        zfar: float = 100.0

    @dataclass(frozen=True)
    class _MultiviewFrameAovs:
        view_id: str
        width: int
        height: int
        ldr_rgba8: bytes
        aovs_rgba32f: dict[Any, memoryview] = field(default_factory=dict)

    def _render_mv(
        dev: Any, scene: Any, cameras: list[Any], *, width: int = 512, height: int = 512
    ) -> list[Any]:
        _ = (dev, scene)
        ldr = np.full((height, width, 4), 200, dtype=np.uint8).tobytes()
        depth_buf = np.full((height, width, 4), 2.5, dtype=np.float32).tobytes()
        nrm_buf = np.full((height, width, 4), 0.5, dtype=np.float32).tobytes()
        orm_buf = np.full((height, width, 4), 0.4, dtype=np.float32).tobytes()
        return [
            _MultiviewFrameAovs(
                view_id=c.view_id,
                width=width,
                height=height,
                ldr_rgba8=ldr,
                aovs_rgba32f={
                    _AovKind.STAGE1_LINEAR_DEPTH: memoryview(depth_buf),
                    _AovKind.STAGE3_SHADING_NORMAL: memoryview(nrm_buf),
                    _AovKind.STAGE4_ALBEDO_ORM: memoryview(orm_buf),
                },
            )
            for c in cameras
        ]

    @dataclass(frozen=True)
    class _KinematicEquilibriumConfig:
        ground_plane_y_m: float = 0.0
        max_ground_clearance_m: float = 0.02
        max_ground_penetration_m: float = 0.005
        gravity_y_mps2: float = -9.81
        step_dt_sec: float = 1.0 / 60.0
        relaxation_steps: int = 10
        max_mean_displacement_m: float = 0.05

    @dataclass(frozen=True)
    class _KinematicEquilibriumReport:
        min_vertex_y_m: float
        signed_ground_offset_m: float
        mean_relaxation_disp_m: float
        max_relaxation_disp_m: float
        equilibrium_score: float
        self_intersection_count: int
        floating_violation: bool
        penetration_violation: bool
        passed: bool

    def _verify_eq(
        positions_xyz: list[float],
        triangle_indices: list[int] | None = None,
        *,
        pinned_vertices: list[int] | None = None,
        config: _KinematicEquilibriumConfig | None = None,
    ) -> _KinematicEquilibriumReport:
        _ = (pinned_vertices, config)
        # Must receive flat 1D float/int sequences!
        assert isinstance(positions_xyz, list) and all(isinstance(x, float) for x in positions_xyz)
        if triangle_indices is not None:
            assert isinstance(triangle_indices, list) and all(
                isinstance(x, int) for x in triangle_indices
            )
        ys = positions_xyz[1::3]
        min_y = min(ys)
        floating = min_y > 0.02
        return _KinematicEquilibriumReport(
            min_vertex_y_m=min_y,
            signed_ground_offset_m=min_y,
            mean_relaxation_disp_m=0.001,
            max_relaxation_disp_m=0.002,
            equilibrium_score=0.0 if floating else 0.99,
            self_intersection_count=0,
            floating_violation=floating,
            penetration_violation=False,
            passed=not floating,
        )

    fake_fulgur = types.ModuleType("fulgur")
    fake_headless = types.ModuleType("fulgur.headless")
    fake_headless.MultiviewCameraSpec = _MultiviewCameraSpec  # type: ignore[attr-defined]
    fake_headless.render_multiview_pbr_aovs = _render_mv  # type: ignore[attr-defined]
    fake_phys = types.ModuleType("fulgur.physics_verify")
    fake_phys.KinematicEquilibriumConfig = _KinematicEquilibriumConfig  # type: ignore[attr-defined]
    fake_phys.verify_kinematic_ground_contact_and_equilibrium = _verify_eq  # type: ignore[attr-defined]

    class _DummyCtx:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._device = object()

        def __enter__(self) -> _DummyCtx:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("synapse.bridge.fulgur_bridge.FulgurHeadlessAovProvider", _DummyCtx)
    monkeypatch.setitem(sys.modules, "fulgur", fake_fulgur)
    monkeypatch.setitem(sys.modules, "fulgur.headless", fake_headless)
    monkeypatch.setitem(sys.modules, "fulgur.physics_verify", fake_phys)

    frames = render_multiview_pbr_aovs_via_fulgur(
        object(),
        [{"eye": (0.0, 1.0, 2.5), "fov_y_deg": 45.0}],
        width=8,
        height=8,
    )
    assert len(frames) == 1
    assert frames[0]["beauty_rgba"].shape == (8, 8, 4)
    assert frames[0]["linear_depth_m"].shape == (8, 8)
    assert np.allclose(frames[0]["linear_depth_m"], 2.5)

    verts, faces, _, _ = _unit_cube()
    rep = verify_ground_contact_and_equilibrium_via_fulgur(verts, faces)
    assert rep["passed"] is True and rep["is_floating"] is False

    rep_float = verify_ground_contact_and_equilibrium_via_fulgur(
        verts + np.array([0.0, 1.0, 0.0], dtype=np.float32), faces
    )
    assert rep_float["passed"] is False and rep_float["is_floating"] is True


# ---------------------------------------------------------------------------
# 2. Real native extension execution (when compiled aether_geo / aether_animation installed)
# ---------------------------------------------------------------------------


def test_real_native_aether_extensions_when_installed() -> None:
    """When real compiled aether_geo / aether_animation are present, exercise EVERY wrapper live."""
    try:
        import aether_geo  # type: ignore[import-not-found]
    except ImportError:
        pytest.skip("compiled aether_geo not installed in this environment")
    _ = aether_geo
    verts, faces, uvs, nrms = _unit_cube()
    lods = native_generate_lod_chain(
        verts, faces, lod_ratios=(1.0, 0.5), lod_screen_coverages=(1.0, 0.5)
    )
    assert lods is not None and len(lods) >= 1
    assert lods[0]["vertices"].ndim == 2 and lods[0]["faces"].ndim == 2

    sel = native_select_lod_level([0.0, 0.01, 0.05], 4.0)
    assert sel is not None and isinstance(sel["selected_lod"], int)

    mikk = native_compute_mikktspace_tangents(verts, nrms, uvs, faces)
    assert (
        mikk is not None
        and mikk["tangents"].shape[1] == 4
        and len(mikk["vertices"]) == len(mikk["tangents"])
    )

    baked = native_bake_high_to_low_pbr(verts, faces, uvs, verts, faces, resolution=64)
    assert baked is not None and baked["width"] == 64 and baked["height"] == 64
    assert baked["baked_texels"] > 0 and baked["tangent_normal"].shape == (64, 64, 3)
    baked_small = native_bake_high_to_low_pbr(verts, faces, uvs, verts, faces, resolution=16)
    assert baked_small is not None and baked_small["tangent_normal"].shape == (16, 16, 3)

    try:
        import aether_animation  # type: ignore[import-not-found]
    except ImportError:
        return
    _ = aether_animation
    jp = np.zeros((10, 22, 3), dtype=np.float32)
    jp[:, 0, 1] = 0.9
    jp[:, 1, 1] = 0.85
    jp[:, 4, 1] = 0.45
    jp[:, 10, 1] = 0.01
    jp[:, 2, 1] = 0.85
    jp[:, 5, 1] = 0.45
    jp[:, 11, 1] = 0.01
    ik_res = run_pipeline_b_mocap_and_zero_slip_ik(joint_positions=jp, fps=30.0)
    assert ik_res["ik_backend"] == "aether_animation_cpp20"
    assert np.isfinite(ik_res["max_foot_slip_cm_s"])


# ---------------------------------------------------------------------------
# 3. Color round-trip, FGPP projection, and render-farm native JobBundle parity
# ---------------------------------------------------------------------------


def test_blend_identity_roundtrip_and_aces_inf() -> None:
    """Identity optical_increment_composite must preserve highlights > 0.8 via matched bounded pair."""
    x = np.linspace(0.0, 0.99, 32, dtype=np.float64)
    rt = soft_knee_bounded_forward_tonemap(soft_knee_bounded_inverse_tonemap(x))
    assert np.allclose(rt, x, atol=1e-10)
    assert float(soft_knee_bounded_forward_tonemap(np.array([np.inf]))[0]) == 1.0

    # Identity composite with zero shadow/caustics must preserve bright pixels (>0.8)
    frame = np.full((1, 8, 8, 3), 0.95, dtype=np.float32)
    cid = np.ones((1, 8, 8), dtype=np.uint32)
    out = composite_optical_increments(
        frame, frame, cid, contact_shadow_map=None, caustics_map=None
    )
    assert float(np.max(np.abs(out - frame))) < 1e-4


def test_fgpp_high_far_near_opengl_not_misclassified() -> None:
    """High far/near OpenGL projection (near=0.01, far=25000) must NOT be misclassified as Vulkan."""
    n, f = 0.01, 25000.0
    gl_proj = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -(f + n) / (f - n), -2.0 * f * n / (f - n)],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert CameraConvention.detect(gl_proj) == CameraConvention.OPENGL

    # Unflipped Vulkan RH_ZO disambiguated via z_near_meters in load_metadata
    vk_proj = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -f / (f - n), -f * n / (f - n)],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert CameraConvention.detect(vk_proj, z_near_hint=n) == CameraConvention.VULKAN_RH_ZO
    _ = FGPPFrame


def test_render_farm_native_job_bundle_all_40_stages_parse_cleanly() -> None:
    """Native synapse.job_bundle.v1.0 without top-level closure_type parses ALL 40 stages & preserves params."""
    stages = get_registered_stages()
    assert len(stages) >= 40
    for stage_name in sorted(stages):
        raw = {
            "schema_version": "synapse.job_bundle.v1.0",
            "job_id": f"job-{stage_name}",
            "stage": stage_name,
            "inputs": {"scene_ref": "https://minio.local/scene.glb?X-Amz-Signature=ok"},
            "params": {"frame": 1, "gpu_index": 0, "custom_flag": True},
        }
        assert "closure_type" not in raw
        manifest = BundleManifest(**raw)
        assert manifest.stage == stage_name
        assert manifest.params["custom_flag"] is True


# ---------------------------------------------------------------------------
# 4. Anti-cheat bypass closures, WGP fallback schema, CLI wiring, Worker IPC
# ---------------------------------------------------------------------------


def test_anticheat_closures_recon_reward_motion_physics_provenance() -> None:
    verts, faces, _, _ = _unit_cube()

    # 1. ReconBench _measure_cross_renderer_iou must NEVER return fake 1.0 in CPU mode
    assert _measure_cross_renderer_iou(verts, faces, None, [], strict_real=False) is None
    with pytest.raises(BackendUnavailableError):
        _measure_cross_renderer_iou(verts, faces, None, [], strict_real=True)

    # 2. CompositeRewardModel strict_real quadforge_tridomain rejects irrelevant partial metrics
    rm = CompositeRewardModel(
        CompositeRewardConfig(reward_profile="quadforge_tridomain", strict_real=True)
    )
    with pytest.raises(RewardHackingError):
        rm.evaluate({"metrics": {"dummy": 1.0}})
    with pytest.raises(RewardHackingError):
        rm.evaluate_group([{"metrics": {"dummy": 1.0}}], strict_real=True)

    # 3. MotionBench strict_real blocks D01, D02, and Tier-F early returns
    for cid, tier in (("D01", "tier_d"), ("D02", "tier_d"), ("F01", "tier_f_multi_person")):
        clip = MotionBenchClip(
            clip_id=cid,
            name=cid,
            tier=tier,
            source_type="3d_render_gt",
            character_rig="humanoid_53",
            camera_mode="static",
            frame_count=12,
            fps=30.0,
            has_3d_gt=True,
            person_count=2 if cid == "F01" else 1,
        )
        with pytest.raises(BackendUnavailableError):
            _evaluate_clip(
                clip,
                mode="fast",
                backend="gvhmr",
                data_dir=None,
                hero_rigs_dir=None,
                policy=MotionBenchGatePolicy(),
                strict_real=True,
            )

    # 4. AnalyticalPhysicsEvaluator catches partial-horizon sustained hover (1 grounded + 23 hovering)
    joints = np.zeros((24, 16, 3), dtype=np.float64)
    joints[:, 0, 1] = 0.9
    joints[0, 12, 1] = 0.01
    joints[0, 15, 1] = 0.01
    joints[1:, 12, 1] = 1.5  # hovering 1.5 m for 23 frames with zero gravity accel!
    joints[1:, 15, 1] = 1.5
    ev = AnalyticalPhysicsEvaluator()
    phys_res = ev.evaluate(skeleton=joints)
    assert phys_res.passed is False
    assert any("levitating" in r.lower() for r in phys_res.failure_reasons)

    # 5. Provenance guard recurses into nested dicts & string values, and DINOv2 calls it
    with pytest.raises(BackendUnavailableError):
        assert_real_pbr_for_perceptual_judge({"meta": {"renderer_fidelity": "preview_sw"}})
    with pytest.raises(BackendUnavailableError):
        assert_real_pbr_for_perceptual_judge({"front": "file:///tmp/software_clay.png"})
    img = np.zeros((8, 8, 3), dtype=np.float32)
    with pytest.raises(BackendUnavailableError):
        dino_cosine_sim_with_meta(
            img,
            img,
            strict_neural_features=True,
            provenance_meta={"meta": {"provenance": "software_clay_tier_s"}},
        )

    # 6. Ortho clay pole elevation_deg=90 does not collapse to NaN/0-vector
    img_pole, msk_pole = rasterize_turntable_shaded_depth(
        verts, faces, azimuth_deg=0.0, elevation_deg=90.0, grid_size=16
    )
    assert np.all(np.isfinite(img_pole)) and bool(np.any(msk_pole))


def test_hybrid_pipelines_cli_commercial_gate_and_wgp_fallback_schema(tmp_path: Path) -> None:
    # 1. Pipeline A commercial_only=True rejects non-allowlisted model (fail-closed)
    verts, faces, _, _ = _unit_cube()
    with pytest.raises(ContractValidationError):
        run_pipeline_a_recon_and_classical_post(
            asset_id="a1",
            model_id="hunyuan3d",
            ai_generator_fn=lambda: (verts, faces),
            commercial_only=True,
        )
    assert DRIVE_COMMERCIAL_WEIGHT_CATALOG["gnm_v3"]["spdx_license"] == "Apache-2.0"
    assert DRIVE_COMMERCIAL_WEIGHT_CATALOG["gnm_v3"]["drive_relpath"] == "google/gnm-v3"
    assert (
        DRIVE_COMMERCIAL_WEIGHT_CATALOG["marigold_iid"]["drive_relpath"]
        == "texture_gen/marigold_iid"
    )

    # 2. CLI wiring: synapse worker pipelines --resolve wgp_geo_direct --json
    rc = main_synapse(["worker", "pipelines", "--resolve", "wgp_geo_direct", "--json"])
    assert rc == 0

    # 3. Fallback WGP GLB produces schema-valid EXT_wgp_affordance
    bp = WgpGeoBlueprint(
        blueprint_id="wave_r_box",
        category="prop",
        metric_bbox_m=(0.4, 0.4, 0.4),
        parts=[
            GeoPart(
                part_id="body",
                domain_category="rigid_prop",
                operator=PrimOp(kind="box", size_m=(0.4, 0.4, 0.4)),
                sockets=[
                    GeoSocket(
                        socket_name="socket_top",
                        kind="rigid_mount",
                        radius_m=0.02,
                        local_position_m=(0.0, 0.4, 0.0),
                        local_normal=(0.0, 1.0, 0.0),
                    )
                ],
            )
        ],
    )
    glb_path = tmp_path / "wave_r_box.glb"
    comp = compile_wgp_geo_blueprint(bp, export_glb_path=glb_path, prefer_native_worker=False)
    assert comp is not None and glb_path.is_file()
    raw = glb_path.read_bytes()
    json_len = int.from_bytes(raw[12:16], "little")
    doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    root_aff = doc["extensions"]["EXT_wgp_affordance"]
    assert root_aff["wgp_version"] == "2.0.0"
    assert root_aff["model_id"] == "wave_r_box"
    assert "proxy_colliders" in root_aff and len(root_aff["proxy_colliders"]) >= 1
    assert (
        "supported_verbs" in root_aff and "verbs" not in root_aff and "bbox_meters" not in root_aff
    )

    # 4. Gravity inversion all-fixed vertices produces finite shift (no NaN)
    rest_v, tets, _, zones = build_soft_tissue_phantom_tet_mesh(nx=1, ny=1, nz=1)
    all_fixed = np.ones(len(rest_v), dtype=bool)
    res_g = invert_gravity_rest_pose(
        rest_v,
        tets,
        all_fixed,
        zones,
        GravityInversionConfig(max_iterations=2),
    )
    assert np.all(np.isfinite(res_g.rest_positions))


def test_trellis2_worker_security_and_specs_registration() -> None:
    from dervgen_serving._adapters.couture import CoutureSynthAdapter
    from dervgen_serving._studio._worker_specs import RFC0116_WORKER_SPECS
    from dervgen_serving._studio.security import _RECON_MODEL_SPECS

    assert _RECON_MODEL_SPECS["trellis2"].native_module == "trellis2.pipelines"
    assert _RECON_MODEL_SPECS["trellis2"].pipeline_attr == "Trellis2ImageTo3DPipeline"
    assert "trellis2" in RFC0116_WORKER_SPECS
    assert callable(getattr(CoutureSynthAdapter, "_invoke_couture_worker", None))
