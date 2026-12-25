"""Tests for M47-M48: C++ IK bridge, Slang AD dispatch, USD/OpenPBR, 3DGS, and E6."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
from synapse.bridge.aether_bridge import (
    has_aether_animation,
    has_aether_compress,
    reset_aether_cache,
)
from synapse.cli import main as cli_main
from synapse.errors import (
    BackendUnavailableError,
    CircuitBreakerError,
    QualityGateError,
)
from synapse.inspect.jev_critic import MockJevTransport, VisualJevCritic
from synapse.mocap.kinematics import solve_zero_slip_ik, validate_foot_slide_gate
from synapse.recon.delight import blend_multiview_seams
from synapse.recon.gs_quantizer import (
    GaussianSplatCloud,
    dequantize_3dgs,
    quantize_3dgs,
)
from synapse.recon.loop import (
    ClosedLoopRunner,
    FulgurSlangADRendererAdapter,
    InverseOptimConfig,
    SlangADGradientResult,
    create_inverse_optimizer,
    verify_slang_ad_gradient_finite_diff,
)
from synapse.recon.pipeline import ReconPipeline
from synapse.recon.types import MeshGeometry, MocapKinematics
from synapse.recon.usd_packager import build_rfc0058_usda, validate_usd_package


def test_pr197_ik_bridge_and_neg_gates() -> None:
    """PR-197 + NEG-100-08/09: native IK delegation, fail-closed missing, and slip > 0.5cm gate."""
    reset_aether_cache()

    t_len = 6
    positions = np.zeros((t_len, 9, 3), dtype=np.float32)
    positions[:, 1] = [0.0, 0.9, 0.0]  # left hip
    positions[:, 4] = [0.0, 0.45, 0.05]  # left knee
    positions[:, 7] = [0.0, 0.02, 0.0]  # left foot
    positions[:, 2] = [0.2, 0.9, 0.0]  # right hip
    positions[:, 5] = [0.2, 0.45, 0.05]  # right knee
    positions[:, 8] = [0.2, 0.02, 0.0]  # right foot
    # Inject small sliding within hip reach
    for t in range(1, t_len):
        positions[t, 7, 0] = 0.004 * t
    contacts = np.ones((t_len, 2), dtype=np.float32)

    # NEG-100-08: backend="native" without aether_animation MUST fail closed with exit 30
    with mock.patch("synapse.bridge.aether_bridge.get_aether_animation", return_value=None):
        assert has_aether_animation() is False
        with pytest.raises(BackendUnavailableError) as e30:
            solve_zero_slip_ik({"joint_positions": positions}, contacts, backend="native")
        assert e30.value.exit_code == 30

    # Inject mock aether_animation module and verify parity + ik_backend telemetry
    calls: list[int] = []

    class _MockAnimMod:
        @staticmethod
        def solve_two_bone_ik(
            hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray, target: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            calls.append(1)
            from synapse.mocap.kinematics import solve_two_bone_ik

            return solve_two_bone_ik(hip, knee, ankle, target)

    with mock.patch.dict(
        sys.modules,
        {"aether_animation": _MockAnimMod(), "aether.animation": _MockAnimMod()},
    ):
        reset_aether_cache()
        assert has_aether_animation() is True
        solved = solve_zero_slip_ik(
            {"joint_positions": positions},
            contacts,
            backend="native",
            strict_slip_gate=True,
        )
        assert len(calls) > 0
        assert solved["telemetry"]["ik_backend"] == "aether_animation"
        assert solved["telemetry"]["max_foot_slide_cm"] <= 0.5
    reset_aether_cache()

    # NEG-100-09: > 0.5 cm sliding fails strict gate with ExitCode 40
    with pytest.raises(QualityGateError) as e40:
        validate_foot_slide_gate(0.75, max_foot_slide_cm=0.5)
    assert e40.value.exit_code == 40

    # Unreachable hip displacement causing post-IK ankle drift > 0.5 cm triggers exit 40
    unreach = np.copy(positions)
    unreach[2:, 1, 0] = 5.0  # hip flies 5 m away so leg cannot reach anchor
    unreach[2:, 4, 0] = 5.0
    unreach[2:, 7, 0] = 5.0
    with pytest.raises(QualityGateError) as e40_ik:
        solve_zero_slip_ik(
            {"joint_positions": unreach},
            contacts,
            backend="python",
            strict_slip_gate=True,
            max_foot_slide_cm=0.5,
        )
    assert e40_ik.value.exit_code == 40


def test_pr198_slang_ad_dispatch_and_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """PR-198: FulgurSlangADRendererAdapter fails closed (exit 30) when missing and works when wired."""
    import sys

    rng = np.random.default_rng(198)
    frames = rng.uniform(0.2, 0.8, (5, 16, 16, 3)).astype(np.float32)
    normals = np.zeros((5, 16, 16, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    uv_maps = np.zeros((5, 16, 16, 2), dtype=np.float32)
    u = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    v = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    uv_maps[..., 0] = u[None, None, :]
    uv_maps[..., 1] = v[None, :, None]

    # Missing fulgur.diff_raster fails closed with BackendUnavailableError (exit 30)
    monkeypatch.setitem(sys.modules, "fulgur.diff_raster", None)
    with pytest.raises(BackendUnavailableError) as e30:
        create_inverse_optimizer(
            InverseOptimConfig(renderer_backend="fulgur_slang_ad", strict_backend=True)
        )
    assert e30.value.exit_code == 30

    adapter = FulgurSlangADRendererAdapter()
    with pytest.raises(BackendUnavailableError) as e30_run:
        adapter.optimize_material_from_video(frames, normals, uv_maps)
    assert e30_run.value.exit_code == 30

    # Inject Slang AD backend and run ClosedLoopRunner
    class _StubSlangBackend:
        @staticmethod
        def render_and_grad(
            albedo: np.ndarray,
            obs_frames: np.ndarray,
            nrms: np.ndarray,
            uvs: np.ndarray,
            l_dirs: np.ndarray,
        ) -> np.ndarray:
            _ = (nrms, uvs, l_dirs)
            target_mean = np.mean(obs_frames, axis=(0, 1, 2))
            return 2.0 * (albedo - target_mean[None, None, :])

    runner = ClosedLoopRunner(
        optim_config=InverseOptimConfig(
            renderer_backend="fulgur_slang_ad",
            max_iterations=8,
            learning_rate=0.25,
            texture_resolution=16,
            strict_backend=True,
        )
    )
    res = runner.run(frames, normals, uv_maps, slang_backend=_StubSlangBackend())
    assert res.inverse_result.backend_used == "fulgur_slang_ad"
    assert res.inverse_result.used_slang_kernel is None
    assert res.inverse_result.execution_device == "injected_mock"
    assert res.to_dict()["inverse_backend"] == "fulgur_slang_ad"


@pytest.mark.external_data
def test_ru04_fulgur_diff_raster_wire_and_live_execution() -> None:
    """PR-RU04b: Wire FulgurSlangADRendererAdapter to real fulgur.diff_raster when available."""
    import importlib

    try:
        dr_mod = importlib.import_module("fulgur.diff_raster")
        loader = importlib.import_module("fulgur._loader")
        loader.get_c_library()
    except (ImportError, OSError, RuntimeError):
        pytest.skip("fulgur.diff_raster native C-ABI library not present in current env")

    _ = dr_mod
    rng = np.random.default_rng(404)
    res_sz = 8
    gt_albedo = np.zeros((res_sz, res_sz, 3), dtype=np.float32)
    gt_albedo[..., 0] = 0.75
    gt_albedo[..., 1] = 0.35
    gt_albedo[..., 2] = 0.25
    _ = rng

    n_views = 3
    light_dirs = np.array(
        [[0.0, 0.0, 1.0], [0.3, 0.0, 0.953939], [-0.25, 0.25, 0.935414]],
        dtype=np.float32,
    )
    normals = np.zeros((n_views, res_sz, res_sz, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    u = np.linspace(0.0, 1.0, res_sz, dtype=np.float32)
    v = np.linspace(0.0, 1.0, res_sz, dtype=np.float32)
    uv_maps = np.zeros((n_views, res_sz, res_sz, 2), dtype=np.float32)
    uv_maps[..., 0] = u[None, None, :]
    uv_maps[..., 1] = v[None, :, None]
    frames = np.zeros((n_views, res_sz, res_sz, 3), dtype=np.float32)
    for k in range(n_views):
        frames[k] = gt_albedo * float(light_dirs[k, 2])

    cfg = InverseOptimConfig(
        renderer_backend="fulgur_slang_ad",
        max_iterations=40,
        learning_rate=0.5,
        tv_weight=0.0,
        convergence_threshold=1e-4,
        texture_resolution=res_sz,
        strict_backend=True,
    )
    adapter = create_inverse_optimizer(cfg)
    assert isinstance(adapter, FulgurSlangADRendererAdapter)
    out = adapter.optimize_material_from_video(frames, normals, uv_maps, light_dirs=light_dirs)
    assert out.backend_used == "fulgur_slang_ad"
    assert out.used_slang_kernel is False
    assert out.execution_device == "cpu_cpp_f64"
    assert out.converged is True
    assert out.psnr_after_db > out.psnr_before_db + 10.0


def test_pr027_21_slang_ad_gradient_and_fd_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """PR-027-21 / G027-11: evaluate_loss_and_gradient fail-closed + central FD parity < 1e-4."""
    rng = np.random.default_rng(2721)
    res = 6
    n_views = 3
    albedo = rng.uniform(0.15, 0.85, (res, res, 3)).astype(np.float32)
    frames = rng.uniform(0.1, 0.9, (n_views, res, res, 3)).astype(np.float32)
    normals = np.zeros((n_views, res, res, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    u = np.linspace(0.0, 1.0, res, dtype=np.float32)
    v = np.linspace(0.0, 1.0, res, dtype=np.float32)
    uv_maps = np.zeros((n_views, res, res, 2), dtype=np.float32)
    uv_maps[..., 0] = u[None, None, :]
    uv_maps[..., 1] = v[None, :, None]
    light_dirs = np.array(
        [[0.0, 0.0, 1.0], [0.2, 0.1, 0.974679], [-0.15, 0.25, 0.956556]],
        dtype=np.float32,
    )
    mask = np.ones((n_views, res, res), dtype=np.float32)

    monkeypatch.setitem(sys.modules, "fulgur.diff_raster", None)
    unwired = FulgurSlangADRendererAdapter(InverseOptimConfig(texture_resolution=res))
    with pytest.raises(BackendUnavailableError) as e30:
        unwired.evaluate_loss_and_gradient(albedo, frames, normals, uv_maps, light_dirs=light_dirs)
    assert e30.value.exit_code == 30

    class _ExactDiffRasterKernel:
        """Exact analytical evaluator mirroring diff_raster_residual_pass.slang."""

        @staticmethod
        def evaluate_loss_and_gradient(
            alb: np.ndarray,
            obs: np.ndarray,
            nrm: np.ndarray,
            uvs: np.ndarray,
            l_dirs: np.ndarray,
            config: InverseOptimConfig,
            mask: np.ndarray | None = None,
        ) -> SlangADGradientResult:
            _ = uvs
            ndotl = np.clip(np.einsum("vhwc,vc->vhw", nrm, l_dirs), 0.05, 1.0).astype(np.float64)
            m = np.ones_like(ndotl) if mask is None else np.clip(mask.astype(np.float64), 0.0, 1.0)
            alb_f64 = alb.astype(np.float64)
            pred = alb_f64[None, ...] * ndotl[..., None]
            diff = (pred - obs.astype(np.float64)) * m[..., None]
            inv_n = 1.0 / float(obs.size)
            loss = float(np.sum(diff * diff) * inv_n)
            grad = np.sum(
                2.0 * inv_n * (m * m * ndotl)[..., None] * (pred - obs.astype(np.float64)), axis=0
            )
            if config.tv_weight > 0.0 and res >= 2:
                inv_tv = float(config.tv_weight) / float(res * res * 3)
                dx = alb_f64[:, 1:, :] - alb_f64[:, :-1, :]
                dy = alb_f64[1:, :, :] - alb_f64[:-1, :, :]
                loss += inv_tv * float(np.sum(dx * dx) + np.sum(dy * dy))
                grad[:, 1:, :] += 2.0 * inv_tv * dx
                grad[:, :-1, :] -= 2.0 * inv_tv * dx
                grad[1:, :, :] += 2.0 * inv_tv * dy
                grad[:-1, :, :] -= 2.0 * inv_tv * dy
            return SlangADGradientResult(
                loss=loss,
                albedo_grad=grad.astype(np.float32),
                used_slang_kernel=True,
                execution_device="slang_cpu_cpp",
                has_non_finite=False,
            )

    cfg = InverseOptimConfig(
        renderer_backend="fulgur_slang_ad",
        texture_resolution=res,
        tv_weight=0.002,
        strict_backend=True,
    )
    adapter = create_inverse_optimizer(cfg, slang_backend=_ExactDiffRasterKernel())
    assert isinstance(adapter, FulgurSlangADRendererAdapter)

    single = adapter.evaluate_loss_and_gradient(
        albedo, frames, normals, uv_maps, light_dirs=light_dirs, mask=mask
    )
    assert single.has_non_finite is False
    assert np.all(np.isfinite(single.albedo_grad))
    assert single.execution_device == "slang_cpu_cpp"
    assert single.execution_device != "slang_gpu_spirv"

    stats = verify_slang_ad_gradient_finite_diff(
        adapter,
        albedo,
        frames,
        normals,
        uv_maps,
        light_dirs=light_dirs,
        eps=1e-3,
        mask=mask,
    )
    assert stats["non_finite_count"] == 0.0
    assert stats["checked_components"] >= 12.0
    assert stats["max_abs_err"] < 1e-4, f"FD abs err too high: {stats}"
    assert stats["max_rel_err"] < 1e-4, f"FD rel err too high: {stats}"


def test_pr027_21_render_and_grad_tv_parity_and_nan_guard() -> None:
    """PR-027-21 hardening: render_and_grad TV parity, NaN recomputation, and mask forwarding."""
    rng = np.random.default_rng(2722)
    res = 4
    n_views = 3
    albedo = rng.uniform(0.45, 0.85, (res, res, 3)).astype(np.float32)
    frames = rng.uniform(0.05, 0.25, (n_views, res, res, 3)).astype(np.float32)
    normals = np.zeros((n_views, res, res, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    u = np.linspace(0.0, 1.0, res, dtype=np.float32)
    v = np.linspace(0.0, 1.0, res, dtype=np.float32)
    uv_maps = np.zeros((n_views, res, res, 2), dtype=np.float32)
    uv_maps[..., 0] = u[None, None, :]
    uv_maps[..., 1] = v[None, :, None]
    light_dirs = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_views, 1))
    mask = np.ones((n_views, res, res), dtype=np.float32)

    class _PhotometricOnlyRenderAndGrad:
        """Exposes only render_and_grad() without TV; adapter must add matching TV grad."""

        @staticmethod
        def render_and_grad(
            alb: np.ndarray,
            obs: np.ndarray,
            nrm: np.ndarray,
            uvs: np.ndarray,
            l_dirs: np.ndarray,
        ) -> np.ndarray:
            _ = (nrm, uvs, l_dirs)
            inv_n = 1.0 / float(obs.size)
            diff = alb[None, ...].astype(np.float64) - obs.astype(np.float64)
            return np.sum(2.0 * inv_n * diff, axis=0).astype(np.float32)

    cfg = InverseOptimConfig(
        renderer_backend="fulgur_slang_ad",
        texture_resolution=res,
        tv_weight=0.01,
        strict_backend=True,
    )
    adapter = create_inverse_optimizer(cfg, slang_backend=_PhotometricOnlyRenderAndGrad())
    assert isinstance(adapter, FulgurSlangADRendererAdapter)
    stats = verify_slang_ad_gradient_finite_diff(
        adapter,
        albedo,
        frames,
        normals,
        uv_maps,
        light_dirs=light_dirs,
        eps=1e-3,
        mask=mask,
    )
    assert stats["non_finite_count"] == 0.0
    assert stats["max_abs_err"] < 1e-4, f"render_and_grad TV FD abs err >= 1e-4: {stats}"
    assert stats["max_rel_err"] < 1e-4, f"render_and_grad TV FD rel err >= 1e-4: {stats}"

    # Caller falsely marking has_non_finite=False alongside NaN gradient must be caught.
    class _DishonestNanBackend:
        @staticmethod
        def evaluate_loss_and_gradient(*args: Any, **kwargs: Any) -> SlangADGradientResult:
            _ = (args, kwargs)
            bad = np.zeros((res, res, 3), dtype=np.float32)
            bad[0, 0, 0] = np.nan
            return SlangADGradientResult(
                loss=0.1,
                albedo_grad=bad,
                used_slang_kernel=True,
                execution_device="slang_cpu_cpp",
                has_non_finite=False,
            )

    nan_adapter = create_inverse_optimizer(cfg, slang_backend=_DishonestNanBackend())
    assert isinstance(nan_adapter, FulgurSlangADRendererAdapter)
    nan_res = nan_adapter.evaluate_loss_and_gradient(
        albedo, frames, normals, uv_maps, light_dirs=light_dirs
    )
    assert nan_res.has_non_finite is True

    # Forward mask to optimize_albedo when present.
    captured: dict[str, Any] = {}

    class _MaskCapturingDiffRaster:
        class DiffRasterConfig:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        @staticmethod
        def optimize_albedo(
            obs: Any, nrm: Any, uvs: Any, l_dirs: Any, num_views: int, dr_cfg: Any, mask: Any = None
        ) -> SimpleNamespace:
            _ = (obs, nrm, uvs, l_dirs, num_views, dr_cfg)
            captured["mask"] = mask
            return SimpleNamespace(
                albedo_rgb=np.full((res * res * 3,), 0.4, dtype=np.float32),
                iterations_run=1,
                converged=True,
                used_slang_kernel=False,
            )

    mask_adapter = FulgurSlangADRendererAdapter(cfg, slang_backend=_MaskCapturingDiffRaster())
    mask_adapter.optimize_material_from_video(
        frames, normals, uv_maps, light_dirs=light_dirs, mask=mask
    )
    assert captured["mask"] is not None
    assert captured["mask"].size == n_views * res * res


def test_pr199_seam_blending_rfc0058_usd_and_jev_hitl(tmp_path: Path) -> None:
    """PR-199: DP Graph-Cut seam blend <= 2.0 ΔE00, RFC 0058 OpenUSD/OpenPBR/UsdSkel, JEV + HITL."""
    # Aligned views with small lighting offset -> DP seam cut ΔE00 <= 2.0
    v0 = np.full((24, 24, 3), 0.45, dtype=np.float32)
    v1 = np.full((24, 24, 3), 0.46, dtype=np.float32)
    blended, seam_de00 = blend_multiview_seams([v0, v1], feather_width=8)
    assert blended.shape == (24, 24, 3)
    assert seam_de00 <= 2.0

    # RFC 0058 OpenUSD + OpenPBR + UsdSkel export & strict disk-ref validation
    tex_file = tmp_path / "textures" / "albedo.png"
    tex_file.parent.mkdir(parents=True, exist_ok=True)
    tex_file.write_bytes(b"\x89PNG\r\n\x1a\nplaceholder")

    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    mesh = MeshGeometry(vertices=verts, faces=faces, normals=verts.copy(), uvs=uvs)
    kin = MocapKinematics(
        frame_count=2,
        joint_names=["root", "left_foot"],
        joint_positions=np.zeros((2, 2, 3), dtype=np.float32),
    )

    usda_path = build_rfc0058_usda(
        mesh,
        tmp_path,
        kinematics=kin,
        texture_paths={"albedo": tex_file},
    )
    val = validate_usd_package(usda_path, strict=True)
    assert val.valid is True
    assert val.has_usd_geom_mesh is True
    assert val.has_openpbr_material is True
    assert val.has_usd_skel is True
    assert val.missing_assets == []

    # JEV + 15-min HITL circuit breaker via ReconPipeline
    from synapse.render_core.procedural import ProceduralMeshType, generate_procedural_mesh

    sphere = generate_procedural_mesh(ProceduralMeshType.SPHERE)
    high_mesh = MeshGeometry(
        vertices=sphere.vertices.astype(np.float32),
        faces=sphere.faces.astype(np.int32),
        normals=sphere.normals.astype(np.float32) if sphere.normals is not None else None,
        uvs=sphere.uvs.astype(np.float32) if sphere.uvs is not None else None,
    )
    pipe = ReconPipeline(target_quad_faces=120, geometry_backend="python")
    frames = np.full((3, 32, 32, 3), 0.5, dtype=np.float32)

    critic = VisualJevCritic(MockJevTransport())
    ok_res = pipe.run(
        frames,
        initial_mesh=high_mesh,
        has_gen3d_highpoly=True,
        enable_jev_gate=True,
        jev_critic=critic,
        hitl_ledger_path=tmp_path / "hitl.json",
        elapsed_seconds_override=5.0,
    )
    assert "jev_inspection" in ok_res.telemetry
    assert ok_res.telemetry["jev_inspection"]["overall_quality_score"] >= 0.85

    with pytest.raises(CircuitBreakerError) as e40:
        pipe.run(
            frames,
            initial_mesh=high_mesh,
            has_gen3d_highpoly=True,
            enable_jev_gate=True,
            jev_critic=critic,
            hitl_ledger_path=tmp_path / "hitl.json",
            elapsed_seconds_override=950.0,
        )
    assert e40.value.exit_code == 40


def test_pr200_3dgs_quantizer_draco_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """PR-200: 3DGS compression >= 70%, ΔPSNR <= 0.5 dB, Draco exit 30, CLI compress-3dgs."""
    reset_aether_cache()
    n = 512
    rng = np.random.default_rng(200)
    rots = rng.normal(size=(n, 4)).astype(np.float32)
    rots /= np.maximum(np.linalg.norm(rots, axis=-1, keepdims=True), 1e-6)
    cloud = GaussianSplatCloud(
        xyz=rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32),
        sh_dc=rng.uniform(-0.8, 0.8, size=(n, 3)).astype(np.float32),
        sh_rest=rng.normal(0.0, 0.05, size=(n, 15, 3)).astype(np.float32),
        scales=rng.uniform(0.01, 0.08, size=(n, 3)).astype(np.float32),
        rotations=rots,
        opacities=rng.uniform(0.2, 0.98, size=(n,)).astype(np.float32),
    )

    quantized = quantize_3dgs(cloud, require_draco=False)
    assert quantized.metrics.compression_ratio >= 0.70
    assert quantized.metrics.psnr_delta_db <= 0.5
    assert quantized.metrics.recon_vs_orig_psnr_db >= 40.0

    decoded = dequantize_3dgs(quantized.blob)
    assert decoded.num_gaussians == n
    assert decoded.sh_band_count == 15
    assert decoded.to_fulgur_desc_dict()["sh_degree"] == 3

    # require_draco=True must fail closed with exit 30 when aether_compress absent
    with mock.patch("synapse.bridge.aether_bridge.get_aether_compress", return_value=None):
        assert has_aether_compress() is False
        with pytest.raises(BackendUnavailableError) as e30:
            quantize_3dgs(cloud, require_draco=True)
        assert e30.value.exit_code == 30

    # CLI compress-3dgs --json
    npz_path = tmp_path / "splats.npz"
    out_s3dgs = tmp_path / "splats.s3dgs"
    np.savez(
        npz_path,
        xyz=cloud.xyz,
        sh_dc=cloud.sh_dc,
        sh_rest=cloud.sh_rest
        if cloud.sh_rest is not None
        else np.zeros((n, 0, 3), dtype=np.float32),
        scales=cloud.scales,
        rotations=cloud.rotations,
        opacities=cloud.opacities,
    )
    capsys.readouterr()
    rc = cli_main(
        ["recon", "compress-3dgs", "--input", str(npz_path), "--output", str(out_s3dgs), "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["compression_ratio"] >= 0.70
    assert out_s3dgs.is_file()

    # CLI --require-draco fails closed with exit 30 when aether_compress is absent
    with mock.patch("synapse.bridge.aether_bridge.get_aether_compress", return_value=None):
        capsys.readouterr()
        rc_draco_missing = cli_main(
            [
                "recon",
                "compress-3dgs",
                "--input",
                str(npz_path),
                "--output",
                str(out_s3dgs),
                "--require-draco",
                "--json",
            ]
        )
        assert rc_draco_missing == 30

    # When aether_compress is loaded, --require-draco must succeed cleanly
    if has_aether_compress():
        capsys.readouterr()
        rc_draco_ok = cli_main(
            [
                "recon",
                "compress-3dgs",
                "--input",
                str(npz_path),
                "--output",
                str(out_s3dgs),
                "--require-draco",
                "--json",
            ]
        )
        assert rc_draco_ok == 0
        draco_payload = json.loads(capsys.readouterr().out)
        assert draco_payload["draco_used"] is True
        assert draco_payload["psnr_delta_db"] <= 0.5


def test_pr201_colab_runner_e6_twin_benchmark(tmp_path: Path) -> None:
    """PR-201: colab_runner run_colab_suite(['e6']) emits e6_metrics.json and OpenUSD asset."""
    from scripts.colab_runner import run_colab_suite

    ckpt_dir = tmp_path / "checkpoints"
    state = run_colab_suite(
        dataset_dir=tmp_path / "unused_datasets",
        checkpoint_dir=ckpt_dir,
        experiments=["e6"],
        mode="mock",
    )
    assert "e6" in state["completed"]
    e6 = state["completed"]["e6"]
    assert e6["status"] == "PASS"
    assert e6["usd_valid"] is True
    assert e6["compression_ratio"] >= 0.70
    assert e6["seam_delta_e00"] <= 2.0
    assert (ckpt_dir / "e6_metrics.json").is_file()
    _ = Any, SimpleNamespace


def test_pack_fulgur_gaussian_splat_points_byte_layout() -> None:
    """PR-RU08b: 256B GaussianSplatPoint packer enforces [1,2,3,0] quat & channel-major SH."""
    from synapse.recon.gs_quantizer import pack_fulgur_gaussian_splat_points

    xyz = np.array([[1.25, -2.5, 3.75], [0.1, 0.2, 0.3]], dtype=np.float32)
    scales = np.array([[0.11, 0.22, 0.33], [0.4, 0.5, 0.6]], dtype=np.float32)
    # Cloud stores (w, x, y, z) -> must swizzle to C++ (x, y, z, w)
    rots_wxyz = np.array([[0.7, 0.1, -0.2, 0.3], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    opacities = np.array([0.85, 0.42], dtype=np.float32)
    sh_dc = np.array([[2.0, 3.0, 4.0], [0.5, 0.6, 0.7]], dtype=np.float32)
    sh_rest = np.zeros((2, 15, 3), dtype=np.float32)
    for k in range(15):
        sh_rest[0, k, 0] = 10.0 + float(k)  # R[1..15]
        sh_rest[0, k, 1] = 30.0 + float(k)  # G[1..15]
        sh_rest[0, k, 2] = 50.0 + float(k)  # B[1..15]

    cloud = GaussianSplatCloud(
        xyz=xyz,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
        scales=scales,
        rotations=rots_wxyz,
        opacities=opacities,
    )
    packed = pack_fulgur_gaussian_splat_points(cloud)
    assert packed.dtype == np.uint8
    assert packed.shape == (2, 256)

    rec = np.frombuffer(packed.tobytes(), dtype="<f4").reshape(2, 64)
    np.testing.assert_allclose(rec[0, 0:4], [1.25, -2.5, 3.75, 0.85])
    np.testing.assert_allclose(rec[0, 4:8], [0.11, 0.22, 0.33, 0.0])
    np.testing.assert_allclose(rec[0, 8:12], [0.1, -0.2, 0.3, 0.7])  # (x, y, z, w)
    # Channel-major SH: R at 12..27, G at 28..43, B at 44..59
    assert float(rec[0, 12]) == pytest.approx(2.0)
    assert float(rec[0, 28]) == pytest.approx(3.0)
    assert float(rec[0, 44]) == pytest.approx(4.0)
    np.testing.assert_allclose(rec[0, 13:28], [10.0 + k for k in range(15)])
    np.testing.assert_allclose(rec[0, 29:44], [30.0 + k for k in range(15)])
    np.testing.assert_allclose(rec[0, 45:60], [50.0 + k for k in range(15)])
    np.testing.assert_allclose(rec[:, 60:64], 0.0)


@pytest.mark.external_data
def test_render_3dgs_preview_fulgur_fail_closed_and_live_gpu_parity() -> None:
    """PR-RU08b: backend='fulgur' rejects NULL/missing and agrees with NumPy Oracle on live Vulkan."""
    from enum import IntEnum

    from synapse.bridge.fulgur_bridge import has_fulgur
    from synapse.errors import ExitCode
    from synapse.recon.gs_quantizer import render_3dgs_preview

    cloud = GaussianSplatCloud(
        xyz=np.array([[0.35, 0.25, 0.0]], dtype=np.float32),
        sh_dc=np.array([[3.0, 0.5, 0.2]], dtype=np.float32),
        sh_rest=None,
        scales=np.array([[0.18, 0.18, 0.18]], dtype=np.float32),
        rotations=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        opacities=np.array([0.95], dtype=np.float32),
    )

    class _FakeBackend(IntEnum):
        NULL = 3

    with pytest.raises(BackendUnavailableError) as exc_null:
        render_3dgs_preview(
            cloud,
            width=48,
            height=48,
            backend="fulgur",
            device=SimpleNamespace(backend=_FakeBackend.NULL),
        )
    assert exc_null.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    cam = {"position": [0.0, 0.0, 3.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0], "fov_deg": 60.0}
    np_img = render_3dgs_preview(cloud, width=48, height=48, camera=cam, backend="numpy")
    assert np_img.shape == (48, 48, 3)

    if not has_fulgur():
        pytest.skip("fulgur Python bindings not importable")

    try:
        gpu_img = render_3dgs_preview(cloud, width=48, height=48, camera=cam, backend="fulgur")
    except BackendUnavailableError:
        pytest.skip("Non-NULL fulgur Vulkan/GPU driver not available on host")

    assert gpu_img.shape == (48, 48, 3)
    gpu_bg = gpu_img[0, 0]
    gpu_mask = np.linalg.norm(gpu_img - gpu_bg, axis=-1) > 0.05
    np_mask = np.linalg.norm(np_img, axis=-1) > 0.05
    assert np.any(gpu_mask) and np.any(np_mask)

    gy, gx = np.where(gpu_mask)
    ny, nx = np.where(np_mask)
    centroid_err = float(np.hypot(gy.mean() - ny.mean(), gx.mean() - nx.mean()))
    assert centroid_err <= 3.0, f"GPU vs NumPy 3DGS centroid shifted by {centroid_err:.2f}px"

    inter = float(np.sum(gpu_mask & np_mask))
    union = float(np.sum(gpu_mask | np_mask))
    iou = inter / max(union, 1.0)
    assert iou >= 0.70, f"GPU vs NumPy 3DGS mask IoU too low: {iou:.3f}"
