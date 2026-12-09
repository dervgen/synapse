"""Regression & unit tests for PR-M90-01.

Covers:
1. Metrics SSOT normalization (`normalize_metric_dict`), 100x `is_watertight` <->
   `watertight_pct` bridge, `uv_stretch` <-> `uv_area_distortion_ratio` alias,
   and `dino_cosine_sim`/`lpips_vgg` profile registration.
2. `compute_uv_area_distortion_ratio` in `synapse.metrics.roundtrip`.
3. Real OpenEXR reading in `_try_load_exr_sequence` (0 `.npy` files).
4. `WanAdapter` + `ConditionScheduler` fix for `spatial_memory: bool` and
   end-to-end execution of `t5_spatia_corridor_200f_memory`.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from synapse.adapters.base import (
    PreparedConditionPayload,
    VideoGenerationConfig,
)
from synapse.adapters.wan import LocalCallableBackend, WanAdapter
from synapse.errors import ContractValidationError, ExitCode
from synapse.fgpp import CameraParams, FGPPFrame, FGPPSequence, export_fgpp
from synapse.metrics.profiles import (
    _METRIC_DIRECTIONS,
    RSI_PROMOTION,
    RSI_PROMOTION_TARGET,
    TRACK_A_ASSET,
    TRACK_B_VIDEO,
    evaluate_gate,
    normalize_metric_dict,
)
from synapse.metrics.roundtrip import compute_uv_area_distortion_ratio
from synapse.pipeline._bench_bundle_eval import _try_load_exr_sequence
from synapse.pipeline.bench_runner import BenchPipelineRunner

# ---------------------------------------------------------------------------
# 1. Metrics SSOT Normalization & 100x Scale Bridge
# ---------------------------------------------------------------------------


class TestMetricsSSOTNormalization:
    """Tests for normalize_metric_dict, scale bridge, and profile registration."""

    def test_is_watertight_to_watertight_pct_100x_bridge(self) -> None:
        raw = {"is_watertight": 1.0}
        norm = normalize_metric_dict(raw)
        assert norm["watertight_pct"] == pytest.approx(100.0)
        assert norm["is_watertight"] == pytest.approx(1.0)
        # Must not mutate caller dict
        assert "watertight_pct" not in raw

        assert normalize_metric_dict({"is_watertight": 0.0})["watertight_pct"] == pytest.approx(0.0)
        assert normalize_metric_dict({"is_watertight": 0.75})["watertight_pct"] == pytest.approx(
            75.0
        )
        # Clamped to [0.0, 100.0]
        assert normalize_metric_dict({"is_watertight": 1.5})["watertight_pct"] == pytest.approx(
            100.0
        )
        assert normalize_metric_dict({"is_watertight": -0.2})["watertight_pct"] == pytest.approx(
            0.0
        )
        # NaN stays NaN (fail-closed)
        assert math.isnan(normalize_metric_dict({"is_watertight": float("nan")})["watertight_pct"])

    def test_watertight_pct_reverse_bridge_and_no_overwrite(self) -> None:
        norm = normalize_metric_dict({"watertight_pct": 100.0})
        assert norm["is_watertight"] == pytest.approx(1.0)

        norm_partial = normalize_metric_dict({"watertight_pct": 40.0})
        assert norm_partial["is_watertight"] == pytest.approx(0.4)

        # Explicit watertight_pct must not be overwritten by is_watertight
        both = normalize_metric_dict({"is_watertight": 1.0, "watertight_pct": 80.0})
        assert both["watertight_pct"] == pytest.approx(80.0)

    def test_evaluate_gate_watertight_bridge(self) -> None:
        verdict_pass = evaluate_gate(
            {"is_watertight": 1.0},
            profile="track_a_asset",
            required_keys=["watertight_pct"],
        )
        assert verdict_pass.passed is True
        assert verdict_pass.violations == []

        verdict_fail = evaluate_gate(
            {"is_watertight": 0.0},
            profile="track_a_asset",
            required_keys=["watertight_pct"],
        )
        assert verdict_fail.passed is False
        assert any(v.metric_name == "watertight_pct" for v in verdict_fail.violations)

    def test_uv_stretch_alias_normalization_and_gate(self) -> None:
        norm = normalize_metric_dict({"uv_stretch": 1.35})
        assert norm["uv_area_distortion_ratio"] == pytest.approx(1.35)
        assert norm["uv_stretch"] == pytest.approx(1.35)

        rev = normalize_metric_dict({"uv_area_distortion_ratio": 1.25})
        assert rev["uv_stretch"] == pytest.approx(1.25)

        verdict_pass = evaluate_gate(
            {"uv_stretch": 1.35},
            profile="track_a_asset",
            required_keys=["uv_area_distortion_ratio"],
        )
        assert verdict_pass.passed is True

        verdict_fail = evaluate_gate(
            {"uv_stretch": 1.85},
            profile="track_a_asset",
            required_keys=["uv_area_distortion_ratio"],
        )
        assert verdict_fail.passed is False
        assert any(
            v.metric_name in ("uv_area_distortion_ratio", "uv_stretch")
            for v in verdict_fail.violations
        )

    def test_perceptual_metrics_registered_across_all_profiles(self) -> None:
        assert _METRIC_DIRECTIONS["dino_cosine_sim"] == "higher_is_better"
        assert _METRIC_DIRECTIONS["lpips_vgg"] == "lower_is_better"

        for prof in (TRACK_B_VIDEO, TRACK_A_ASSET, RSI_PROMOTION, RSI_PROMOTION_TARGET):
            assert "dino_cosine_sim" in prof
            assert "lpips_vgg" in prof

        assert (
            TRACK_B_VIDEO["dino_cosine_sim"]
            <= TRACK_A_ASSET["dino_cosine_sim"]
            <= RSI_PROMOTION["dino_cosine_sim"]
            <= RSI_PROMOTION_TARGET["dino_cosine_sim"]
        )
        assert (
            TRACK_B_VIDEO["lpips_vgg"]
            >= TRACK_A_ASSET["lpips_vgg"]
            >= RSI_PROMOTION["lpips_vgg"]
            >= RSI_PROMOTION_TARGET["lpips_vgg"]
        )

        verdict_ok = evaluate_gate(
            {"dino_cosine_sim": 0.90, "lpips_vgg": 0.10},
            profile="rsi_promotion",
            required_keys=["dino_cosine_sim", "lpips_vgg"],
        )
        assert verdict_ok.passed is True

        verdict_bad = evaluate_gate(
            {"dino_cosine_sim": 0.60, "lpips_vgg": 0.30},
            profile="rsi_promotion",
            required_keys=["dino_cosine_sim", "lpips_vgg"],
        )
        assert verdict_bad.passed is False
        violated_names = {v.metric_name for v in verdict_bad.violations}
        assert {"dino_cosine_sim", "lpips_vgg"}.issubset(violated_names)


# ---------------------------------------------------------------------------
# 2. UV Area Distortion Ratio Computation
# ---------------------------------------------------------------------------


class TestComputeUvAreaDistortionRatio:
    """Tests for compute_uv_area_distortion_ratio in synapse.metrics.roundtrip."""

    def test_isometric_unit_square_returns_one(self) -> None:
        verts = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        uvs = np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            dtype=np.float64,
        )
        ratio = compute_uv_area_distortion_ratio(verts, faces, uvs)
        assert ratio == pytest.approx(1.0, abs=1e-6)

        # Uniform global scale (2x in 3D, 0.5x in UV) remains distortion-free (1.0)
        scaled_ratio = compute_uv_area_distortion_ratio(verts * 2.0, faces, uvs * 0.5)
        assert scaled_ratio == pytest.approx(1.0, abs=1e-6)

    def test_non_uniformly_stretched_uv_exceeds_threshold(self) -> None:
        verts = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)

        # Anisotropic 2x stretch along U
        aniso_uvs = np.array(
            [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]],
            dtype=np.float64,
        )
        aniso_ratio = compute_uv_area_distortion_ratio(verts, faces, aniso_uvs)
        assert aniso_ratio == pytest.approx(2.0, abs=1e-5)
        assert aniso_ratio > 1.5

        # Spatially non-uniform area distortion across two equal-area 3D quads
        verts_two = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [2.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        faces_two = np.array(
            [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]],
            dtype=np.int64,
        )
        uvs_non_uniform = np.array(
            [
                [0.0, 0.0],
                [0.2, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.2, 1.0],
                [1.0, 1.0],
            ],
            dtype=np.float64,
        )
        area_dist = compute_uv_area_distortion_ratio(verts_two, faces_two, uvs_non_uniform)
        assert area_dist >= 4.0

    def test_missing_or_mismatched_uv_raises_contract_error(self) -> None:
        verts = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2]], dtype=np.int64)

        with pytest.raises(ContractValidationError) as exc_none:
            compute_uv_area_distortion_ratio(verts, faces, None)
        assert exc_none.value.exit_code == ExitCode.CONTRACT_ERROR

        with pytest.raises(ContractValidationError) as exc_empty:
            compute_uv_area_distortion_ratio(verts, faces, np.empty((0, 2), dtype=np.float64))
        assert exc_empty.value.exit_code == ExitCode.CONTRACT_ERROR

        with pytest.raises(ContractValidationError) as exc_mismatch:
            compute_uv_area_distortion_ratio(
                verts,
                faces,
                np.zeros((2, 2), dtype=np.float64),
            )
        assert exc_mismatch.value.exit_code == ExitCode.CONTRACT_ERROR

        with pytest.raises(ContractValidationError) as exc_cols:
            compute_uv_area_distortion_ratio(
                verts,
                faces,
                np.zeros((3, 3), dtype=np.float64),
            )
        assert exc_cols.value.exit_code == ExitCode.CONTRACT_ERROR


# ---------------------------------------------------------------------------
# 3. Real OpenEXR Sequence Loading in _try_load_exr_sequence
# ---------------------------------------------------------------------------


def _make_camera(w: int = 8, h: int = 8) -> CameraParams:
    vm = np.eye(4, dtype=np.float64)
    return CameraParams(
        fx=100.0,
        fy=100.0,
        cx=w / 2.0,
        cy=h / 2.0,
        width=w,
        height=h,
        view_matrix=vm,
        world_matrix=vm.copy(),
        z_near=0.1,
        z_far=100.0,
    )


class TestTryLoadExrSequence:
    """Verify _try_load_exr_sequence reads real OpenEXR FGPP files first."""

    def test_reads_real_exr_only_directory_without_npy(self, tmp_path: Path) -> None:
        pytest.importorskip("OpenEXR")
        pytest.importorskip("Imath")

        rng = np.random.default_rng(7)
        h, w, t = 8, 8, 3
        frames: list[FGPPFrame] = []
        depth_list: list[np.ndarray] = []
        normal_list: list[np.ndarray] = []
        mv_list: list[np.ndarray] = []
        bc_list: list[np.ndarray] = []
        rm_list: list[np.ndarray] = []
        rad_list: list[np.ndarray] = []
        cid_list: list[np.ndarray] = []
        for fi in range(t):
            depth = rng.uniform(0.5, 12.0, size=(h, w)).astype(np.float32)
            wn = rng.standard_normal(size=(h, w, 3)).astype(np.float32)
            wn /= np.maximum(np.linalg.norm(wn, axis=-1, keepdims=True), 1e-6)
            wn_f16 = wn.astype(np.float16)
            mv = rng.uniform(-4.0, 4.0, size=(h, w, 2)).astype(np.float16)
            bc = rng.uniform(0.1, 0.9, size=(h, w, 3)).astype(np.float16)
            rm = rng.uniform(0.1, 0.9, size=(h, w, 2)).astype(np.float16)
            rad = rng.uniform(0.0, 2.0, size=(h, w, 3)).astype(np.float16)
            cid = np.zeros((h, w), dtype=np.uint32)
            cid[2:6, 2:6] = fi + 1
            depth_list.append(depth)
            normal_list.append(wn_f16)
            mv_list.append(mv)
            bc_list.append(bc)
            rm_list.append(rm)
            rad_list.append(rad)
            cid_list.append(cid)
            frames.append(
                FGPPFrame(
                    camera=_make_camera(w, h),
                    depth=depth,
                    world_normal=wn_f16,
                    motion_vector=mv,
                    base_color=bc,
                    roughness_metallic=rm,
                    direct_radiance=rad,
                    cryptomatte_id=cid,
                    frame_index=fi,
                )
            )

        fgpp_dir = tmp_path / "fgpp_exr_only"
        export_fgpp(FGPPSequence(frames=frames, fps=24.0, scene_id="exr_unit_test"), fgpp_dir)

        # Confirm strictly 0 .npy files exist and real .exr files are present
        assert list(fgpp_dir.rglob("*.npy")) == []
        assert len(list(fgpp_dir.glob("*.exr"))) == t

        loaded_depth = _try_load_exr_sequence(fgpp_dir, "depth")
        loaded_depth_ch = _try_load_exr_sequence(fgpp_dir, "CameraLinearDepth.Z")
        loaded_normal = _try_load_exr_sequence(fgpp_dir, "world_normal")
        loaded_normals_alias = _try_load_exr_sequence(fgpp_dir, "normals")
        loaded_mv = _try_load_exr_sequence(fgpp_dir, "motion_vector")
        loaded_cid = _try_load_exr_sequence(fgpp_dir, "Cryptomatte.ID")
        loaded_mask = _try_load_exr_sequence(fgpp_dir, "mask")
        loaded_bc = _try_load_exr_sequence(fgpp_dir, "BaseColor")
        loaded_rm = _try_load_exr_sequence(fgpp_dir, "RoughnessMetallic")
        loaded_rad = _try_load_exr_sequence(fgpp_dir, "DirectRadiance")

        expected_depth = np.stack(depth_list, axis=0)
        expected_normal = np.stack(normal_list, axis=0)
        expected_mv = np.stack(mv_list, axis=0)
        expected_cid = np.stack(cid_list, axis=0)
        expected_bc = np.stack(bc_list, axis=0)
        expected_rm = np.stack(rm_list, axis=0)
        expected_rad = np.stack(rad_list, axis=0)

        assert loaded_depth is not None and np.allclose(loaded_depth, expected_depth, atol=1e-5)
        assert loaded_depth_ch is not None and np.allclose(
            loaded_depth_ch, expected_depth, atol=1e-5
        )
        assert loaded_normal is not None and np.allclose(loaded_normal, expected_normal, atol=1e-2)
        assert loaded_normals_alias is not None and np.allclose(
            loaded_normals_alias, expected_normal, atol=1e-2
        )
        assert loaded_mv is not None and np.allclose(loaded_mv, expected_mv, atol=1e-2)
        assert loaded_cid is not None and np.array_equal(loaded_cid, expected_cid)
        assert loaded_mask is not None and np.array_equal(loaded_mask, expected_cid > 0)
        assert loaded_bc is not None and np.allclose(loaded_bc, expected_bc, atol=1e-2)
        assert loaded_rm is not None and np.allclose(loaded_rm, expected_rm, atol=1e-2)
        assert loaded_rad is not None and np.allclose(loaded_rad, expected_rad, atol=1e-2)

    def test_falls_back_to_npy_when_no_exr_exists(self, tmp_path: Path) -> None:
        fgpp_dir = tmp_path / "fgpp_npy_only"
        fgpp_dir.mkdir(parents=True)
        arr0 = np.ones((4, 4), dtype=np.float32) * 2.0
        arr1 = np.ones((4, 4), dtype=np.float32) * 3.0
        np.save(str(fgpp_dir / "depth_0000.npy"), arr0)
        np.save(str(fgpp_dir / "depth_0001.npy"), arr1)

        loaded = _try_load_exr_sequence(fgpp_dir, "depth")
        assert loaded is not None
        assert loaded.shape == (2, 4, 4)
        assert np.allclose(loaded[0], arr0)
        assert np.allclose(loaded[1], arr1)


# ---------------------------------------------------------------------------
# 4. WanAdapter spatial_memory: bool Fix & t5_spatia_corridor_200f_memory
# ---------------------------------------------------------------------------


def _mock_wan_backend(
    payload: PreparedConditionPayload,
    cfg: VideoGenerationConfig,
) -> np.ndarray:
    del payload
    rng = np.random.default_rng(cfg.seed)
    return rng.integers(32, 224, size=(cfg.num_frames, cfg.height, cfg.width, 3), dtype=np.uint8)


class TestWanSpatialMemoryBoolFix:
    """Verify spatial_memory=True/False never crashes ConditionScheduler."""

    def test_wan_adapter_spatial_memory_bool_true_and_false(self) -> None:
        h, w, n_frames = 16, 16, 17
        rng = np.random.default_rng(11)
        frames: list[FGPPFrame] = []
        for i in range(n_frames):
            cam = _make_camera(w, h)
            depth = rng.uniform(1.0, 10.0, size=(h, w)).astype(np.float32)
            wn = np.zeros((h, w, 3), dtype=np.float32)
            wn[..., 2] = 1.0
            rad = np.full((h, w, 3), 0.4, dtype=np.float16)
            frames.append(
                FGPPFrame(
                    camera=cam,
                    depth=depth,
                    world_normal=wn,
                    direct_radiance=rad,
                    frame_index=i,
                )
            )
        seq = FGPPSequence(frames=frames, fps=24.0, scene_id="spatia_bool_test")

        adapter = WanAdapter(backend=LocalCallableBackend(_mock_wan_backend))

        # spatial_memory=True across multiple causal windows -> must instantiate real SpatialMemory
        cfg_true = VideoGenerationConfig(
            seed=42,
            width=w,
            height=h,
            num_frames=n_frames,
            extra={
                "spatial_memory": True,
                "window_frames": 9,
                "stride_frames": 4,
                "overlap_frames": 5,
            },
        )
        payload = adapter.prepare_conditions(seq, cfg_true)
        res_true = adapter.generate(payload, cfg_true)
        assert res_true.frames_srgb_u8.shape == (n_frames, h, w, 3)

        # spatial_memory=False must disable spatial memory even if enable_spatial_memory=True
        cfg_false = VideoGenerationConfig(
            seed=42,
            width=w,
            height=h,
            num_frames=n_frames,
            extra={
                "spatial_memory": False,
                "enable_spatial_memory": True,
                "window_frames": 9,
                "stride_frames": 4,
                "overlap_frames": 5,
            },
        )
        res_false = adapter.generate(payload, cfg_false)
        assert res_false.frames_srgb_u8.shape == (n_frames, h, w, 3)

    def test_t5_spatia_corridor_200f_memory_via_bench_runner(self) -> None:
        adapter = WanAdapter(backend=LocalCallableBackend(_mock_wan_backend))
        runner = BenchPipelineRunner(adapter, gate_profile="track_b_video")
        report = runner.run_scenario(
            scenario_name="t5_spatia_corridor_200f_memory",
            seed=42,
            resolution=(16, 16),
            num_frames=201,
        )
        assert report.error is None, f"Scenario failed: {report.error}"
        assert report.num_frames == 201
        assert report.resolution == (16, 16)
        assert report.gate_verdict is not None
        assert "flicker_score" in report.metrics
        assert "temporal_warp_error" in report.metrics
