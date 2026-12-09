"""Tests for PR-M90-02 (NEG-M90-02): full 4-track metrics, strict fail-closed gates,
scenario condition wiring, and strict neural feature mode.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
from synapse.adapters.base import VideoResult
from synapse.adapters.mock import MockVideoAdapter
from synapse.bench.compare import (
    TRACK_DEFINITIONS,
    FourTrackComparisonReport,
    FourTrackSummary,
    aggregate_four_track_scores,
)
from synapse.errors import BackendUnavailableError, ExitCode
from synapse.fgpp import CameraParams, FGPPFrame
from synapse.metrics.perceptual import (
    dino_cosine_sim,
    dino_cosine_sim_with_meta,
    identity_embedding_sim,
    is_proxy_perceptual_backend,
    lpips_vgg,
    lpips_vgg_with_meta,
    patch_lpips,
)
from synapse.metrics.profiles import TRACK_B_VIDEO, evaluate_gate
from synapse.metrics.temporal import FVDResult, compute_fvd_from_videos
from synapse.pipeline._bench_bundle_eval import _compute_metrics, evaluate_bundle
from synapse.pipeline.bench_runner import BenchPipelineRunner

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_unit_cube() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a watertight unit cube ``(verts [8,3], faces [12,3], uvs [8,2])``."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Outward-facing oriented triangles for a closed 2-manifold cube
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
        dtype=np.int64,
    )
    # Valid non-degenerate planar UV mapping
    uvs = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.2, 0.2],
            [0.8, 0.2],
            [0.8, 0.8],
            [0.2, 0.8],
        ],
        dtype=np.float64,
    )
    return verts, faces, uvs


def _make_camera(w: int = 16, h: int = 16) -> CameraParams:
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


def _make_fgpp_frames(n_frames: int = 4, h: int = 16, w: int = 16) -> list[FGPPFrame]:
    rng = np.random.default_rng(9002)
    frames: list[FGPPFrame] = []
    for i in range(n_frames):
        depth = rng.uniform(1.0, 4.0, size=(h, w)).astype(np.float32)
        wn = np.zeros((h, w, 3), dtype=np.float32)
        wn[..., 2] = 1.0
        mv = rng.uniform(-1.5, 1.5, size=(h, w, 2)).astype(np.float32)
        bc = rng.uniform(0.2, 0.8, size=(h, w, 3)).astype(np.float32)
        rad = np.clip(bc * 0.8 + 0.05 * i, 0.05, 0.95).astype(np.float32)
        cid = np.zeros((h, w), dtype=np.uint32)
        cid[2 : h - 2, 2 : w - 2] = 1
        frames.append(
            FGPPFrame(
                camera=_make_camera(w, h),
                depth=depth,
                world_normal=wn,
                motion_vector=mv,
                base_color=bc,
                direct_radiance=rad,
                cryptomatte_id=cid,
                frame_index=i,
            )
        )
    return frames


# ---------------------------------------------------------------------------
# 1. Full 4-Track Metrics Computation in _compute_metrics
# ---------------------------------------------------------------------------


class TestFullMetricsComputation:
    """Verify _compute_metrics consumes GT mesh/tier and computes all 4-track metrics."""

    def test_compute_metrics_produces_all_four_track_metrics(self) -> None:
        from synapse.style.aces_color import linear_to_srgb

        fgpp_frames = _make_fgpp_frames(n_frames=4, h=16, w=16)
        verts, faces, uvs = _make_unit_cube()
        gt_mesh = SimpleNamespace(vertices=verts, faces=faces, uvs=uvs)
        # Perturb reconstructed mesh slightly (2 mm)
        pred_verts = verts + 0.002
        pred_mesh = SimpleNamespace(vertices=pred_verts, faces=faces, uvs=uvs)
        meshes_per_frame = [(verts * (1.0 + 0.01 * fi), faces) for fi in range(len(fgpp_frames))]

        gen_u8 = np.stack(
            [
                (
                    np.clip(
                        linear_to_srgb(np.asarray(f.direct_radiance, dtype=np.float32)),
                        0.0,
                        1.0,
                    )
                    * 255.0
                ).astype(np.uint8)
                for f in fgpp_frames
            ],
            axis=0,
        )
        pred_depth = np.stack(
            [np.asarray(f.depth, dtype=np.float32) + 0.01 for f in fgpp_frames], axis=0
        )
        pred_normals = np.stack(
            [np.asarray(f.world_normal, dtype=np.float32) for f in fgpp_frames], axis=0
        )
        pred_albedo = np.stack(
            [np.asarray(f.base_color, dtype=np.float32) for f in fgpp_frames], axis=0
        )
        pred_flow = np.stack(
            [np.asarray(f.motion_vector, dtype=np.float32) + 0.25 for f in fgpp_frames[1:]],
            axis=0,
        )

        # Skeleton with 3 joints across 4 frames (subtle foot slide & bone drift)
        joints = np.zeros((4, 3, 3), dtype=np.float64)
        joints[:, 0, :] = [0.0, 1.0, 0.0]
        joints[:, 1, :] = [[0.0, 0.0, 0.0], [0.005, 0.0, 0.0], [0.010, 0.0, 0.0], [0.015, 0.0, 0.0]]
        joints[:, 2, :] = [[0.3, 0.0, 0.0], [0.3, 0.0, 0.0], [0.3, 0.0, 0.0], [0.3, 0.0, 0.0]]
        foot_contacts = np.ones((4, 2), dtype=bool)
        skeleton = {
            "joints": joints,
            "foot_indices": [1, 2],
            "foot_contacts": foot_contacts,
            "bone_edges": [(0, 1), (0, 2)],
        }

        video_result = VideoResult(
            frames_srgb_u8=gen_u8,
            fps=24.0,
            seed=42,
            adapter_id="mock",
            metadata={
                "depth": pred_depth,
                "world_normal": pred_normals,
                "albedo": pred_albedo,
                "motion_vectors": pred_flow,
                "reconstructed_mesh": pred_mesh,
                "meshes_per_frame": meshes_per_frame,
                "skeleton": skeleton,
            },
        )

        metrics = _compute_metrics(fgpp_frames, video_result, mesh=gt_mesh, tier="T2")

        expected_keys = {
            "chamfer_mm",
            "f_score_1mm",
            "f_score_5mm",
            "uv_area_distortion_ratio",
            "uv_stretch",
            "watertight_pct",
            "is_watertight",
            "non_manifold_edges",
            "volume_breathing_pct",
            "foot_sliding_cm",
            "bone_length_drift_pct",
            "albedo_delta_e00",
            "flow_endpoint_error_px",
            "depth_rmse_m",
            "scale_invariant_depth_error",
            "normal_angular_error_deg",
            "silhouette_iou",
            "psnr_db",
            "ssim",
            "ciede2000",
            "border_ring_ciede2000",
            "light_dir_error_deg",
            "style_color_temp",
            "dino_cosine_sim",
            "lpips_vgg",
            "fvd",
            "fvd_is_proxy",
            "temporal_warp_error",
            "flicker_score",
        }
        missing = expected_keys - set(metrics.keys())
        assert not missing, f"Missing expected metrics: {sorted(missing)}"

        for k in expected_keys:
            assert math.isfinite(metrics[k]), f"Metric {k} is not finite: {metrics[k]}"

        assert metrics["chamfer_mm"] > 0.0
        assert metrics["watertight_pct"] == pytest.approx(100.0)
        assert metrics["is_watertight"] == pytest.approx(1.0)
        assert metrics["non_manifold_edges"] == pytest.approx(0.0)
        assert metrics["uv_area_distortion_ratio"] >= 1.0
        assert metrics["volume_breathing_pct"] > 0.0
        assert metrics["foot_sliding_cm"] > 0.0
        assert metrics["bone_length_drift_pct"] > 0.0
        assert metrics["albedo_delta_e00"] == pytest.approx(0.0, abs=1e-4)
        assert metrics["flow_endpoint_error_px"] == pytest.approx(math.hypot(0.25, 0.25), abs=1e-4)
        assert metrics["fvd_is_proxy"] == pytest.approx(1.0)

        # NEG-M90-02: fvd_is_proxy=True MUST be hard-rejected by evaluate_gate
        verdict = evaluate_gate(metrics, profile="track_b_video", required_keys=["fvd"])
        assert verdict.passed is False
        assert any(v.metric_name == "fvd" for v in verdict.violations)

    def test_extract_style_optical_called_once_with_float01_scale(self) -> None:
        """Fix L403 vs L418 mismatch: extract_style_optical receives consistent float32 [0,1]."""
        fgpp_frames = _make_fgpp_frames(n_frames=3, h=16, w=16)
        gen_u8 = np.full((3, 16, 16, 3), 128, dtype=np.uint8)
        video_result = VideoResult(frames_srgb_u8=gen_u8, fps=24.0, seed=42, adapter_id="mock")

        seen_dtypes: list[np.dtype[Any]] = []
        seen_max: list[float] = []

        from synapse.style import extract_style_optical as real_extract

        def _spy_extract(arr: np.ndarray) -> Any:
            seen_dtypes.append(arr.dtype)
            seen_max.append(float(np.max(arr)))
            return real_extract(arr)

        with mock.patch("synapse.style.extract_style_optical", side_effect=_spy_extract):
            _compute_metrics(fgpp_frames, video_result)

        assert len(seen_dtypes) == 1
        assert np.issubdtype(seen_dtypes[0], np.floating)
        assert seen_max[0] <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# 2. Anti-Skip-Missing Fail-Closed Gate in evaluate_bundle (NEG-M90-02)
# ---------------------------------------------------------------------------


class TestEvaluateBundleStrictCoverage:
    """NEG-M90-02: dropping any required profile metric MUST fail evaluate_bundle."""

    def _create_full_bundle(self, tmp_path: Path) -> Path:
        from synapse.style.aces_color import linear_to_srgb

        bundle = tmp_path / "full_bundle"
        frames_dir = bundle / "frames"
        fgpp_dir = bundle / "fgpp"
        frames_dir.mkdir(parents=True)
        fgpp_dir.mkdir(parents=True)

        fgpp_frames = _make_fgpp_frames(n_frames=4, h=16, w=16)
        for i, f in enumerate(fgpp_frames):
            rad_arr = np.asarray(f.direct_radiance, dtype=np.float32)
            srgb = np.clip(linear_to_srgb(rad_arr), 0.0, 1.0)
            np.save(str(frames_dir / f"frame_{i:04d}.npy"), (srgb * 255.0).astype(np.uint8))
            np.save(str(fgpp_dir / f"depth_{i:04d}.npy"), np.asarray(f.depth, dtype=np.float32))
            np.save(
                str(fgpp_dir / f"normals_{i:04d}.npy"),
                np.asarray(f.world_normal, dtype=np.float32),
            )
            np.save(
                str(fgpp_dir / f"mask_{i:04d}.npy"),
                np.asarray(f.cryptomatte_id, dtype=np.uint32),
            )
            np.save(
                str(fgpp_dir / f"motion_vector_{i:04d}.npy"),
                np.asarray(f.motion_vector, dtype=np.float32),
            )
            np.save(str(fgpp_dir / f"direct_radiance_{i:04d}.npy"), rad_arr)
            np.save(
                str(fgpp_dir / f"base_color_{i:04d}.npy"),
                np.asarray(f.base_color, dtype=np.float32),
            )

        np.save(
            str(bundle / "depth.npy"),
            np.stack([np.asarray(f.depth, dtype=np.float32) for f in fgpp_frames], axis=0),
        )
        np.save(
            str(bundle / "normals.npy"),
            np.stack([np.asarray(f.world_normal, dtype=np.float32) for f in fgpp_frames], axis=0),
        )
        np.save(
            str(bundle / "motion_vectors.npy"),
            np.stack([np.asarray(f.motion_vector, dtype=np.float32) for f in fgpp_frames], axis=0),
        )
        np.save(
            str(bundle / "albedo.npy"),
            np.stack([np.asarray(f.base_color, dtype=np.float32) for f in fgpp_frames], axis=0),
        )

        verts, faces, uvs = _make_unit_cube()
        np.savez(str(bundle / "gt_mesh.npz"), vertices=verts, faces=faces, uvs=uvs)
        np.savez(
            str(bundle / "pred_mesh.npz"),
            vertices=verts,
            faces=faces,
            uvs=uvs,
            vertices_per_frame=np.stack([verts for _ in range(4)], axis=0),
        )
        np.savez(
            str(bundle / "kinematics.npz"),
            foot_positions=np.zeros((4, 2, 3), dtype=np.float64),
            foot_contacts=np.ones((4, 2), dtype=bool),
            bone_lengths=np.ones((4, 2), dtype=np.float64),
        )
        (bundle / "metadata.json").write_text(json.dumps({"scene_id": "full"}), encoding="utf-8")
        return bundle

    def test_evaluate_bundle_computes_extended_metrics_and_rejects_dropped_metric(
        self, tmp_path: Path
    ) -> None:
        bundle = self._create_full_bundle(tmp_path)
        res = evaluate_bundle(bundle, profile="track_b_video")

        for key in (
            "temporal_warp_error",
            "flicker_score",
            "psnr_db",
            "ssim",
            "ciede2000",
            "border_ring_ciede2000",
            "fvd",
            "dino_cosine_sim",
            "lpips_vgg",
            "chamfer_mm",
            "f_score_1mm",
            "watertight_pct",
            "uv_area_distortion_ratio",
            "volume_breathing_pct",
            "foot_sliding_cm",
            "bone_length_drift_pct",
            "albedo_delta_e00",
            "flow_endpoint_error_px",
        ):
            assert key in res, f"evaluate_bundle did not compute {key}"

        # Deliberately remove pred_mesh.npz so chamfer_mm / f_score_1mm / volume_breathing_pct drop
        (bundle / "pred_mesh.npz").unlink()
        res_missing = evaluate_bundle(bundle, profile="track_b_video")
        assert res_missing["passed"] is False
        assert res_missing["gate_passed"] == 0.0
        assert res_missing["coverage_ratio"] < 1.0
        assert "chamfer_mm" in res_missing["missing_required_metrics"]
        assert "f_score_1mm" in res_missing["missing_required_metrics"]

        # Deliberately remove direct_radiance_*.npy so fvd drops
        for p in (bundle / "fgpp").glob("direct_radiance_*.npy"):
            p.unlink()
        res_no_fvd = evaluate_bundle(bundle, profile="track_b_video")
        assert res_no_fvd["passed"] is False
        assert "fvd" in res_no_fvd["missing_required_metrics"]
        assert res_no_fvd["coverage_ratio"] < res_missing["coverage_ratio"]

    def test_evaluate_bundle_allow_partial_metrics_still_reports_missing_and_coverage(
        self, tmp_path: Path
    ) -> None:
        bundle = tmp_path / "partial_bundle"
        (bundle / "frames").mkdir(parents=True)
        (bundle / "fgpp").mkdir(parents=True)
        # Constant frames => flicker_score = 0.0, temporal_warp_error = 0.0
        for i in range(4):
            np.save(
                str(bundle / "frames" / f"frame_{i:04d}.npy"),
                np.full((16, 16, 3), 120, dtype=np.uint8),
            )
        (bundle / "metadata.json").write_text(json.dumps({"scene_id": "partial"}), encoding="utf-8")

        strict_res = evaluate_bundle(bundle, profile="track_b_video")
        assert strict_res["passed"] is False
        assert strict_res["gate_passed"] == 0.0
        assert strict_res["coverage_ratio"] == pytest.approx(2.0 / len(TRACK_B_VIDEO))
        assert "chamfer_mm" in strict_res["missing_required_metrics"]
        assert "fvd" in strict_res["missing_required_metrics"]

        partial_res = evaluate_bundle(bundle, profile="track_b_video", allow_partial_metrics=True)
        assert partial_res["passed"] is True
        assert partial_res["coverage_ratio"] == pytest.approx(2.0 / len(TRACK_B_VIDEO))
        assert "chamfer_mm" in partial_res["missing_required_metrics"]


# ---------------------------------------------------------------------------
# 3. Four-Track Comparison Anti-Skip-Missing & Strict Coverage (NEG-M90-02)
# ---------------------------------------------------------------------------


class TestFourTrackCompareAntiSkipMissing:
    """NEG-M90-02: 1 metric out of 14 MUST NOT score 1.0 by skipping the other 13."""

    def test_single_metric_cannot_inflate_overall_score_to_one(self) -> None:
        assert FourTrackSummary is FourTrackComparisonReport
        total_metrics = sum(len(info["metrics"]) for info in TRACK_DEFINITIONS.values())
        assert total_metrics == 14

        cherry_picked = {"metrics": {"chamfer_mm": 0.0}}
        full_mediocre = {
            "metrics": {
                "chamfer_mm": 4.0,
                "f_score_1mm": 0.80,
                "uv_area_distortion_ratio": 1.0,  # bridged to uv_stretch
                "watertight_pct": 100.0,  # bridged 100x to is_watertight=1.0
                "fvd": 40.0,
                "temporal_warp_error": 0.01,
                "foot_sliding_cm": 0.2,
                "bone_length_drift_pct": 1.0,
                "volume_breathing_pct": 2.0,
                "silhouette_iou": 0.90,
                "depth_rmse_m": 0.02,
                "border_ring_ciede2000": 1.0,
                "albedo_delta_e00": 1.0,
                "light_dir_error_deg": 9.0,
            }
        }

        report = aggregate_four_track_scores(
            {"cherry_picked": cherry_picked, "full_mediocre": full_mediocre}
        )
        assert report.overall_winner == "full_mediocre"
        by_name = {r.model_name: r for r in report.rows}

        cp = by_name["cherry_picked"]
        # Track 1 has 1/4 perfect => 0.25; Tracks 2,3,4 have 0 => overall = 0.25 / 4 = 0.0625
        assert cp.track_scores["track1_3d_assets"].score == pytest.approx(0.25, abs=1e-6)
        assert cp.track_scores["track2_video_continuity"].score == pytest.approx(0.0)
        assert cp.track_scores["track3_kinematics_mocap"].score == pytest.approx(0.0)
        assert cp.track_scores["track4_inverse_rendering"].score == pytest.approx(0.0)
        assert cp.overall_score == pytest.approx(0.0625, abs=1e-6)
        assert cp.overall_score < 0.1
        assert cp.coverage_ratio == pytest.approx(1.0 / 14.0, abs=1e-5)
        assert cp.incomplete is True
        assert cp.measured_metrics == ["chamfer_mm"]
        assert len(cp.missing_metrics) == 13

        fm = by_name["full_mediocre"]
        assert fm.coverage_ratio == pytest.approx(1.0)
        assert fm.incomplete is False
        assert fm.missing_metrics == []
        assert fm.track_scores["track1_3d_assets"].metrics["is_watertight"] == pytest.approx(1.0)
        assert fm.track_scores["track1_3d_assets"].metrics["uv_stretch"] == pytest.approx(1.0)

        # Verify to_dict() emits coverage metadata everywhere
        d = report.to_dict()
        assert d["incomplete"] is True
        assert "coverage_ratio" in d
        assert "missing_metrics" in d
        for row_d in d["rows"]:
            assert "coverage_ratio" in row_d
            assert "incomplete" in row_d
            assert "measured_metrics" in row_d
            assert "missing_metrics" in row_d
            for ts_d in row_d["track_scores"].values():
                assert "coverage_ratio" in ts_d
                assert "incomplete" in ts_d
                assert "missing_metrics" in ts_d

        # strict_coverage=True rejects incomplete comparison runs
        strict_rep = aggregate_four_track_scores(
            {"cherry_picked": cherry_picked, "full_mediocre": full_mediocre},
            strict_coverage=True,
        )
        assert strict_rep.passed is False
        strict_by_name = {r.model_name: r for r in strict_rep.rows}
        assert strict_by_name["cherry_picked"].passed is False
        assert strict_by_name["full_mediocre"].passed is True

        # strict_coverage=True passes when all runs have 100% coverage
        strict_ok = aggregate_four_track_scores(
            {"full_a": full_mediocre, "full_b": full_mediocre},
            strict_coverage=True,
        )
        assert strict_ok.passed is True
        assert strict_ok.incomplete is False
        assert strict_ok.coverage_ratio == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. Strict Neural Feature Mode (perceptual.py & temporal.py)
# ---------------------------------------------------------------------------


class TestStrictNeuralFeatureMode:
    """Verify strict_neural_features=True fails closed with BackendUnavailableError (30)."""

    def test_perceptual_and_fvd_strict_mode_fail_closed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import builtins

        real_import = builtins.__import__

        def _block_heavy(name: str, *args: Any, **kwargs: Any) -> Any:
            if name in ("torch", "torchvision", "transformers", "lpips") or name.startswith(
                ("torch.", "torchvision.", "transformers.", "lpips.")
            ):
                raise ImportError(f"Simulated missing heavy dependency: {name}")
            return real_import(name, *args, **kwargs)

        rng = np.random.default_rng(7)
        img_a = rng.integers(20, 220, size=(32, 32, 3), dtype=np.uint8)
        img_b = rng.integers(20, 220, size=(32, 32, 3), dtype=np.uint8)
        vids_a = rng.random((2, 4, 16, 16, 3)).astype(np.float32)
        vids_b = rng.random((2, 4, 16, 16, 3)).astype(np.float32)

        # Proxy metadata helpers remain honest in CPU mode
        assert is_proxy_perceptual_backend("auto") is True
        assert is_proxy_perceptual_backend("auto", strict_neural_features=True) is False
        assert is_proxy_perceptual_backend("dinov2") is False
        assert is_proxy_perceptual_backend("vgg") is False

        dino_meta = dino_cosine_sim_with_meta(img_a, img_b)
        assert dino_meta.is_proxy_metric is True
        assert dino_meta.backend_used == "hog_oracle"

        lpips_meta = lpips_vgg_with_meta(img_a, img_b)
        assert lpips_meta.is_proxy_metric is True
        assert lpips_meta.backend_used == "sobel_gradient_proxy"

        monkeypatch.setattr(builtins, "__import__", _block_heavy)

        # FVD proxy metadata honestly reports statistical_proxy (and default backbone is r3d_18)
        assert FVDResult(value=0.0).feature_backbone == "r3d_18"
        proxy_fvd = compute_fvd_from_videos(vids_a, vids_b, strict_neural_features=False)
        assert proxy_fvd.is_proxy_metric is True
        assert proxy_fvd.feature_backbone == "statistical_proxy"

        with pytest.raises(BackendUnavailableError) as e_dino:
            dino_cosine_sim(img_a, img_b, strict_neural_features=True)
        assert e_dino.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

        with pytest.raises(BackendUnavailableError) as e_lpips:
            lpips_vgg(img_a, img_b, strict_neural_features=True)
        assert e_lpips.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

        with pytest.raises(BackendUnavailableError) as e_patch:
            patch_lpips(img_a, img_b, strict_neural_features=True)
        assert e_patch.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

        with pytest.raises(BackendUnavailableError) as e_id:
            identity_embedding_sim(img_a, img_b, strict_neural_features=True)
        assert e_id.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

        with pytest.raises(BackendUnavailableError) as e_fvd:
            compute_fvd_from_videos(vids_a, vids_b, strict_neural_features=True)
        assert e_fvd.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

        # Direct _compute_metrics with strict_neural_features=True must also raise exit 30
        fgpp_frames = _make_fgpp_frames(n_frames=4, h=16, w=16)
        vr = VideoResult(
            frames_srgb_u8=np.full((4, 16, 16, 3), 100, dtype=np.uint8),
            fps=24.0,
            seed=42,
            adapter_id="mock",
        )
        with pytest.raises(BackendUnavailableError) as e_cm:
            _compute_metrics(fgpp_frames, vr, strict_neural_features=True)
        assert e_cm.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


# ---------------------------------------------------------------------------
# 5. BenchPipelineRunner Condition Wiring & scenario.expected Enforcement
# ---------------------------------------------------------------------------


class TestBenchRunnerConditionsAndExpectedKeys:
    """Verify scenario conditions are wired and scenario.expected keys are never dropped."""

    def test_scenario_conditions_wired_and_recorded(self) -> None:
        adapter = MockVideoAdapter()

        # 1. vace_mode with route_vace=True routes through VaceAdapter
        vace_runner = BenchPipelineRunner(adapter, gate_profile="track_b_video", route_vace=True)
        r_vace = vace_runner.run_scenario(
            "t2_vace_r2v_identity_orbit", seed=42, resolution=(32, 32), num_frames=4
        )
        assert r_vace.error is None
        assert "vace_mode" in r_vace.condition_hooks
        assert r_vace.condition_hooks["vace_mode"]["active"] is True
        assert r_vace.condition_hooks["vace_mode"]["vace_mode"] == "r2v"
        assert r_vace.condition_hooks["vace_mode"]["adapter_is_vace"] is True

        # 2. sam2_vos (zero cryptomatte & cut reanchor)
        runner = BenchPipelineRunner(adapter, gate_profile="track_b_video")
        r_sam2 = runner.run_scenario(
            "t3_sam2_vos_zero_cryptomatte", seed=42, resolution=(32, 32), num_frames=4
        )
        assert r_sam2.error is None
        assert r_sam2.condition_hooks["sam2_vos"]["active"] is True
        assert r_sam2.condition_hooks["sam2_vos"]["all_frames_nonempty"] is True
        assert r_sam2.condition_hooks["sam2_vos"]["cryptomatte_available"] is False

        # 3. inverse_backend (dual_track)
        r_inv = runner.run_scenario(
            "t4_diffrenderer_dual_track_split", seed=42, resolution=(32, 32), num_frames=4
        )
        assert r_inv.error is None
        assert r_inv.condition_hooks["inverse_backend"]["active"] is True
        assert r_inv.condition_hooks["inverse_backend"]["dual_track"] is True
        assert "albedo_delta_e00" in r_inv.metrics

        # 4. spatial_memory
        r_sp = runner.run_scenario(
            "t5_spatia_corridor_200f_memory", seed=42, resolution=(16, 16), num_frames=5
        )
        assert r_sp.error is None
        assert r_sp.condition_hooks["spatial_memory"]["active"] is True
        assert r_sp.condition_hooks["spatial_memory"]["consistency_checked"] is True
        assert "condition_hooks" in r_sp.to_dict()

    def test_scenario_expected_perceptual_keys_never_dropped(self) -> None:
        """Fix bench_runner.py:496: dino_cosine_sim and lpips_vgg stay in required_keys."""
        adapter = MockVideoAdapter()
        runner = BenchPipelineRunner(adapter, gate_profile="track_b_video")

        r_mug = runner.run_scenario(
            "t1_ext_gso_ceramic_mug", seed=42, resolution=(32, 32), num_frames=4
        )
        assert r_mug.error is None
        assert "dino_cosine_sim" in r_mug.metrics
        assert "dino_cosine_sim" in r_mug.required_keys
        assert "psnr_db" in r_mug.required_keys
        assert "ssim" in r_mug.required_keys
        assert "chamfer_mm" in r_mug.required_keys

        r_sneaker = runner.run_scenario(
            "t2_ext_gso_sneaker_orbit", seed=42, resolution=(32, 32), num_frames=4
        )
        assert r_sneaker.error is None
        assert "lpips_vgg" in r_sneaker.metrics
        assert "lpips_vgg" in r_sneaker.required_keys
        assert "psnr_db" in r_sneaker.required_keys
        assert "chamfer_mm" in r_sneaker.required_keys

    def test_runner_strict_neural_features_forwarded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import builtins

        real_import = builtins.__import__

        def _block_heavy(name: str, *args: Any, **kwargs: Any) -> Any:
            if name in ("torch", "torchvision", "transformers", "lpips") or name.startswith(
                ("torch.", "torchvision.", "transformers.", "lpips.")
            ):
                raise ImportError(f"Blocked {name}")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _block_heavy)
        runner = BenchPipelineRunner(
            MockVideoAdapter(),
            gate_profile="track_b_video",
            strict_neural_features=True,
        )
        report = runner.run_scenario(
            "t1_ext_gso_ceramic_mug", seed=42, resolution=(32, 32), num_frames=4
        )
        assert report.error is not None
        assert "DINOv2" in report.error or "torch" in report.error
