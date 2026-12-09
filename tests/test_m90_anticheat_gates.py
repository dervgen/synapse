"""Anti-cheat gate regression suite for PLAN-M90 (NEG-M90-01 .. NEG-M90-06).

Locks all 6 evaluation integrity invariants introduced across PR-M90-01..05:
- NEG-M90-01: 100x watertight scale bridge (`is_watertight` <-> `watertight_pct`).
- NEG-M90-02: Anti-skip-missing fail-closed gates in `evaluate_bundle` & `compare_runs`.
- NEG-M90-03: Proxy FVD hard rejection & `strict_neural_features=True` fail-closed Exit 30.
- NEG-M90-04: `4track.v2` dual-section leaderboard never promotes `mock_clean` as real winner.
- NEG-M90-05: `run_4track_baseline.py` enforces `T=4k+1`, honest `gate_pass_rate`, and `is_mock=True`.
- NEG-M90-06: `t5_spatia_corridor_200f_memory` runs without `spatial_memory` bool crash and
  enforces every `scenario.expected` key inside `required_keys`.
"""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.adapters.base import (
    PreparedConditionPayload,
    VideoGenerationConfig,
    VideoResult,
)
from synapse.adapters.mock import MockVideoAdapter
from synapse.adapters.wan import LocalCallableBackend, WanAdapter
from synapse.bench.compare import (
    LEADERBOARD_SCHEMA_VERSION,
    TRACK_DEFINITIONS,
    aggregate_four_track_scores,
    compare_runs,
)
from synapse.bench.scenario import load_scenario
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.fgpp import CameraParams, FGPPFrame
from synapse.metrics.perceptual import dino_cosine_sim, lpips_vgg
from synapse.metrics.profiles import evaluate_gate, normalize_metric_dict
from synapse.metrics.temporal import compute_fvd_from_videos
from synapse.pipeline._bench_bundle_eval import _compute_metrics, evaluate_bundle
from synapse.pipeline.bench_runner import BenchPipelineRunner

from scripts.run_4track_baseline import (
    SYNTHETIC_GEOMETRY_PROBE_MODE,
    _evaluate_track1_geometry,
    generate_four_track_baseline,
)
from scripts.run_4track_baseline import main as baseline_main

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _full_14_metrics(
    *,
    chamfer_mm: float = 2.0,
    f_score_1mm: float = 0.90,
    uv_stretch: float = 0.20,
    is_watertight: float = 1.0,
    fvd: float = 20.0,
    temporal_warp_error: float = 0.005,
    foot_sliding_cm: float = 0.15,
    bone_length_drift_pct: float = 0.5,
    volume_breathing_pct: float = 1.0,
    silhouette_iou: float = 0.92,
    depth_rmse_m: float = 0.02,
    border_ring_ciede2000: float = 1.0,
    albedo_delta_e00: float = 1.0,
    light_dir_error_deg: float = 5.0,
) -> dict[str, float]:
    return {
        "chamfer_mm": chamfer_mm,
        "f_score_1mm": f_score_1mm,
        "uv_stretch": uv_stretch,
        "is_watertight": is_watertight,
        "fvd": fvd,
        "temporal_warp_error": temporal_warp_error,
        "foot_sliding_cm": foot_sliding_cm,
        "bone_length_drift_pct": bone_length_drift_pct,
        "volume_breathing_pct": volume_breathing_pct,
        "silhouette_iou": silhouette_iou,
        "depth_rmse_m": depth_rmse_m,
        "border_ring_ciede2000": border_ring_ciede2000,
        "albedo_delta_e00": albedo_delta_e00,
        "light_dir_error_deg": light_dir_error_deg,
    }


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


def _make_fgpp_frames(n_frames: int = 5, h: int = 16, w: int = 16) -> list[FGPPFrame]:
    rng = np.random.default_rng(9005)
    frames: list[FGPPFrame] = []
    for i in range(n_frames):
        depth = rng.uniform(1.0, 4.0, size=(h, w)).astype(np.float32)
        wn = np.zeros((h, w, 3), dtype=np.float32)
        wn[..., 2] = 1.0
        mv = rng.uniform(-1.0, 1.0, size=(h, w, 2)).astype(np.float32)
        bc = rng.uniform(0.2, 0.8, size=(h, w, 3)).astype(np.float32)
        rad = np.clip(bc * 0.8 + 0.03 * i, 0.05, 0.95).astype(np.float32)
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


def _create_full_eval_bundle(tmp_path: Path) -> Path:
    from synapse.style.aces_color import linear_to_srgb

    bundle = tmp_path / "neg_m90_02_bundle"
    frames_dir = bundle / "frames"
    fgpp_dir = bundle / "fgpp"
    frames_dir.mkdir(parents=True)
    fgpp_dir.mkdir(parents=True)

    fgpp_frames = _make_fgpp_frames(n_frames=5, h=16, w=16)
    for i, f in enumerate(fgpp_frames):
        rad = np.asarray(f.direct_radiance, dtype=np.float32)
        srgb = np.clip(linear_to_srgb(rad), 0.0, 1.0)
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
        np.save(str(fgpp_dir / f"direct_radiance_{i:04d}.npy"), rad)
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
    np.savez(str(bundle / "gt_mesh.npz"), vertices=verts, faces=faces, uvs=uvs)
    np.savez(
        str(bundle / "pred_mesh.npz"),
        vertices=verts,
        faces=faces,
        uvs=uvs,
        vertices_per_frame=np.stack([verts for _ in range(5)], axis=0),
    )
    np.savez(
        str(bundle / "kinematics.npz"),
        foot_positions=np.zeros((5, 2, 3), dtype=np.float64),
        foot_contacts=np.ones((5, 2), dtype=bool),
        bone_lengths=np.ones((5, 2), dtype=np.float64),
    )
    (bundle / "metadata.json").write_text(json.dumps({"scene_id": "neg_m90_02"}), encoding="utf-8")
    return bundle


# ---------------------------------------------------------------------------
# NEG-M90-01: 100x Watertight Scale Bridge
# ---------------------------------------------------------------------------


def test_neg_m90_01_watertight_100x_scale_and_track_a_gate() -> None:
    """NEG-M90-01: is_watertight=1.0 -> watertight_pct=100.0; is_watertight=0.0 fails track_a_asset."""
    norm_wt = normalize_metric_dict({"is_watertight": 1.0})
    assert norm_wt["watertight_pct"] == pytest.approx(100.0)
    assert norm_wt["is_watertight"] == pytest.approx(1.0)

    norm_open = normalize_metric_dict({"is_watertight": 0.0})
    assert norm_open["watertight_pct"] == pytest.approx(0.0)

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

    verdict_half = evaluate_gate(
        {"is_watertight": 0.5},
        profile="track_a_asset",
        required_keys=["watertight_pct"],
    )
    assert verdict_half.passed is False


# ---------------------------------------------------------------------------
# NEG-M90-02: Anti-Skip-Missing Fail-Closed Gate & Proportional Score Penalty
# ---------------------------------------------------------------------------


def test_neg_m90_02_dropping_required_metric_fails_bundle_and_lowers_compare_score(
    tmp_path: Path,
) -> None:
    """NEG-M90-02: dropping any required metric fails evaluate_bundle & lowers compare_runs score."""
    bundle = _create_full_eval_bundle(tmp_path)
    baseline = evaluate_bundle(bundle, profile="track_b_video")
    assert "chamfer_mm" in baseline
    assert "fvd" in baseline

    # Drop pred_mesh.npz -> chamfer_mm / f_score_1mm / watertight_pct missing => FAIL
    (bundle / "pred_mesh.npz").unlink()
    after_drop_mesh = evaluate_bundle(bundle, profile="track_b_video")
    assert after_drop_mesh["passed"] is False
    assert after_drop_mesh["gate_passed"] == 0.0
    assert after_drop_mesh["coverage_ratio"] < 1.0
    assert "chamfer_mm" in after_drop_mesh["missing_required_metrics"]

    # Also drop direct_radiance -> fvd missing => FAIL with even lower coverage
    for p in (bundle / "fgpp").glob("direct_radiance_*.npy"):
        p.unlink()
    after_drop_fvd = evaluate_bundle(bundle, profile="track_b_video")
    assert after_drop_fvd["passed"] is False
    assert "fvd" in after_drop_fvd["missing_required_metrics"]
    assert after_drop_fvd["coverage_ratio"] < after_drop_mesh["coverage_ratio"]

    # compare_runs: dropping ANY metric lowers score proportionally (zero skip-missing inflation)
    full_metrics = _full_14_metrics()
    full_path = tmp_path / "full_real.json"
    full_path.write_text(
        json.dumps({"adapter_id": "wan21_full", "metrics": full_metrics}),
        encoding="utf-8",
    )

    # Drop 1 metric from each track and verify strict score & coverage drop
    for dropped_key in ("chamfer_mm", "fvd", "silhouette_iou", "albedo_delta_e00"):
        partial = {k: v for k, v in full_metrics.items() if k != dropped_key}
        part_path = tmp_path / f"drop_{dropped_key}.json"
        part_path.write_text(
            json.dumps({"adapter_id": f"wan21_no_{dropped_key}", "metrics": partial}),
            encoding="utf-8",
        )
        rep = compare_runs([full_path, part_path], strict_coverage=True)
        by_name = {r.model_name: r for r in rep.rows}
        full_row = by_name["wan21_full"]
        part_row = by_name[f"wan21_no_{dropped_key}"]

        assert rep.real_overall_winner == "wan21_full"
        assert rep.overall_winner == "wan21_full"
        assert rep.passed is False
        assert full_row.coverage_ratio == pytest.approx(1.0)
        assert part_row.coverage_ratio == pytest.approx(13.0 / 14.0, abs=1e-5)
        assert part_row.incomplete is True
        assert part_row.passed is False
        assert dropped_key in part_row.missing_metrics
        assert part_row.overall_score < full_row.overall_score

    # Cherry-picking 1 perfect metric out of 14 cannot inflate score above 0.25/4 = 0.0625
    cherry_path = tmp_path / "cherry.json"
    cherry_path.write_text(
        json.dumps({"adapter_id": "cherry_1_of_14", "metrics": {"chamfer_mm": 0.0}}),
        encoding="utf-8",
    )
    rep_cherry = compare_runs([full_path, cherry_path])
    by_name = {r.model_name: r for r in rep_cherry.rows}
    assert len(TRACK_DEFINITIONS) == 4
    assert by_name["cherry_1_of_14"].overall_score == pytest.approx(0.0625, abs=1e-6)
    assert by_name["cherry_1_of_14"].coverage_ratio == pytest.approx(1.0 / 14.0, abs=1e-5)
    assert rep_cherry.real_overall_winner == "wan21_full"


# ---------------------------------------------------------------------------
# NEG-M90-03: Proxy FVD Hard Rejection & Strict Neural Features Exit 30
# ---------------------------------------------------------------------------


def test_neg_m90_03_fvd_proxy_rejected_and_strict_neural_exits_30(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEG-M90-03: fvd_is_proxy=True fails evaluate_gate; strict_neural_features=True exits 30."""
    # Proxy FVD is rejected even with artificially low FVD score
    verdict_proxy_bool = evaluate_gate(
        {"fvd": 1.0, "fvd_is_proxy": True},
        profile="track_b_video",
        required_keys=["fvd"],
    )
    assert verdict_proxy_bool.passed is False
    assert any(v.metric_name == "fvd" for v in verdict_proxy_bool.violations)

    verdict_proxy_num = evaluate_gate(
        {"fvd": 1.0, "fvd_is_proxy": 1.0},
        profile="track_b_video",
        required_keys=["fvd"],
    )
    assert verdict_proxy_num.passed is False
    assert any(v.metric_name == "fvd" for v in verdict_proxy_num.violations)

    # Real (non-proxy) FVD within threshold passes
    verdict_real = evaluate_gate(
        {"fvd": 12.0, "fvd_is_proxy": False},
        profile="track_b_video",
        required_keys=["fvd"],
    )
    assert verdict_real.passed is True

    # Simulate unavailable neural backbones/weights -> strict_neural_features=True raises Exit 30
    real_import = builtins.__import__

    def _block_heavy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("torch", "torchvision", "transformers", "lpips") or name.startswith(
            ("torch.", "torchvision.", "transformers.", "lpips.")
        ):
            raise ImportError(f"Simulated unavailable neural weights: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_heavy)

    rng = np.random.default_rng(13)
    img_a = rng.integers(20, 220, size=(32, 32, 3), dtype=np.uint8)
    img_b = rng.integers(20, 220, size=(32, 32, 3), dtype=np.uint8)
    vids_a = rng.random((2, 5, 16, 16, 3)).astype(np.float32)
    vids_b = rng.random((2, 5, 16, 16, 3)).astype(np.float32)

    with pytest.raises(BackendUnavailableError) as e_fvd:
        compute_fvd_from_videos(vids_a, vids_b, strict_neural_features=True)
    assert e_fvd.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    with pytest.raises(BackendUnavailableError) as e_dino:
        dino_cosine_sim(img_a, img_b, strict_neural_features=True)
    assert e_dino.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    with pytest.raises(BackendUnavailableError) as e_lpips:
        lpips_vgg(img_a, img_b, strict_neural_features=True)
    assert e_lpips.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    fgpp_frames = _make_fgpp_frames(n_frames=5, h=16, w=16)
    vr = VideoResult(
        frames_srgb_u8=np.full((5, 16, 16, 3), 120, dtype=np.uint8),
        fps=24.0,
        seed=42,
        adapter_id="wan21_test",
    )
    with pytest.raises(BackendUnavailableError) as e_bundle:
        _compute_metrics(fgpp_frames, vr, strict_neural_features=True)
    assert e_bundle.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


# ---------------------------------------------------------------------------
# NEG-M90-04: 4track.v2 Leaderboard Never Promotes Mock into real_models
# ---------------------------------------------------------------------------


def test_neg_m90_04_leaderboard_never_promotes_mock_into_real_models() -> None:
    """NEG-M90-04: mock_clean never enters real_models or real_overall_winner."""
    perfect_mock_metrics = _full_14_metrics(
        chamfer_mm=0.0,
        f_score_1mm=1.0,
        uv_stretch=0.0,
        is_watertight=1.0,
        fvd=0.0,
        temporal_warp_error=0.0,
        foot_sliding_cm=0.0,
        bone_length_drift_pct=0.0,
        volume_breathing_pct=0.0,
        silhouette_iou=1.0,
        depth_rmse_m=0.0,
        border_ring_ciede2000=0.0,
        albedo_delta_e00=0.0,
        light_dir_error_deg=0.0,
    )
    mock_clean_payload: dict[str, Any] = {
        "adapter_id": "mock_clean",
        "is_mock": True,
        "git_sha": "deadbee",
        "timestamp_utc": "2026-12-09T00:00:00Z",
        "hardware": "cpu (x86_64)",
        "fvd_is_proxy": True,
        "metrics": perfect_mock_metrics,
    }
    mock_perturbed_payload: dict[str, Any] = {
        "adapter_id": "mock_perturbed_baseline",
        "metrics": _full_14_metrics(chamfer_mm=15.0, f_score_1mm=0.2, fvd=150.0),
    }

    # Case 1: Mock-only comparison -> real_models=[], real_overall_winner=None
    mock_only = aggregate_four_track_scores(
        {"mock_clean": mock_clean_payload, "mock_perturbed_baseline": mock_perturbed_payload}
    )
    assert mock_only.schema_version == LEADERBOARD_SCHEMA_VERSION
    assert mock_only.real_models == []
    assert mock_only.real_overall_winner is None
    assert mock_only.overall_winner is None
    assert mock_only.mock_reference_winner == "mock_clean"
    assert len(mock_only.mock_references) == 2

    mock_only_dict = mock_only.to_dict()
    assert mock_only_dict["schema_version"] == "4track.v2"
    assert mock_only_dict["real_models"] == []
    assert mock_only_dict["real_overall_winner"] is None
    assert mock_only_dict["overall_winner"] is None
    assert mock_only_dict["mock_reference_winner"] == "mock_clean"
    assert len(mock_only_dict["mock_references"]) == 2
    assert len(mock_only_dict["models"]) == 2

    # Case 2: Even with allow_mock_winner=True, real_overall_winner stays None
    mock_optin = aggregate_four_track_scores(
        {"mock_clean": mock_clean_payload, "mock_perturbed_baseline": mock_perturbed_payload},
        allow_mock_winner=True,
    )
    assert mock_optin.real_overall_winner is None
    assert mock_optin.overall_winner == "mock_clean"

    # Case 3: strict_real_models=True fails mock-only and forces overall_winner=None
    mock_strict = aggregate_four_track_scores(
        {"mock_clean": mock_clean_payload, "mock_perturbed_baseline": mock_perturbed_payload},
        strict_real_models=True,
        allow_mock_winner=True,
    )
    assert mock_strict.real_overall_winner is None
    assert mock_strict.overall_winner is None
    assert mock_strict.passed is False

    # Case 4: Real model with LOWER score STILL beats perfect mock_clean in real_overall_winner
    real_model_payload: dict[str, Any] = {
        "adapter_id": "wan21_l4_real",
        "is_mock": False,
        "git_sha": "abc1234",
        "timestamp_utc": "2026-12-09T01:00:00Z",
        "hardware": "NVIDIA L4 24GB",
        "fvd_is_proxy": False,
        "metrics": _full_14_metrics(chamfer_mm=6.0, f_score_1mm=0.70, fvd=60.0),
    }
    # Disguised label with is_mock=True must also be quarantined into mock_references
    disguised_mock_payload: dict[str, Any] = {
        "adapter_id": "synthetic_spoof",
        "is_mock": True,
        "metrics": perfect_mock_metrics,
    }
    mixed = aggregate_four_track_scores(
        {
            "wan21_l4_real": real_model_payload,
            "mock_clean": mock_clean_payload,
            "synthetic_spoof": disguised_mock_payload,
        }
    )
    assert [r.model_name for r in mixed.real_models] == ["wan21_l4_real"]
    assert {r.model_name for r in mixed.mock_references} == {"mock_clean", "synthetic_spoof"}
    assert mixed.real_overall_winner == "wan21_l4_real"
    assert mixed.overall_winner == "wan21_l4_real"
    assert mixed.mock_reference_winner in {"mock_clean", "synthetic_spoof"}
    assert all(w == "wan21_l4_real" for w in mixed.track_winners.values())

    real_row = mixed.real_models[0]
    assert real_row.is_mock is False
    assert real_row.git_sha == "abc1234"
    assert real_row.timestamp_utc == "2026-12-09T01:00:00Z"
    assert real_row.hardware == "NVIDIA L4 24GB"
    assert real_row.fvd_is_proxy is False
    assert real_row.coverage_ratio == pytest.approx(1.0)

    # Case 5: Checked-in leaderboard.json conforms honestly to 4track.v2 & Tier-S until M94-06 Tier-G
    checked_in = json.loads(
        (_REPO_ROOT / "data" / "baselines" / "synapse_bench_4track" / "leaderboard.json").read_text(
            encoding="utf-8"
        )
    )
    assert checked_in["schema_version"] == "4track.v2"
    assert checked_in["coverage_ratio"] == pytest.approx(1.0)
    assert checked_in["missing_metrics"] == []
    assert checked_in["incomplete"] is False
    assert checked_in["provenance_tier"] in {"Tier-S", "Tier-C", "Tier-G"}
    real_names = {r["model_name"] for r in checked_in["real_models"]}
    mock_names = {r["model_name"] for r in checked_in["mock_references"]}
    assert "mock_clean" not in real_names
    assert "mock_clean" in mock_names
    assert all(r["is_mock"] is False for r in checked_in["real_models"])
    if checked_in["provenance_tier"] == "Tier-G":
        assert checked_in["real_overall_winner"] in real_names
        assert checked_in["overall_winner"] == checked_in["real_overall_winner"]
    else:
        assert checked_in["real_overall_winner"] is None
        assert checked_in["overall_winner"] is None
    assert checked_in["mock_reference_winner"] == "mock_clean"


# ---------------------------------------------------------------------------
# NEG-M90-05: run_4track_baseline.py Enforces 4k+1, Honest Gate Rate, is_mock
# ---------------------------------------------------------------------------


def test_neg_m90_05_baseline_runner_rejects_non_4k_plus_1_and_records_honest_gates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NEG-M90-05: run_4track_baseline rejects non-4k+1 frames and tags is_mock + gate_pass_rate."""
    # Direct API rejects non-4k+1 frame counts (4, 6, 1, 0) with ExitCode 10
    for bad_frames in (0, 1, 4, 6, 8):
        with pytest.raises(ContractValidationError) as exc_info:
            generate_four_track_baseline(
                output_dir=tmp_path / f"bad_{bad_frames}",
                num_frames=bad_frames,
                limit=1,
            )
        assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR

    # CLI rejects --num-frames 4 with ExitCode 10 and structured JSON error + agent_fix_hint
    capsys.readouterr()
    rc = baseline_main(["--output-dir", str(tmp_path / "cli_bad"), "--num-frames", "4", "--json"])
    assert rc == int(ExitCode.CONTRACT_ERROR)
    err_json = json.loads(capsys.readouterr().out)
    assert err_json["exit_code"] == int(ExitCode.CONTRACT_ERROR)
    assert "agent_fix_hint" in err_json

    # Self-comparison probe is explicitly labelled synthetic_self_probe
    probe = _evaluate_track1_geometry(0.0, seed=42)
    assert probe["geometry_probe_mode"] == SYNTHETIC_GEOMETRY_PROBE_MODE

    # Valid T=5 (4*1 + 1) succeeds and emits honest gate_pass_rate + is_mock=True + 4track.v2
    out_dir = tmp_path / "valid_5f"
    res = generate_four_track_baseline(
        output_dir=out_dir,
        seed=42,
        resolution=32,
        num_frames=5,
        limit=2,
    )
    assert res["status"] == "ok"
    assert res["schema_version"] == "4track.v2"
    assert res["num_frames"] == 5
    assert res["is_mock"] is True
    assert res["geometry_probe_mode"] == SYNTHETIC_GEOMETRY_PROBE_MODE
    assert res["real_overall_winner"] is None
    assert res["overall_winner"] is None
    assert res["mock_reference_winner"] == "mock_clean"
    assert res["scenarios_passed"] + res["scenarios_failed"] == 2
    assert res["gate_pass_rate"] == pytest.approx(res["scenarios_passed"] / 2.0)

    clean_payload = json.loads((out_dir / "mock_clean.json").read_text(encoding="utf-8"))
    assert clean_payload["is_mock"] is True
    assert clean_payload["num_frames"] == 5
    assert clean_payload["geometry_probe_mode"] == SYNTHETIC_GEOMETRY_PROBE_MODE
    assert clean_payload["metrics"]["geometry_probe_mode"] == SYNTHETIC_GEOMETRY_PROBE_MODE
    assert isinstance(clean_payload["git_sha"], str) and clean_payload["git_sha"]
    assert isinstance(clean_payload["timestamp_utc"], str) and clean_payload["timestamp_utc"]
    assert isinstance(clean_payload["hardware"], str) and clean_payload["hardware"]
    expected_passed = sum(
        1
        for r in clean_payload["reports"]
        if r.get("error") is None and bool((r.get("gate_verdict") or {}).get("passed"))
    )
    assert clean_payload["scenarios_passed"] == expected_passed
    assert clean_payload["scenarios_failed"] == len(clean_payload["reports"]) - expected_passed
    assert clean_payload["gate_pass_rate"] == pytest.approx(
        expected_passed / len(clean_payload["reports"])
    )

    lb = json.loads((out_dir / "leaderboard.json").read_text(encoding="utf-8"))
    assert lb["schema_version"] == "4track.v2"
    assert lb["real_models"] == []
    assert lb["real_overall_winner"] is None
    assert lb["overall_winner"] is None
    assert lb["mock_reference_winner"] == "mock_clean"


# ---------------------------------------------------------------------------
# NEG-M90-06: Spatia 200f SpatialMemory Bool Fix & scenario.expected Enforcement
# ---------------------------------------------------------------------------


def _fake_wan_backend(
    payload: PreparedConditionPayload,
    cfg: VideoGenerationConfig,
) -> np.ndarray:
    del payload
    rng = np.random.default_rng(cfg.seed)
    return rng.integers(32, 224, size=(cfg.num_frames, cfg.height, cfg.width, 3), dtype=np.uint8)


def test_neg_m90_06_spatia_corridor_no_bool_crash_and_enforces_expected_keys() -> None:
    """NEG-M90-06: t5_spatia_corridor_200f_memory runs cleanly and enforces scenario.expected."""
    spatia_scenario = load_scenario("t5_spatia_corridor_200f_memory")
    spatia_expected = spatia_scenario.expected.to_dict()
    assert spatia_scenario.conditions.get("spatial_memory") is True
    assert len(spatia_expected) >= 3

    adapter = WanAdapter(backend=LocalCallableBackend(_fake_wan_backend))
    runner = BenchPipelineRunner(adapter, gate_profile="track_b_video")
    report = runner.run_scenario(
        scenario_name="t5_spatia_corridor_200f_memory",
        seed=42,
        resolution=(16, 16),
        num_frames=17,
    )
    assert report.error is None, f"Spatia scenario crashed: {report.error}"
    assert report.condition_hooks["spatial_memory"]["active"] is True
    assert report.condition_hooks["spatial_memory"]["consistency_checked"] is True
    assert report.gate_verdict is not None
    for expected_key in spatia_expected:
        assert expected_key in report.required_keys, (
            f"Expected metric {expected_key!r} dropped from required_keys: {report.required_keys}"
        )

    # Perceptual expected keys (e.g. dino_cosine_sim) must never be silently dropped either
    mug_scenario = load_scenario("t1_ext_gso_ceramic_mug")
    mug_expected = mug_scenario.expected.to_dict()
    assert "dino_cosine_sim" in mug_expected
    mock_runner = BenchPipelineRunner(MockVideoAdapter(), gate_profile="track_b_video")
    mug_report = mock_runner.run_scenario(
        scenario_name="t1_ext_gso_ceramic_mug",
        seed=42,
        resolution=(32, 32),
        num_frames=5,
    )
    assert mug_report.error is None
    for expected_key in mug_expected:
        assert expected_key in mug_report.required_keys
