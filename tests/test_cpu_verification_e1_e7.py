"""Unit and end-to-end verification tests for ``scripts/run_cpu_verification.py`` (E1-E7).

Validates PR-M91-01 requirements:
  - Full E1-E7 registration and ``--exp all`` execution with provenance fields.
  - E1 quantitative Clean vs Defect comparison (PSNR, IoU, flicker, warp, depth, normal).
  - E4 spec-compliant ``.safetensors`` header/payload writing & ``MultiLoRAManager`` SHA-256 checks.
  - E5 exact 50-scenario catalogue + live T1-T5 ``BenchPipelineRunner`` execution
    (>= 10 scenarios including ``t5_spatia_corridor_200f_memory``).
  - E6 genuine multi-view ``ReconPipeline`` roundtrip (>= 3.0x Chamfer differential) and
    ``--require-aether-geo`` fail-closed ExitCode 30 contract.
  - E7 real ``CompositeRewardModel`` + ``AnalyticalPhysicsEvaluator`` + ``RewardHackingDetector``
    + ``RLRSIClosedLoopOrchestrator`` with negative ExitCode 60 / ExitCode 61 checks and
    zero fabricated ``_mk_report`` stubs.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from synapse.bridge.aether_bridge import has_aether_geo
from synapse.errors import BackendUnavailableError, ExitCode
from synapse.fgpp import CameraParams, FGPPFrame, FGPPSequence

from scripts import run_cpu_verification as rcv


def _make_synthetic_fgpp_sequence(
    *,
    num_frames: int = 5,
    height: int = 64,
    width: int = 64,
    fps: float = 24.0,
) -> FGPPSequence:
    """Build a deterministic in-memory FGPPSequence with 2 foreground entities and background."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / float(max(width - 1, 1))
    v = yy / float(max(height - 1, 1))

    frames: list[FGPPFrame] = []
    for t in range(num_frames):
        dx = float(t) * 0.5
        # Two non-overlapping foreground discs (entity 101 and entity 202)
        c1_x = width * 0.35 + dx
        c1_y = height * 0.50
        c2_x = width * 0.70 + dx
        c2_y = height * 0.50
        r1 = min(height, width) * 0.18
        r2 = min(height, width) * 0.15

        mask1 = ((xx - c1_x) ** 2 + (yy - c1_y) ** 2) <= r1 * r1
        mask2 = ((xx - c2_x) ** 2 + (yy - c2_y) ** 2) <= r2 * r2
        fg = mask1 | mask2

        depth = np.full((height, width), 12.0, dtype=np.float32)
        depth[mask1] = 3.2 + 0.4 * u[mask1]
        depth[mask2] = 4.6 + 0.4 * v[mask2]

        # Unit normals tilted smoothly across discs
        normal = np.zeros((height, width, 3), dtype=np.float32)
        normal[..., 2] = 1.0
        nx1 = (xx[mask1] - c1_x) / max(r1, 1.0)
        ny1 = (yy[mask1] - c1_y) / max(r1, 1.0)
        nz1 = np.sqrt(np.maximum(1.0 - np.clip(nx1 * nx1 + ny1 * ny1, 0.0, 0.99), 0.01))
        normal[mask1, 0] = nx1
        normal[mask1, 1] = ny1
        normal[mask1, 2] = nz1

        nx2 = (xx[mask2] - c2_x) / max(r2, 1.0)
        ny2 = (yy[mask2] - c2_y) / max(r2, 1.0)
        nz2 = np.sqrt(np.maximum(1.0 - np.clip(nx2 * nx2 + ny2 * ny2, 0.0, 0.99), 0.01))
        normal[mask2, 0] = nx2
        normal[mask2, 1] = ny2
        normal[mask2, 2] = nz2

        base_color = np.zeros((height, width, 3), dtype=np.float32)
        base_color[mask1] = np.array([0.78, 0.32, 0.24], dtype=np.float32)
        base_color[mask2] = np.array([0.24, 0.56, 0.80], dtype=np.float32)

        # Smooth Lambertian-like studio radiance (avoids flat step-edge artifacts in 16px LAB ring)
        bg_grad = (0.40 + 0.12 * u + 0.08 * v)[..., np.newaxis]
        direct_radiance = bg_grad * np.array([1.0, 0.98, 0.95], dtype=np.float32)
        shade1 = np.clip(0.35 + 0.65 * normal[mask1, 2], 0.0, 1.0)[:, np.newaxis]
        shade2 = np.clip(0.35 + 0.65 * normal[mask2, 2], 0.0, 1.0)[:, np.newaxis]
        direct_radiance[mask1] = shade1 * np.array([0.62, 0.46, 0.42], dtype=np.float32)
        direct_radiance[mask2] = shade2 * np.array([0.42, 0.52, 0.60], dtype=np.float32)

        crypto = np.zeros((height, width), dtype=np.uint32)
        crypto[mask1] = np.uint32(101)
        crypto[mask2] = np.uint32(202)

        mv = np.zeros((height, width, 2), dtype=np.float16)
        mv[fg, 0] = np.float16(0.5)

        cam = CameraParams(
            width=width,
            height=height,
            fx=float(width),
            fy=float(width),
            cx=float(width) / 2.0,
            cy=float(height) / 2.0,
        )
        frames.append(
            FGPPFrame(
                frame_index=t,
                camera=cam,
                depth=depth,
                world_normal=normal.astype(np.float16),
                motion_vector=mv,
                base_color=base_color.astype(np.float16),
                direct_radiance=direct_radiance.astype(np.float16),
                cryptomatte_id=crypto,
            )
        )

    return FGPPSequence(frames=frames, fps=fps)


def test_source_has_no_legacy_stubs_or_fake_safetensors() -> None:
    """Anti-regression guard: no _mk_report stub or fake b'safetensors_hero' bytes."""
    src = Path(rcv.__file__).read_text(encoding="utf-8")
    assert "def _mk_report(" not in src
    assert 'b"safetensors_hero"' not in src
    assert "b'safetensors_hero'" not in src
    assert "allow_fallback=True" not in src
    assert "normal_angular_error_deg(gt_n, gt_n" not in src


def test_e1_conditioning_ablation_clean_strictly_outperforms_defect() -> None:
    """E1 computes real PSNR, IoU, flicker, warp, depth RMSE & normal error; Clean > Defect."""
    seq_b = _make_synthetic_fgpp_sequence(num_frames=6, height=64, width=64)
    seq_a = _make_synthetic_fgpp_sequence(num_frames=6, height=64, width=64)

    res = rcv._verify_e1_conditioning_ablation(seq_b, seq_a)
    assert res["status"] == "PASS"
    assert res["clean_strictly_outperforms_defect"] is True

    clean = res["clean_metrics"]
    defect = res["defect_metrics"]
    assert clean["psnr_db"] > defect["psnr_db"]
    assert clean["silhouette_iou"] > defect["silhouette_iou"]
    assert clean["flicker_score"] < defect["flicker_score"]
    assert clean["temporal_warp_error"] < defect["temporal_warp_error"]
    assert clean["depth_rmse_m"] < defect["depth_rmse_m"]
    assert clean["normal_angular_error_deg"] < defect["normal_angular_error_deg"]


def test_e1_clean_depth_and_normal_derived_from_wan_ctrl_tensor_with_rotated_camera() -> None:
    """E1 recovers clean depth & world normal from WanAdapter ctrl_b even with non-identity camera."""
    seq_b = _make_synthetic_fgpp_sequence(num_frames=5, height=48, width=48)
    seq_a = _make_synthetic_fgpp_sequence(num_frames=5, height=48, width=48)
    theta = 0.65
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
    rot_y = np.eye(4, dtype=np.float64)
    rot_y[0, 0] = cos_t
    rot_y[0, 2] = sin_t
    rot_y[2, 0] = -sin_t
    rot_y[2, 2] = cos_t
    for fr in seq_b.frames:
        fr.camera.view_matrix = rot_y.copy()
        fr.camera.world_matrix = rot_y.T.copy()

    res = rcv._verify_e1_conditioning_ablation(seq_b, seq_a)
    assert res["status"] == "PASS"
    assert res["clean_metrics"]["depth_rmse_m"] < 1e-3
    assert res["clean_metrics"]["normal_angular_error_deg"] < 0.1
    assert res["clean_metrics"]["depth_rmse_m"] < res["defect_metrics"]["depth_rmse_m"]
    assert (
        res["clean_metrics"]["normal_angular_error_deg"]
        < res["defect_metrics"]["normal_angular_error_deg"]
    )


def test_e4_feature_store_and_valid_safetensors_roundtrip(tmp_path: Path) -> None:
    """E4 writes genuine spec-compliant .safetensors headers and passes MultiLoRAManager checks."""
    # Direct wire-format header verification
    sample_file = tmp_path / "probe.safetensors"
    weights = {
        "spatial_attn.to_q.lora_A.weight": np.ones((8, 16), dtype=np.float32) * 0.25,
        "spatial_attn.to_q.lora_B.weight": np.ones((16, 8), dtype=np.float32) * -0.5,
    }
    raw = rcv._write_valid_safetensors(sample_file, weights)
    header_len = int(struct.unpack("<Q", raw[:8])[0])
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    assert "spatial_attn.to_q.lora_A.weight" in header
    assert header["spatial_attn.to_q.lora_A.weight"]["dtype"] == "F32"
    assert header["spatial_attn.to_q.lora_A.weight"]["shape"] == [8, 16]

    parsed = rcv._parse_and_validate_safetensors(sample_file)
    for k, expected in weights.items():
        assert np.allclose(parsed[k], expected, atol=1e-6)

    # Full E4 stage verification
    seq_a = _make_synthetic_fgpp_sequence(num_frames=5, height=64, width=64)
    res = rcv._verify_e4_feature_store_and_multi_lora(seq_a)
    assert res["status"] == "PASS"
    assert res["safetensors_valid_headers"] is True
    assert res["safetensors_sha256_tamper_rejected"] is True
    assert res["lora_a_bytes"] > 100
    assert res["lora_b_bytes"] > 100
    assert res["orthogonalized_cosine_sim"] < 1e-5
    assert res["multi_lora_mask_leakage"] == 0.0


def test_e5_whitebox_and_50_scenarios_live_runner() -> None:
    """E5 enforces len(scenarios) == 50 and runs >= 10 T1-T5 scenarios incl. spatia corridor."""
    res = rcv._verify_e5_whitebox_and_synapse_bench(
        subset_resolution=(32, 32),
        subset_num_frames=3,
    )
    assert res["status"] == "PASS"
    assert res["synapse_bench_total_scenarios"] == 50
    assert res["scenarios_executed"] >= 10
    assert res["spatia_corridor_verified"] is True
    assert "t5_spatia_corridor_200f_memory" in res["executed_scenario_ids"]
    assert res["mean_coverage_ratio"] > 0.0
    assert set(res["tier_summary"].keys()) == {"T1", "T2", "T3", "T4", "T5"}


def test_e6_inverse_digital_twin_roundtrip_and_require_native_flag(tmp_path: Path) -> None:
    """E6 runs genuine ReconPipeline roundtrip with >= 3.0x Chamfer differential & fail-closed flag."""
    res = rcv._verify_e6_inverse_digital_twin(require_aether_geo=False)
    assert res["status"] == "PASS"
    assert res["aether_geo_native"] is has_aether_geo()
    assert res["clean_manifold_verified"] is True
    assert res["clean_chamfer_mm"] > 0.0
    assert res["corrupt_chamfer_mm"] > res["clean_chamfer_mm"]
    assert res["chamfer_differential_ratio"] >= 3.0

    # Fail-closed check when --require-aether-geo is set and native extension is absent
    with patch.object(rcv, "has_aether_geo", return_value=False):
        with pytest.raises(BackendUnavailableError) as exc_info:
            rcv._verify_e6_inverse_digital_twin(require_aether_geo=True)
        assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

        report_path = tmp_path / "e6_fail_report.json"
        argv = [
            "run_cpu_verification.py",
            "--exp",
            "e6",
            "--require-aether-geo",
            "--report-out",
            str(report_path),
        ]
        with patch.object(sys, "argv", argv):
            rc = rcv.main()
        assert rc == int(ExitCode.BACKEND_UNAVAILABLE)


def test_e7_real_reward_physics_and_hacking_exit_codes() -> None:
    """E7 drives real Reward/Physics over 50 scenarios and verifies ExitCode 60 & 61 traps."""
    res = rcv._verify_e7_rl_augmented_lora()
    assert res["status"] == "PASS"
    assert res["external_sources"] == 6
    assert res["good_physics_score"] > res["bad_physics_score"]
    assert res["good_reward"] > 0.0
    assert res["bad_reward"] < 0.0
    assert res["promoted_round_ok"] is True
    assert res["mined_pair_count"] >= 1
    assert res["rollback_round_ok"] is True
    assert res["quarantined_scenario_count"] >= 1
    assert res["nan_hacking_exit_60_verified"] is True
    assert res["goodhart_hacking_exit_60_verified"] is True
    assert res["empty_advantage_exit_61_verified"] is True


def test_cli_exp_all_end_to_end_report_provenance(tmp_path: Path) -> None:
    """CLI ``--exp all`` executes all 7 experiments (E1..E7) and writes provenance JSON."""
    ds_root = tmp_path / "datasets"
    dir_b_17f = ds_root / "track_b_fulgur" / "course_102_pbr_17f"
    dir_b_97f = ds_root / "track_b_fulgur" / "course_102_pbr_97f"
    dir_a_17f = ds_root / "track_a_caelum" / "cornell_spheres_17f"

    seq_b_17 = _make_synthetic_fgpp_sequence(num_frames=5, height=128, width=128)
    seq_a_17 = _make_synthetic_fgpp_sequence(num_frames=5, height=128, width=128)
    seq_b_97 = _make_synthetic_fgpp_sequence(num_frames=97, height=32, width=32)

    # Create manifest directories with genuine SHA-256 verified frame payloads
    for ddir, label in (
        (dir_b_17f, "b17"),
        (dir_b_97f, "b97"),
        (dir_a_17f, "a17"),
    ):
        ddir.mkdir(parents=True, exist_ok=True)
        frame_file = ddir / "frame_000000.exr"
        payload = f"fgpp_fixture_{label}".encode()
        frame_file.write_bytes(payload)
        manifest = {
            "frames": [
                {
                    "file": frame_file.name,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            ]
        }
        (ddir / "metadata.json").write_text(json.dumps(manifest), encoding="utf-8")

    seq_map: dict[Path, FGPPSequence] = {
        dir_b_17f: seq_b_17,
        dir_b_97f: seq_b_97,
        dir_a_17f: seq_a_17,
    }

    def _mock_import_fgpp(path: Path, *, lazy: bool = False) -> FGPPSequence:
        del lazy
        return seq_map[Path(path)]

    report_path = tmp_path / "e1_e7_report.json"
    argv = [
        "run_cpu_verification.py",
        "--dataset-root",
        str(ds_root),
        "--report-out",
        str(report_path),
        "--exp",
        "all",
    ]

    orig_e5 = rcv._verify_e5_whitebox_and_synapse_bench

    def _fast_e5() -> dict[str, Any]:
        return orig_e5(subset_resolution=(32, 32), subset_num_frames=3)

    with (
        patch.object(rcv, "import_fgpp", side_effect=_mock_import_fgpp),
        patch.object(rcv, "_verify_e5_whitebox_and_synapse_bench", side_effect=_fast_e5),
        patch.object(sys, "argv", argv),
    ):
        rc = rcv.main()

    assert rc == 0
    assert report_path.is_file()
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))

    # Provenance & top-level schema assertions
    assert report["all_passed"] is True
    assert isinstance(report["git_sha"], str) and len(report["git_sha"]) > 0
    assert isinstance(report["timestamp_utc"], str) and report["timestamp_utc"].endswith("Z")
    assert report["aether_geo_native"] is has_aether_geo()
    assert report["sha256_checked"] is True
    assert report["sha256_files_checked"] == 3
    assert report["synapse_bench_total_scenarios"] == 50

    # All 7 experiments executed and passed
    assert set(report["experiment_status"].keys()) == {"e1", "e2", "e3", "e4", "e5", "e6", "e7"}
    assert all(v == "PASS" for v in report["experiment_status"].values())

    exps = report["experiments"]
    expected_exp_keys = {
        "E1_fgpp_conditioning_ablation",
        "E2_acescg_style_and_surgical_composite",
        "E3_causal_sliding_window_and_shot_cut",
        "E4_feature_store_and_cryptomatte_lora",
        "E5_whitebox_floor_and_synapse_bench",
        "E6_inverse_digital_twin_roundtrip",
        "E7_rl_augmented_lora_closed_loop",
    }
    assert set(exps.keys()) == expected_exp_keys
    for k in expected_exp_keys:
        assert exps[k]["status"] == "PASS", f"Experiment {k} did not PASS"

    assert exps["E1_fgpp_conditioning_ablation"]["clean_strictly_outperforms_defect"] is True
    assert exps["E4_feature_store_and_cryptomatte_lora"]["safetensors_valid_headers"] is True
    assert exps["E5_whitebox_floor_and_synapse_bench"]["scenarios_executed"] >= 10
    assert exps["E6_inverse_digital_twin_roundtrip"]["chamfer_differential_ratio"] >= 3.0
    assert exps["E7_rl_augmented_lora_closed_loop"]["nan_hacking_exit_60_verified"] is True
    assert exps["E7_rl_augmented_lora_closed_loop"]["empty_advantage_exit_61_verified"] is True
