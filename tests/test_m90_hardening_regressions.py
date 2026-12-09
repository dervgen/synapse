"""Regression tests for fix/m90-hardening (P0/P1 audit closure).

Covers:
1. ``evaluate_bundle()`` on a complete float32 ``[0, 1]`` bundle under default
   ``strict_coverage=True`` reaching ``coverage_ratio == 1.0``, computing
   ``light_dir_error_deg``, non-zero/exact ``silhouette_iou``, recording
   ``dino_is_proxy`` / ``lpips_vgg_is_proxy`` / ``fvd_is_proxy``, and passing
   ``passed == True`` with non-proxy FVD.
2. ``synapse bench recon-domain --mode cpu-replay`` failing closed with Exit 20
   without ``--data-dir``, plus ``justfile`` ``NEG-M90-03`` & non-clobber wiring.
3. Checked-in ``data/baselines/synapse_bench_4track/`` having ``num_frames == 5``
   and non-null provenance (``git_sha``, ``timestamp_utc``, ``hardware``,
   ``fvd_is_proxy``) while keeping ``real_models == []`` & ``real_overall_winner is None``.
4. ``run_couture_bench.py`` & ``run_jev_eval_bench.py`` ``--write-baseline`` /
   ``--baseline`` provenance schema & Exit 40 regression detection, and
   ``run_4track_baseline.py --adapters wan21`` fail-closed Exit 30 without weights.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from synapse.cli import main_synapse
from synapse.errors import ExitCode
from synapse.metrics.temporal import FVDResult
from synapse.pipeline.bench_runner import evaluate_bundle
from synapse.style.aces_color import linear_to_srgb

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINES_DIR = REPO_ROOT / "data" / "baselines" / "synapse_bench_4track"
COUTURE_MANIFEST = REPO_ROOT / "benchmarks" / "couture_bench" / "manifest_v1.json"
JEV_BUNDLE = REPO_ROOT / "benchmarks" / "jev_eval_bench" / "blind_eval_bundle_v1.json"


def _capture_cli(args: list[str]) -> tuple[int, str, str]:
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = buf_out = StringIO()
    sys.stderr = buf_err = StringIO()
    try:
        code = main_synapse(args)
    except SystemExit as exc:
        code = int(exc.code) if exc.code is not None else 0
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    return code, buf_out.getvalue(), buf_err.getvalue()


def _run_script(script_rel: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    script_path = REPO_ROOT / script_rel
    return subprocess.run(
        [sys.executable, str(script_path), *args],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "python")},
        capture_output=True,
        text=True,
        check=False,
    )


def _create_complete_float32_bundle(tmp_path: Path, *, n_frames: int = 5) -> Path:
    """Create a complete float32 [0, 1] bundle satisfying all 18 track_b_video metrics."""
    bundle = tmp_path / f"float32_complete_bundle_{n_frames}f"
    frames_dir = bundle / "frames"
    fgpp_dir = bundle / "fgpp"
    frames_dir.mkdir(parents=True)
    fgpp_dir.mkdir(parents=True)

    h, w = 16, 16
    rng = np.random.default_rng(9006)
    mask = np.zeros((h, w), dtype=np.uint32)
    mask[2 : h - 2, 2 : w - 2] = 1

    depth = np.full((h, w), 2.5, dtype=np.float32)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    motion = np.zeros((h, w, 2), dtype=np.float32)

    base_color = np.zeros((h, w, 3), dtype=np.float32)
    fg_bc = rng.uniform(0.35, 0.75, size=(h - 4, w - 4, 3)).astype(np.float32)
    base_color[2 : h - 2, 2 : w - 2] = fg_bc

    radiance = np.zeros((h, w, 3), dtype=np.float32)
    radiance[2 : h - 2, 2 : w - 2] = np.clip(fg_bc * 0.85, 0.15, 0.90)
    srgb_float = np.clip(linear_to_srgb(radiance), 0.0, 1.0).astype(np.float32)

    for i in range(n_frames):
        # Write float32 [0, 1] frames (NOT uint8) to verify float silhouette & style paths
        np.save(str(frames_dir / f"frame_{i:04d}.npy"), srgb_float)
        np.save(str(fgpp_dir / f"depth_{i:04d}.npy"), depth)
        np.save(str(fgpp_dir / f"normals_{i:04d}.npy"), normals)
        np.save(str(fgpp_dir / f"mask_{i:04d}.npy"), mask)
        np.save(str(fgpp_dir / f"motion_vector_{i:04d}.npy"), motion)
        np.save(str(fgpp_dir / f"direct_radiance_{i:04d}.npy"), radiance)
        np.save(str(fgpp_dir / f"base_color_{i:04d}.npy"), base_color)

    np.save(str(bundle / "depth.npy"), np.stack([depth] * n_frames, axis=0))
    np.save(str(bundle / "normals.npy"), np.stack([normals] * n_frames, axis=0))
    np.save(str(bundle / "motion_vectors.npy"), np.stack([motion] * n_frames, axis=0))
    np.save(str(bundle / "albedo.npy"), np.stack([base_color] * n_frames, axis=0))

    verts = (
        np.array(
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
        * 0.01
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
        vertices_per_frame=np.stack([verts] * n_frames, axis=0),
    )
    np.savez(
        str(bundle / "kinematics.npz"),
        foot_positions=np.zeros((n_frames, 2, 3), dtype=np.float64),
        foot_contacts=np.ones((n_frames, 2), dtype=bool),
        bone_lengths=np.ones((n_frames, 2), dtype=np.float64),
    )
    (bundle / "metadata.json").write_text(
        json.dumps({"scene_id": "float32_full"}), encoding="utf-8"
    )
    return bundle


def test_evaluate_bundle_float32_full_coverage_and_passes_strict(tmp_path: Path) -> None:
    """evaluate_bundle reaches coverage_ratio==1.0, non-zero silhouette_iou, and passed==True."""
    bundle = _create_complete_float32_bundle(tmp_path)

    # First check raw CPU call records full coverage, light_dir_error_deg, proxy flags & float silhouette
    res_cpu = evaluate_bundle(bundle, profile="track_b_video")
    assert res_cpu["coverage_ratio"] == pytest.approx(1.0)
    assert res_cpu["missing_required_metrics"] == []
    assert "light_dir_error_deg" in res_cpu
    assert res_cpu["light_dir_error_deg"] == pytest.approx(0.0, abs=1e-4)
    assert res_cpu["silhouette_iou"] == pytest.approx(1.0, abs=1e-6)
    assert "dino_is_proxy" in res_cpu
    assert "lpips_vgg_is_proxy" in res_cpu
    assert "fvd_is_proxy" in res_cpu

    # Short (<16f) bundle MUST stay fvd_is_proxy=1.0 even if compute_fvd_from_videos returns non-proxy
    with mock.patch(
        "synapse.metrics.temporal.compute_fvd_from_videos",
        return_value=FVDResult(value=0.0, is_proxy_metric=False, feature_backbone="r3d_18"),
    ):
        res_short = evaluate_bundle(bundle, profile="track_b_video")
    assert res_short["fvd_is_proxy"] == 1.0
    assert res_short["passed"] is False

    # With >= 17f video and real (non-proxy) DINOv2, LPIPS-VGG, and R3D-18 FVD, strict gate passes
    from synapse.metrics.perceptual import PerceptualMetricResult

    long_bundle = _create_complete_float32_bundle(tmp_path, n_frames=17)
    with (
        mock.patch(
            "synapse.metrics.temporal.compute_fvd_from_videos",
            return_value=FVDResult(value=0.0, is_proxy_metric=False, feature_backbone="r3d_18"),
        ),
        mock.patch(
            "synapse.metrics.perceptual.dino_cosine_sim_with_meta",
            return_value=PerceptualMetricResult(
                value=1.0, is_proxy_metric=False, backend_used="facebook/dinov2-small"
            ),
        ),
        mock.patch(
            "synapse.metrics.perceptual.lpips_vgg_with_meta",
            return_value=PerceptualMetricResult(
                value=0.0, is_proxy_metric=False, backend_used="lpips_vgg16"
            ),
        ),
    ):
        res_pass = evaluate_bundle(long_bundle, profile="track_b_video")

    assert res_pass["coverage_ratio"] == pytest.approx(1.0)
    assert res_pass["missing_required_metrics"] == []
    assert res_pass["silhouette_iou"] == pytest.approx(1.0, abs=1e-6)
    assert res_pass["light_dir_error_deg"] == pytest.approx(0.0, abs=1e-4)
    assert res_pass["fvd_is_proxy"] == 0.0
    assert res_pass["dino_is_proxy"] == 0.0
    assert res_pass["lpips_vgg_is_proxy"] == 0.0
    assert res_pass["gate_passed"] == 1.0
    assert res_pass["passed"] is True


def test_cli_bench_recon_domain_cpu_replay_fails_closed_exit_20_without_data_dir() -> None:
    """NEG-M90-03: synapse bench recon-domain --mode cpu-replay exits 20 when --data-dir is absent."""
    rc, out, _ = _capture_cli(
        ["--json", "bench", "recon-domain", "--domain", "hair_groom", "--mode", "cpu-replay"]
    )
    assert rc == int(ExitCode.RESOURCE_MISSING)
    payload = json.loads(out)
    assert payload["exit_code"] == 20
    assert "NEG-M90-03" in payload.get("message", "") or "data_dir" in payload.get("message", "")

    # Also verify --strict-real-assets enforces Exit 20 even in fast mode
    rc_strict, out_strict, _ = _capture_cli(
        [
            "--json",
            "bench",
            "recon-domain",
            "--domain",
            "hair_groom",
            "--mode",
            "fast",
            "--strict-real-assets",
        ]
    )
    assert rc_strict == int(ExitCode.RESOURCE_MISSING)
    assert json.loads(out_strict)["exit_code"] == 20


def test_justfile_hardening_domain_replay_and_synapse_fast_output_dir() -> None:
    """justfile enforces cpu-replay/gpu-weekly --data-dir and isolates synapse-bench-fast output."""
    text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "--output-dir outputs/synapse_bench_fast" in text
    assert "--mode cpu-replay --data-dir {{data_dir}}" in text
    assert "--mode gpu-weekly --data-dir {{data_dir}}" in text


def test_checked_in_4track_baselines_have_5f_and_non_null_provenance() -> None:
    """Checked-in 4track.v2 baselines use T=5 (4k+1) and non-null provenance fields."""
    mock_clean_path = BASELINES_DIR / "mock_clean.json"
    leaderboard_path = BASELINES_DIR / "leaderboard.json"
    assert mock_clean_path.is_file()
    assert leaderboard_path.is_file()

    mock_clean = json.loads(mock_clean_path.read_text(encoding="utf-8"))
    assert mock_clean["num_frames"] == 5
    assert mock_clean["is_mock"] is True
    assert mock_clean["git_sha"] not in (None, "", "unknown")
    assert mock_clean["timestamp_utc"] not in (None, "")
    assert mock_clean["hardware"] not in (None, "")
    assert mock_clean["fvd_is_proxy"] is not None

    lb = json.loads(leaderboard_path.read_text(encoding="utf-8"))
    assert lb["schema_version"] == "4track.v2"
    assert lb["num_frames"] == 5
    assert lb["real_models"] == []
    assert lb["real_overall_winner"] is None
    assert lb["git_sha"] not in (None, "", "unknown")
    assert lb["timestamp_utc"] not in (None, "")
    assert lb["hardware"] not in (None, "")
    assert lb["fvd_is_proxy"] is not None
    assert len(lb["mock_references"]) >= 2
    for row in lb["mock_references"]:
        assert row["git_sha"] not in (None, "", "unknown")
        assert row["timestamp_utc"] not in (None, "")
        assert row["hardware"] not in (None, "")
        assert row["fvd_is_proxy"] is not None


def test_run_4track_baseline_wan21_without_weights_fails_closed_exit_30(tmp_path: Path) -> None:
    """run_4track_baseline.py --adapters wan21 fails closed Exit 30 without weights/serving-url."""
    proc = _run_script(
        "scripts/run_4track_baseline.py",
        [
            "--adapters",
            "wan21",
            "--limit",
            "1",
            "--num-frames",
            "5",
            "--output-dir",
            str(tmp_path / "wan21_out"),
            "--json",
        ],
    )
    assert proc.returncode == int(ExitCode.BACKEND_UNAVAILABLE), proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["exit_code"] == 30
    assert "agent_fix_hint" in payload


def test_couture_and_jev_baseline_write_and_regression_exit_40(tmp_path: Path) -> None:
    """Couture & Jev scripts emit standardized provenance baselines and exit 40 on regression."""
    # 1. Couture-Bench --write-baseline & --baseline pass + synthetic regression Exit 40
    couture_bl = tmp_path / "couture_baseline.json"
    proc_c_write = _run_script(
        "scripts/run_couture_bench.py",
        [
            "--manifest",
            str(COUTURE_MANIFEST),
            "--mode",
            "fast",
            "--write-baseline",
            str(couture_bl),
            "--json",
        ],
    )
    assert proc_c_write.returncode == 0, proc_c_write.stdout + proc_c_write.stderr
    assert couture_bl.is_file()
    c_bl_data = json.loads(couture_bl.read_text(encoding="utf-8"))
    for key in ("schema_version", "git_sha", "timestamp_utc", "hardware", "is_mock"):
        assert key in c_bl_data, f"Missing provenance key {key} in Couture baseline"
        assert c_bl_data[key] is not None
    assert c_bl_data["schema_version"] == "couture_bench.baseline.v1"
    assert c_bl_data["is_mock"] is False

    # Same run vs written baseline passes Exit 0
    proc_c_ok = _run_script(
        "scripts/run_couture_bench.py",
        [
            "--manifest",
            str(COUTURE_MANIFEST),
            "--mode",
            "fast",
            "--baseline",
            str(couture_bl),
            "--json",
        ],
    )
    assert proc_c_ok.returncode == 0, proc_c_ok.stdout + proc_c_ok.stderr
    assert json.loads(proc_c_ok.stdout)["baseline_comparison"]["passed"] is True

    # Inflate baseline expected passed_assets -> regression triggers Exit 40
    c_bl_strict = tmp_path / "couture_baseline_strict.json"
    c_bl_data["metrics"]["passed_assets"] = int(c_bl_data["metrics"]["passed_assets"]) + 10
    c_bl_strict.write_text(json.dumps(c_bl_data, indent=2), encoding="utf-8")
    proc_c_reg = _run_script(
        "scripts/run_couture_bench.py",
        [
            "--manifest",
            str(COUTURE_MANIFEST),
            "--mode",
            "fast",
            "--baseline",
            str(c_bl_strict),
            "--json",
        ],
    )
    assert proc_c_reg.returncode == int(ExitCode.CIRCUIT_BREAKER), (
        proc_c_reg.stdout + proc_c_reg.stderr
    )
    c_reg_payload = json.loads(proc_c_reg.stdout)
    assert c_reg_payload["baseline_comparison"]["passed"] is False
    assert len(c_reg_payload["baseline_comparison"]["regressions"]) >= 1

    # 2. Jev-Eval-Bench --write-baseline & --baseline pass + synthetic regression Exit 40
    jev_bl = tmp_path / "jev_baseline.json"
    proc_j_write = _run_script(
        "scripts/run_jev_eval_bench.py",
        [
            "--bundle",
            str(JEV_BUNDLE),
            "--write-baseline",
            str(jev_bl),
        ],
    )
    assert proc_j_write.returncode == 0, proc_j_write.stdout + proc_j_write.stderr
    assert jev_bl.is_file()
    j_bl_data = json.loads(jev_bl.read_text(encoding="utf-8"))
    for key in ("schema_version", "git_sha", "timestamp_utc", "hardware", "is_mock"):
        assert key in j_bl_data, f"Missing provenance key {key} in Jev baseline"
        assert j_bl_data[key] is not None
    assert j_bl_data["schema_version"] == "jev_eval_bench.baseline.v1"
    assert j_bl_data["is_mock"] is False

    # Inflate baseline macro_auroc to 1.0 (or shrink ece_10bin to -0.1) -> regression Exit 40
    j_bl_strict = tmp_path / "jev_baseline_strict.json"
    j_bl_data["metrics"]["ece_10bin"] = -0.1
    j_bl_strict.write_text(json.dumps(j_bl_data, indent=2), encoding="utf-8")
    proc_j_reg = _run_script(
        "scripts/run_jev_eval_bench.py",
        [
            "--bundle",
            str(JEV_BUNDLE),
            "--baseline",
            str(j_bl_strict),
        ],
    )
    assert proc_j_reg.returncode == int(ExitCode.CIRCUIT_BREAKER), (
        proc_j_reg.stdout + proc_j_reg.stderr
    )
    j_reg_payload = json.loads(proc_j_reg.stdout)
    assert j_reg_payload["baseline_comparison"]["passed"] is False
    assert any(
        r["metric"] == "ece_10bin" for r in j_reg_payload["baseline_comparison"]["regressions"]
    )
