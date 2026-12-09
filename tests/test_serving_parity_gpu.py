"""Offline-vs-HTTP serving parity & CUDA VRAM LRU eviction tests (PLAN-M91 PR-M91-03).

Split into two layers:
1. CPU-runnable contract & unit tests covering all 5 parity threshold evaluators
   (PASS and fail-closed FAIL just outside thresholds), CLI ``--mode real-gpu``
   fail-closed exit code 30 without CUDA, CLI ``--mode dry-run`` loopback HTTP
   server lifecycle & JSON report schema, and ``VRAMBudgetManager`` multi-cycle
   eviction + <128 MiB leak drift verification.
2. Real-GPU tests marked ``@pytest.mark.gpu_smoke`` and skipped cleanly on
   CPU-only hosts via ``pytest.mark.skipif(not _has_cuda(), ...)``.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from dervgen_serving.vram_manager import VRAMBudgetManager
from synapse.errors import BackendUnavailableError, ExitCode

from scripts.run_serving_parity_suite import (
    DIFFUSION_RENDERER_MIN_PSNR_DB,
    DINOV2_MIN_COSINE,
    MOTION_MAX_ERROR_RAD,
    SAM2_MIN_IOU,
    TRELLIS2_MAX_CHAMFER_M,
    TRELLIS2_MAX_VERTEX_REL_DELTA,
    VRAM_MAX_DRIFT_MIB,
    _is_cuda_oom_http_error,
    compute_aov_psnr_db,
    compute_cosine_similarity,
    compute_mask_iou,
    compute_mesh_parity_metrics,
    compute_motion_parity_error,
    evaluate_vram_leak_drift,
    main,
    run_cuda_vram_lru_stress,
    run_serving_parity_suite,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _has_cuda() -> bool:
    try:
        torch = importlib.import_module("torch")
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# 1. Pure-math parity threshold evaluators (PASS + fail-closed FAIL cases)
# ---------------------------------------------------------------------------


def test_sam2_mask_iou_pass_and_fail_closed_threshold() -> None:
    """SAM2 foreground mask IoU passes at >= 0.995 and fails closed at 0.994."""
    ref = np.zeros((1, 40, 40), dtype=np.bool_)
    ref[0, :25, :40] = True  # exactly 1000 foreground pixels

    http_pass = ref.copy()
    http_pass[0, 0, :4] = False  # 996 / 1000 = 0.996 >= 0.995
    res_pass = compute_mask_iou(ref, http_pass)
    assert res_pass.passed is True
    assert res_pass.threshold == SAM2_MIN_IOU
    assert res_pass.iou == pytest.approx(0.996, abs=1e-6)

    http_fail = ref.copy()
    http_fail[0, 0, :6] = False  # 994 / 1000 = 0.994 < 0.995
    res_fail = compute_mask_iou(ref, http_fail)
    assert res_fail.passed is False
    assert res_fail.iou == pytest.approx(0.994, abs=1e-6)
    assert "0.994" in res_fail.reason

    # Degenerate empty mask and shape mismatch must fail closed.
    assert (
        compute_mask_iou(
            np.zeros((1, 8, 8), dtype=np.bool_), np.zeros((1, 8, 8), dtype=np.bool_)
        ).passed
        is False
    )
    assert compute_mask_iou(ref, ref[:, :10, :10]).passed is False


def test_dinov2_cosine_similarity_pass_and_fail_closed_threshold() -> None:
    """DINOv2 L2-normalized cosine similarity passes at >= 0.9999 and fails at 0.9998."""
    e0 = np.zeros(768, dtype=np.float64)
    e0[0] = 1.0
    e1 = np.zeros(768, dtype=np.float64)
    e1[1] = 1.0

    # Unnormalized inputs should be L2-normalized before comparison.
    cos_pass = 0.99995
    v_pass = 3.5 * (cos_pass * e0 + np.sqrt(1.0 - cos_pass**2) * e1)
    res_pass = compute_cosine_similarity(2.0 * e0, v_pass)
    assert res_pass.passed is True
    assert res_pass.threshold == DINOV2_MIN_COSINE
    assert res_pass.cosine_similarity == pytest.approx(cos_pass, abs=1e-7)

    cos_fail = 0.9998
    v_fail = cos_fail * e0 + np.sqrt(1.0 - cos_fail**2) * e1
    res_fail = compute_cosine_similarity(e0, v_fail)
    assert res_fail.passed is False
    assert res_fail.cosine_similarity == pytest.approx(cos_fail, abs=1e-7)
    assert "0.9998" in res_fail.reason

    # Zero-norm and NaN vectors must fail closed.
    assert compute_cosine_similarity(e0, np.zeros_like(e0)).passed is False
    nan_vec = e0.copy()
    nan_vec[5] = np.nan
    assert compute_cosine_similarity(e0, nan_vec).passed is False


def test_trellis2_mesh_chamfer_and_vertex_delta_pass_and_fail_closed() -> None:
    """TRELLIS.2 mesh parity checks Chamfer <= 0.5 mm (0.0005 m) and vertex delta <= 1%."""
    grid = np.linspace(0.0, 0.9, 10, dtype=np.float64)
    gx, gy, gz = np.meshgrid(grid, grid, grid, indexing="ij")
    verts_ref = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)  # 1000 points spaced 0.1 m apart

    # PASS: 0.3 mm shift and +0.5% vertex count (1005 vs 1000)
    verts_pass = np.concatenate([verts_ref + np.array([0.0003, 0.0, 0.0]), verts_ref[:5]], axis=0)
    res_pass = compute_mesh_parity_metrics(verts_ref, verts_pass)
    assert res_pass.passed is True
    assert res_pass.max_chamfer_m == TRELLIS2_MAX_CHAMFER_M
    assert res_pass.max_vertex_rel_delta == TRELLIS2_MAX_VERTEX_REL_DELTA
    assert res_pass.chamfer_distance_mm <= 0.5
    assert res_pass.vertex_count_rel_delta == pytest.approx(0.005, abs=1e-6)

    # FAIL: Chamfer 0.6 mm > 0.5 mm (vertex count identical)
    verts_bad_chamfer = verts_ref + np.array([0.0006, 0.0, 0.0])
    res_bad_chamfer = compute_mesh_parity_metrics(verts_ref, verts_bad_chamfer)
    assert res_bad_chamfer.passed is False
    assert res_bad_chamfer.chamfer_distance_mm == pytest.approx(0.6, abs=1e-4)
    assert "Chamfer" in res_bad_chamfer.reason

    # FAIL: Vertex count delta 1.5% > 1.0% (Chamfer 0.0 mm)
    verts_bad_count = np.concatenate([verts_ref, verts_ref[:15]], axis=0)
    res_bad_count = compute_mesh_parity_metrics(verts_ref, verts_bad_count)
    assert res_bad_count.passed is False
    assert res_bad_count.chamfer_distance_m == pytest.approx(0.0, abs=1e-9)
    assert res_bad_count.vertex_count_rel_delta == pytest.approx(0.015, abs=1e-6)
    assert "Vertex count delta" in res_bad_count.reason


def test_diffusion_renderer_aov_psnr_pass_and_fail_closed_threshold() -> None:
    """4D albedo/normal/depth PSNR passes at >= 42.0 dB and fails closed at 41.5 dB."""
    rng = np.random.default_rng(7)
    albedo = rng.uniform(0.1, 0.9, size=(2, 32, 32, 3)).astype(np.float64)
    normal = np.zeros((2, 32, 32, 3), dtype=np.float64)
    normal[..., 2] = 1.0
    depth = rng.uniform(1.0, 2.0, size=(2, 32, 32)).astype(np.float64)

    ref_aovs = {"albedo": albedo, "normal": normal, "depth": depth}

    # PASS: exact 45.0 dB perturbation on albedo (data_range=1.0), exact match on normal/depth
    delta_45 = 10.0 ** (-45.0 / 20.0)
    http_pass = {
        "albedo": albedo + delta_45,
        "normals": normal.copy(),  # verify 'normals' alias resolution
        "depth": depth.copy(),
    }
    res_pass = compute_aov_psnr_db(ref_aovs, http_pass)
    assert res_pass.passed is True
    assert res_pass.threshold_db == DIFFUSION_RENDERER_MIN_PSNR_DB
    assert res_pass.per_aov_psnr_db["albedo"] == pytest.approx(45.0, abs=0.05)
    assert res_pass.min_psnr_db_observed >= 42.0

    # FAIL: exact 41.5 dB perturbation on albedo (< 42.0 dB)
    delta_41_5 = 10.0 ** (-41.5 / 20.0)
    http_fail = {
        "albedo": albedo + delta_41_5,
        "normal": normal.copy(),
        "depth": depth.copy(),
    }
    res_fail = compute_aov_psnr_db(ref_aovs, http_fail)
    assert res_fail.passed is False
    assert res_fail.per_aov_psnr_db["albedo"] == pytest.approx(41.5, abs=0.05)
    assert res_fail.min_psnr_db_observed < 42.0

    # Missing required AOV channel must fail closed.
    res_missing = compute_aov_psnr_db(ref_aovs, {"albedo": albedo, "normal": normal})
    assert res_missing.passed is False
    assert "depth" in res_missing.missing_aovs


def test_motion_parity_error_pass_and_fail_closed_threshold() -> None:
    """World-space root trajectory & joint rotation parity passes < 1e-3 rad and fails >= 1e-3 rad."""
    rng = np.random.default_rng(11)
    root_ref = np.cumsum(np.full((12, 3), 0.03, dtype=np.float64), axis=0)
    joint_ref = rng.uniform(-0.5, 0.5, size=(12, 22, 3)).astype(np.float64)

    # PASS: root error 2e-4 and joint rotation error 5e-4 rad (< 1e-3 rad)
    root_pass = root_ref.copy()
    root_pass[3, 0] += 2e-4
    joint_pass = joint_ref.copy()
    joint_pass[2, 5, :] = np.array([0.0, 0.0, 0.0])
    joint_ref_aligned = joint_ref.copy()
    joint_ref_aligned[2, 5, :] = np.array([5e-4, 0.0, 0.0])
    res_pass = compute_motion_parity_error(root_ref, root_pass, joint_ref_aligned, joint_pass)
    assert res_pass.passed is True
    assert res_pass.threshold_rad == MOTION_MAX_ERROR_RAD
    assert res_pass.max_joint_rotation_error_rad == pytest.approx(5e-4, abs=1e-6)
    assert res_pass.max_root_trajectory_error == pytest.approx(2e-4, abs=1e-6)

    # FAIL: joint rotation error 2e-3 rad >= 1e-3 rad
    joint_fail = joint_ref.copy()
    joint_ref_zero = joint_ref.copy()
    joint_ref_zero[4, 7, :] = np.array([0.0, 0.0, 0.0])
    joint_fail[4, 7, :] = np.array([0.0, 2e-3, 0.0])
    res_fail = compute_motion_parity_error(root_ref, root_ref, joint_ref_zero, joint_fail)
    assert res_fail.passed is False
    assert res_fail.max_joint_rotation_error_rad == pytest.approx(2e-3, abs=1e-6)

    # FAIL: exact boundary 1e-3 rad violates strict '< 1e-3 rad'
    joint_edge = joint_ref_zero.copy()
    joint_edge[4, 7, :] = np.array([1e-3, 0.0, 0.0])
    assert (
        compute_motion_parity_error(root_ref, root_ref, joint_ref_zero, joint_edge).passed is False
    )

    # FAIL: root trajectory error 2e-3 >= 1e-3
    root_fail = root_ref.copy()
    root_fail[0, 2] += 2e-3
    assert compute_motion_parity_error(root_ref, root_fail, joint_ref, joint_ref).passed is False


# ---------------------------------------------------------------------------
# 2. VRAMBudgetManager multi-cycle eviction & leak drift evaluator
# ---------------------------------------------------------------------------


def test_vram_leak_drift_evaluator_and_multicycle_eviction() -> None:
    """Verify <128 MiB drift passes, >=128 MiB fails, and 5-model 3-cycle LRU evicts cleanly."""
    mib = 1024 * 1024
    ok = evaluate_vram_leak_drift(
        baseline_allocated_bytes=16 * mib,
        final_allocated_bytes=80 * mib,  # +64 MiB < 128 MiB
        eviction_count=12,
        empty_cache_calls=12,
        cycles_completed=3,
    )
    assert ok.passed is True
    assert ok.drift_mib == pytest.approx(64.0, abs=1e-3)
    assert ok.max_drift_mib == VRAM_MAX_DRIFT_MIB

    # Exact 128 MiB boundary and >128 MiB leak must fail closed.
    at_limit = evaluate_vram_leak_drift(
        baseline_allocated_bytes=0,
        final_allocated_bytes=128 * mib,
        eviction_count=12,
        empty_cache_calls=12,
        cycles_completed=3,
    )
    assert at_limit.passed is False
    assert "drift" in at_limit.reason.lower()

    over_limit = evaluate_vram_leak_drift(
        baseline_allocated_bytes=10 * mib,
        final_allocated_bytes=160 * mib,  # +150 MiB >= 128 MiB
        eviction_count=12,
        empty_cache_calls=12,
        cycles_completed=3,
    )
    assert over_limit.passed is False

    # Zero evictions or any OOM must fail closed.
    assert (
        evaluate_vram_leak_drift(
            baseline_allocated_bytes=0,
            final_allocated_bytes=0,
            eviction_count=0,
            empty_cache_calls=0,
            cycles_completed=3,
        ).passed
        is False
    )
    assert (
        evaluate_vram_leak_drift(
            baseline_allocated_bytes=0,
            final_allocated_bytes=0,
            eviction_count=12,
            empty_cache_calls=12,
            cycles_completed=3,
            oom_errors=1,
        ).passed
        is False
    )

    # Real VRAMBudgetManager rotating 5 heavy models over 3 cycles on a T4-class budget.
    cleanup_calls = 0

    def _count_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    mgr = VRAMBudgetManager(max_vram_gb=14.5, cuda_cleanup_hook=_count_cleanup)
    models = [
        ("sam2", 12.0, True),
        ("dinov2_embed", 3.0, True),
        ("trellis2_4b", 12.5, True),
        ("diffusion_renderer", 14.0, True),
        ("gvhmr_motion", 10.0, True),
    ]
    for _ in range(3):
        for model_id, req_gb, allow_offload in models:
            with mgr.pin_model(model_id, req_gb, allow_offload=allow_offload):
                assert mgr.used_vram_gb() <= 14.5
    assert mgr.eviction_count() >= 10
    assert cleanup_calls == mgr.eviction_count()


# ---------------------------------------------------------------------------
# 3. CLI contract tests: real-gpu fail-closed exit 30 & dry-run loopback HTTP
# ---------------------------------------------------------------------------


def test_cli_real_gpu_fails_closed_exit_30_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--mode real-gpu --json must fail closed with exit 30 and agent_fix_hint when CUDA is absent."""
    monkeypatch.setattr(
        "scripts.run_serving_parity_suite.probe_cuda_runtime",
        lambda: {
            "torch_installed": True,
            "cuda_available": False,
            "device_name": "cpu",
            "vram_gb": 0.0,
        },
    )
    out_file = tmp_path / "real_gpu_fail_closed.json"
    code = main(["--mode", "real-gpu", "--json", "--output", str(out_file)])
    assert code == int(ExitCode.BACKEND_UNAVAILABLE) == 30

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert payload["exit_code"] == 30
    assert payload["mode"] == "real-gpu"
    assert payload["real_gpu_verified"] is False
    assert isinstance(payload.get("agent_fix_hint"), str) and len(payload["agent_fix_hint"]) > 10
    assert json.loads(out_file.read_text(encoding="utf-8")) == payload


def test_cli_real_gpu_subprocess_fail_closed_on_cpu_only(tmp_path: Path) -> None:
    """Running scripts/run_serving_parity_suite.py via subprocess with no CUDA exits 30."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_serving_parity_suite.py"),
            "--mode",
            "real-gpu",
            "--json",
            "--output",
            str(tmp_path / "subproc_report.json"),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 30
    data = json.loads(proc.stdout)
    assert data["exit_code"] == 30
    assert data["real_gpu_verified"] is False
    assert data.get("agent_fix_hint")


def test_cli_dry_run_loopback_http_lifecycle_and_report_schema(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--mode dry-run --json exercises loopback HTTP server startup, all 5 specs, and VRAM LRU."""
    out_file = tmp_path / "dry_run_report.json"
    code = main(
        [
            "--mode",
            "dry-run",
            "--json",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--vram-cycles",
            "3",
            "--vram-budget-gb",
            "14.5",
            "--output",
            str(out_file),
        ]
    )
    assert code == 0

    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert report["status"] == "ok"
    assert report["exit_code"] == 0
    assert report["mode"] == "dry-run"
    assert report["real_gpu_verified"] is False

    server_info = report["server"]
    assert server_info["host"] == "127.0.0.1"
    assert int(server_info["port"]) > 0
    assert server_info["health_http_status"] == 200
    assert server_info["models_http_status"] == 200
    assert server_info["required_routes_present"] is True
    assert server_info["missing_routes"] == []

    services = report["services"]
    expected_families = {
        "sam2",
        "dinov2_embed",
        "trellis2_4b",
        "diffusion_renderer",
        "gvhmr_motion",
    }
    assert set(services.keys()) == expected_families
    for family_id in expected_families:
        entry = services[family_id]
        assert entry["real_gpu_verified"] is False
        assert entry["route_registered"] is True
        assert entry["passed"] is True

    vram = report["vram_lru_stress"]
    assert vram["mode"] == "dry-run"
    assert vram["real_gpu_verified"] is False
    assert vram["cycles_completed"] == 3
    assert vram["vram_budget_gb"] == pytest.approx(14.5)
    assert vram["eviction_count"] >= 1
    assert vram["empty_cache_calls"] >= 1
    assert vram["oom_errors"] == 0
    assert vram["drift_mib"] < VRAM_MAX_DRIFT_MIB
    assert vram["passed"] is True

    assert out_file.is_file()
    assert json.loads(out_file.read_text(encoding="utf-8")) == report


# ---------------------------------------------------------------------------
# 3b. M91 hardening: HTTP 500 CUDA OOM counting & unmasked cleanup_calls
# ---------------------------------------------------------------------------


def _make_fake_cuda_torch() -> Any:
    class _FakeOOMError(RuntimeError):
        pass

    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            OutOfMemoryError=_FakeOOMError,
            is_available=lambda: True,
            synchronize=lambda: None,
            empty_cache=lambda: None,
            memory_allocated=lambda: 64 * 1024 * 1024,
            max_memory_allocated=lambda: 128 * 1024 * 1024,
        )
    )


def _make_fake_loopback_handle(
    tmp_path: Path,
    *,
    eviction_count: int,
    empty_cache_calls: int,
) -> Any:
    fake_vram_mgr = types.SimpleNamespace(
        max_vram_gb=14.5,
        eviction_count=lambda: eviction_count,
        snapshot=lambda: {"evictions": eviction_count},
        list_models=lambda: [],
    )
    fake_engine = types.SimpleNamespace(
        cas_dir=tmp_path / "cas",
        vram_manager=fake_vram_mgr,
    )
    return types.SimpleNamespace(
        host="127.0.0.1",
        port=18080,
        engine=fake_engine,
        empty_cache_calls=empty_cache_calls,
    )


@pytest.mark.parametrize(
    "oom_msg",
    [
        "torch.cuda.OutOfMemoryError: tried to allocate 2.00 GiB",
        "RuntimeError: CUDA out of memory. Tried to allocate 512.00 MiB",
        "RuntimeError: CUDNN_STATUS_ALLOC_FAILED during conv3d",
    ],
)
def test_http_500_cuda_oom_is_counted_before_fail_closed(
    oom_msg: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """HTTP 500 carrying CUDA OOM indicators increments oom_errors before failing closed."""
    assert _is_cuda_oom_http_error(500, {"status": "error", "error_message": oom_msg}) is True
    assert _is_cuda_oom_http_error(500, {"status": "error", "error_message": "ValueError"}) is False
    assert _is_cuda_oom_http_error(200, {"status": "ok", "error_message": oom_msg}) is False

    fake_torch = _make_fake_cuda_torch()
    fake_handle = _make_fake_loopback_handle(tmp_path, eviction_count=2, empty_cache_calls=2)
    monkeypatch.setattr(
        "scripts.run_serving_parity_suite.probe_cuda_runtime",
        lambda: {
            "torch_installed": True,
            "cuda_available": True,
            "device_name": "MockCUDA-L4",
            "vram_gb": 24.0,
        },
    )
    monkeypatch.setattr(
        "scripts.run_serving_parity_suite._resolve_active_service_from_candidates",
        lambda _cas, cands: (cands[0], None),
    )
    monkeypatch.setattr(
        "scripts.run_serving_parity_suite.http_post_json",
        lambda _h, _p, _path, _payload: (500, {"status": "error", "error_message": oom_msg}),
    )

    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        pytest.raises(BackendUnavailableError) as exc_info,
    ):
        run_cuda_vram_lru_stress(
            mode="real-gpu",
            vram_cycles=1,
            active_handle=fake_handle,
        )

    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
    assert exc_info.value.details["oom_errors"] == 1
    assert exc_info.value.details["cuda_oom"] is True
    assert "oom_errors=1" in str(exc_info.value)


def test_vram_lru_cleanup_calls_does_not_mask_broken_hook(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """cleanup_calls must use handle.empty_cache_calls directly (never max(..., eviction_cnt))."""
    fake_torch = _make_fake_cuda_torch()
    monkeypatch.setattr(
        "scripts.run_serving_parity_suite.probe_cuda_runtime",
        lambda: {
            "torch_installed": True,
            "cuda_available": True,
            "device_name": "MockCUDA-L4",
            "vram_gb": 24.0,
        },
    )
    monkeypatch.setattr(
        "scripts.run_serving_parity_suite._resolve_active_service_from_candidates",
        lambda _cas, cands: (cands[0], None),
    )
    monkeypatch.setattr(
        "scripts.run_serving_parity_suite._drain_unpinned_vram_slots",
        lambda _engine: None,
    )
    monkeypatch.setattr(
        "scripts.run_serving_parity_suite.http_post_json",
        lambda _h, _p, _path, _payload: (200, {"status": "ok", "outputs": {"is_mock": False}}),
    )

    # Broken cleanup hook: 5 evictions occurred, but empty_cache_calls == 0 -> must FAIL closed!
    broken_handle = _make_fake_loopback_handle(tmp_path, eviction_count=5, empty_cache_calls=0)
    with mock.patch.dict(sys.modules, {"torch": fake_torch}):
        broken_res = run_cuda_vram_lru_stress(
            mode="real-gpu",
            vram_cycles=3,
            active_handle=broken_handle,
        )

    assert broken_res["eviction_count"] == 5
    assert broken_res["empty_cache_calls"] == 0
    assert broken_res["passed"] is False
    assert broken_res["real_gpu_verified"] is False
    assert "cleanup hook" in broken_res["reason"].lower()

    # Healthy cleanup hook: 5 evictions and 5 empty_cache_calls -> PASSES.
    healthy_handle = _make_fake_loopback_handle(tmp_path, eviction_count=5, empty_cache_calls=5)
    with mock.patch.dict(sys.modules, {"torch": fake_torch}):
        healthy_res = run_cuda_vram_lru_stress(
            mode="real-gpu",
            vram_cycles=3,
            active_handle=healthy_handle,
        )

    assert healthy_res["eviction_count"] == 5
    assert healthy_res["empty_cache_calls"] == 5
    assert healthy_res["passed"] is True
    assert healthy_res["real_gpu_verified"] is True


# ---------------------------------------------------------------------------
# 4. Real CUDA GPU smoke tests (skipped cleanly on CPU-only hosts)
# ---------------------------------------------------------------------------


@pytest.mark.gpu_smoke
@pytest.mark.skipif(not _has_cuda(), reason="Requires CUDA GPU")
def test_real_gpu_serving_parity_suite_all_five_services() -> None:
    """Real CUDA GPU offline-vs-HTTP serving parity across all 5 service families."""
    report = run_serving_parity_suite(mode="real-gpu", host="127.0.0.1", port=0, vram_cycles=3)
    assert report["status"] == "ok"
    assert report["mode"] == "real-gpu"
    assert report["real_gpu_verified"] is True
    for family_id in (
        "sam2",
        "dinov2_embed",
        "trellis2_4b",
        "diffusion_renderer",
        "gvhmr_motion",
    ):
        assert report["services"][family_id]["passed"] is True
        assert report["services"][family_id]["real_gpu_verified"] is True


@pytest.mark.gpu_smoke
@pytest.mark.skipif(not _has_cuda(), reason="Requires CUDA GPU")
def test_real_gpu_cuda_vram_lru_eviction_and_zero_leak() -> None:
    """Real CUDA GPU multi-cycle VRAMBudgetManager LRU eviction & <128 MiB leak check."""
    vram_report = run_cuda_vram_lru_stress(mode="real-gpu", host="127.0.0.1", port=0, vram_cycles=3)
    assert vram_report["mode"] == "real-gpu"
    assert vram_report["real_gpu_verified"] is True
    assert vram_report["passed"] is True
    assert vram_report["oom_errors"] == 0
    assert vram_report["eviction_count"] >= 1
    assert vram_report["empty_cache_calls"] >= 1
    assert vram_report["cycles_completed"] >= 3
    assert vram_report["drift_mib"] < VRAM_MAX_DRIFT_MIB
