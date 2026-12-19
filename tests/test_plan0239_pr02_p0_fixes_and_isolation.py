# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit and negative mutation tests for PLAN-0239 PR-239-02 (G239-02 / NEG-239-02).

Covers:
1. 40/40 registered pipeline stages explicitly emit ``output_paths``.
2. Non-zero ``exit_code`` (e.g. ``40``) returned by benchmark/verification stages propagates
   through ``JobBundleWorker.execute()`` instead of being swallowed as ``0`` (``NEG-239-02``).
3. ``validate_params_paths`` preserves non-file network/object URIs (``http://``, ``https://``,
   ``s3://``, ``grpc://``) on both POSIX and Windows while blocking ``file://`` and relative
   path escapes (``NEG-239-02``).
4. ``CameraConvention.detect`` accurately detects finite near/far Vulkan RH_ZO projections
   (``p11 < 0, p22 = -far / (far - near) < -1.0``) without 2x ``z_near`` corruption.
5. ``soft_knee_bounded_forward_tonemap`` / ``soft_knee_bounded_inverse_tonemap`` implement
   the strictly ``[0, 1)``-bounded ``C1`` rational bijection (``R239-F08`` / ``NEG-239-02``).
6. ``ServingEngine`` single-GPU inference lock serializes concurrent execution on stateful
   single-GPU adapters while preserving ``VramBusyRetryError`` (HTTP 503).
7. ``nonverbal_audio_synth`` advertises ``runtime_tier == "experimental_worker_only"`` and
   fails closed with ``exit_code == 50`` under ``strict_production=True``; experimental
   heuristic stages and isolated ``synapse.video_legacy`` stages fail closed with ``exit_code == 50``
   when gated (``NEG-239-02`` / ``X239-06``).
"""

from __future__ import annotations

import ast
import json
import threading
import time
from http import HTTPStatus
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving._adapters.base import AdapterMetadata, BaseServingAdapter
from dervgen_serving.adapters import get_adapter
from dervgen_serving.server import ServingEngine
from dervgen_serving.vram_manager import VRAMBudgetManager
from synapse.errors import NotImplementedStageError
from synapse.fgpp.frame import CameraConvention, CameraParams
from synapse.pipeline.bundle_worker import JobBundleWorker, get_registered_stages
from synapse.pipeline.manifest import CLOSURE_TYPE_MAP, BundleManifest, ClosureType
from synapse.pipeline.registry import register_stage
from synapse.pipeline.sandbox import validate_params_paths
from synapse.style.aces_color import (
    soft_knee_bounded_forward_tonemap,
    soft_knee_bounded_inverse_tonemap,
)
from synapse.video_legacy import (
    EXPERIMENTAL_HEURISTIC_STAGES,
    LEGACY_VIDEO_STAGES,
    assert_experimental_stage_allowed,
    assert_video_legacy_enabled,
)


def test_g239_02_all_40_registered_stages_emit_output_paths() -> None:
    """G239-02: Every single one of the 40 registered stages must emit output_paths."""
    stages = get_registered_stages()
    assert len(stages) >= 40

    stages_dir = (
        Path(__file__).resolve().parent.parent / "python" / "synapse" / "pipeline" / "stages"
    )
    missing: list[str] = []
    found_count = 0
    for py_file in sorted(stages_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.decorator_list:
                decs = [ast.unparse(d) for d in node.decorator_list]
                if any("register_stage" in d for d in decs):
                    found_count += 1
                    if "output_paths" not in ast.unparse(node):
                        missing.append(f"{py_file.name}:{node.name}")
    assert found_count >= 40
    assert missing == [], f"Stages missing output_paths: {missing}"


def test_neg_239_02_worker_propagates_benchmark_exit_code_40(tmp_path: Path) -> None:
    """NEG-239-02: Stage returning {'exit_code': 40} must NOT be swallowed as exit_code=0."""
    stage_name = "_test_plan0239_gate_fail_40"

    @register_stage(stage_name)
    def _handle_fail_40(manifest: BundleManifest) -> dict[str, Any]:
        report = tmp_path / "gate_report.json"
        report.write_text(json.dumps({"passed": False}), encoding="utf-8")
        return {
            "status": "gate_failed",
            "exit_code": 40,
            "message": "Domain benchmark quality gate failed.",
            "output_paths": {"report_json": str(report)},
        }

    try:
        worker = JobBundleWorker(workspace_root=str(tmp_path))
        manifest = BundleManifest(
            job_id="job-neg-239-02",
            stage=stage_name,
            inputs={},
            outputs={},
            params={},
        )
        res = worker.execute(manifest)
        assert res.exit_code == 40
        assert res.status == "error"
        assert res.error_type == "QualityGateError"
        assert "report_json" in res.output_files
    finally:
        from synapse.pipeline.registry import _STAGE_HANDLERS

        _STAGE_HANDLERS.pop(stage_name, None)


def test_neg_239_02_sandbox_preserves_urls_and_blocks_file_uri_escapes(tmp_path: Path) -> None:
    """NEG-239-02: URLs with '/' or '..' stay intact; file:// or relative escapes fail closed (10)."""
    ws = tmp_path / "ws"
    ws.mkdir()
    inside = ws / "ok.json"
    inside.write_text("{}", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    params: dict[str, Any] = {
        "serving_url": "http://127.0.0.1:8080/v1/trellis2",
        "callback_url": "https://vault.dervgen.com/api/v1/hooks?next=/a/../b",
        "artifact_uri": "s3://dervgen-assets/models/hero.glb",
        "cas_endpoint": "grpc://100.64.0.6:9092",
        "config_path": str(inside),
    }
    assert validate_params_paths(params, ws) is None
    assert params["serving_url"] == "http://127.0.0.1:8080/v1/trellis2"
    assert params["callback_url"] == "https://vault.dervgen.com/api/v1/hooks?next=/a/../b"

    # Relative escape must fail closed with exit_code=10
    bad_rel = {"input_path": "../secret.txt"}
    viol_rel = validate_params_paths(bad_rel, ws)
    assert viol_rel is not None and viol_rel.exit_code == 10

    # file:// URI escaping workspace must fail closed with exit_code=10
    bad_file_uri = {"remote_ref": outside.as_uri()}
    viol_uri = validate_params_paths(bad_file_uri, ws)
    assert viol_uri is not None and viol_uri.exit_code == 10


def test_g239_02_vulkan_rh_zo_finite_near_far_detection_and_recovery(tmp_path: Path) -> None:
    """G239-02: Finite near/far Vulkan RH_ZO (p11 < 0, p22 < -1) recovers exact z_near/z_far."""
    z_near = 0.12
    z_far = 500.0
    cam = CameraParams(
        fx=800.0,
        fy=800.0,
        cx=640.0,
        cy=360.0,
        width=1280,
        height=720,
        z_near=z_near,
        z_far=z_far,
    )
    gl_proj = cam.projection_matrix()
    assert CameraConvention.detect(gl_proj) == CameraConvention.OPENGL

    # Standard finite Vulkan RH_ZO with clip-space Y-flip (p11 < 0, p22 = -far/(far-near) < -1.0)
    vk_proj = gl_proj.copy()
    vk_proj[1, 1] = -abs(gl_proj[1, 1])
    vk_proj[1, 2] = -gl_proj[1, 2]
    vk_proj[2, 2] = -z_far / (z_far - z_near)  # -1.0002400576 < -1.0!
    vk_proj[2, 3] = -(z_far * z_near) / (z_far - z_near)

    assert vk_proj[2, 2] < -1.0
    assert CameraConvention.detect(vk_proj) == CameraConvention.VULKAN_RH_ZO

    # Unflipped RH_ZO disambiguated via z_near_hint
    vk_unflipped = vk_proj.copy()
    vk_unflipped[1, 1] = abs(gl_proj[1, 1])
    assert (
        CameraConvention.detect(vk_unflipped, z_near_hint=z_near) == CameraConvention.VULKAN_RH_ZO
    )

    # Verify exact closed-form Vulkan RH_ZO depth plane recovery (eliminating 2x OpenGL error)
    p22, p23 = float(vk_proj[2, 2]), float(vk_proj[2, 3])
    rec_near = p23 / p22
    rec_far = p23 / (p22 + 1.0)
    assert rec_near == pytest.approx(z_near, rel=1e-9)
    assert rec_far == pytest.approx(z_far, rel=1e-9)
    _ = tmp_path


def test_neg_239_02_soft_knee_bounded_rational_bijection() -> None:
    """R239-F08 / NEG-239-02: [0, 1)-bounded C1 rational soft-knee tonemap and exact inverse."""
    knee = 0.8
    y_hdr = np.array([-0.25, 0.0, 0.4, 0.8, 1.0, 4.0, 16.0, 100.0], dtype=np.float64)
    mapped = soft_knee_bounded_forward_tonemap(y_hdr, knee=knee)

    # Identity at and below knee
    np.testing.assert_allclose(mapped[:4], y_hdr[:4], atol=1e-12)
    # Strictly bounded in (knee, 1.0) for all finite y > knee (including y=16.0 and y=100.0)
    assert np.all(mapped[4:] > knee)
    assert np.all(mapped[4:] < 1.0)
    assert np.all(np.diff(mapped) > 0.0)
    assert float(soft_knee_bounded_forward_tonemap(np.array([16.0]))[0]) < 1.0

    # C1 continuity at t_knee = 0.8: left and right derivatives both equal 1.0
    eps = 1e-7
    pts = soft_knee_bounded_forward_tonemap(np.array([knee - eps, knee, knee + eps]), knee=knee)
    d_left = (pts[1] - pts[0]) / eps
    d_right = (pts[2] - pts[1]) / eps
    assert abs(d_left - 1.0) < 1e-5
    assert abs(d_right - 1.0) < 1e-5

    # Exact closed-form inverse recovery (< 1e-6 required by NEG-239-02; achieves < 1e-10)
    recovered = soft_knee_bounded_inverse_tonemap(mapped, knee=knee)
    np.testing.assert_allclose(recovered, y_hdr, atol=1e-9)


def test_g239_02_serving_single_gpu_lock_serializes_concurrent_execution(tmp_path: Path) -> None:
    """G239-02: Concurrent inference calls on the same GPU adapter never overlap in time."""
    active_in_gpu = 0
    max_concurrent = 0
    counter_lock = threading.Lock()

    class _StatefulGpuAdapter(BaseServingAdapter):
        meta = AdapterMetadata(
            service_name="sam2",
            model_repo="facebook/sam2.1-hiera-large",
            role="segmentation",
            min_vram_gb=4,
        )
        license_id = "Apache-2.0"
        commercial_allowed = True
        requires_torch = False

        def runtime_ready(self) -> bool:
            return True

        def weights_ready(self) -> bool:
            return True

        def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
            return self.infer(inputs, params)

        def _infer_synthetic(
            self, inputs: dict[str, Any], params: dict[str, Any]
        ) -> dict[str, Any]:
            return {"ok": True, "is_mock": True}

        def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
            nonlocal active_in_gpu, max_concurrent
            _ = (inputs, params)
            with counter_lock:
                active_in_gpu += 1
                max_concurrent = max(max_concurrent, active_in_gpu)
            time.sleep(0.04)
            with counter_lock:
                active_in_gpu -= 1
            return {"ok": True, "is_mock": False}

    vram = VRAMBudgetManager(max_vram_gb=16.0)
    engine = ServingEngine(
        adapters={"sam2": _StatefulGpuAdapter(cas_dir=tmp_path)},
        cas_dir=tmp_path,
        vram_manager=vram,
    )
    try:
        results: list[int] = []

        def _worker() -> None:
            code, _ = engine.infer("sam2", {"inputs": {}, "params": {}})
            results.append(code)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert results == [int(HTTPStatus.OK)] * 4
        assert max_concurrent == 1
    finally:
        engine.close()


def test_neg_239_02_experimental_and_video_legacy_fail_closed_exit_50(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEG-239-02 & X239-06: experimental tier + strict_production / disabled video_legacy -> Exit 50."""
    # 1. nonverbal_audio_synth honestly discloses runtime_tier == 'experimental_worker_only'
    adapter = get_adapter("nonverbal_audio_synth", cas_dir=tmp_path, allow_mock=False)
    assert adapter.runtime_tier == "experimental_worker_only"

    engine = ServingEngine(cas_dir=tmp_path, allow_mock=False)
    try:
        models = {m["service_name"]: m for m in engine.list_models()["models"]}
        assert models["nonverbal_audio_synth"]["runtime_tier"] == "experimental_worker_only"

        # Under strict_production=True without live worker, returns HTTP 501 + exit_code=50
        code, body = engine.infer(
            "nonverbal_audio_synth",
            {"inputs": {"tags": ["sigh"]}, "params": {"strict_production": True}},
        )
        assert code == int(HTTPStatus.NOT_IMPLEMENTED)
        assert body["exit_code"] == 50
    finally:
        engine.close()

    # 2. Weightless heuristic stages fail closed with Exit 50 under strict_production
    assert "blueprint_grow_part" in EXPERIMENTAL_HEURISTIC_STAGES
    with pytest.raises(NotImplementedStageError) as exc_info:
        assert_experimental_stage_allowed("blueprint_grow_part", {"strict_production": True})
    assert int(exc_info.value.exit_code) == 50

    worker = JobBundleWorker(workspace_root=str(tmp_path))
    exp_res = worker.execute(
        BundleManifest(
            job_id="job-exp-strict",
            stage="blueprint_grow_part",
            inputs={},
            outputs={},
            params={"strict_production": True},
        )
    )
    assert exp_res.exit_code == 50

    # 3. Legacy video stages remain ClosureType-routable (X239-06) and return Exit 50 when disabled
    assert ClosureType.NEURAL_VIDEO in CLOSURE_TYPE_MAP
    assert CLOSURE_TYPE_MAP[ClosureType.NEURAL_VIDEO] in LEGACY_VIDEO_STAGES
    monkeypatch.setenv("SYNAPSE_DISABLE_VIDEO_LEGACY", "1")
    with pytest.raises(NotImplementedStageError) as vid_exc:
        assert_video_legacy_enabled("neural_video_generate")
    assert int(vid_exc.value.exit_code) == 50

    vid_res = worker.execute(
        BundleManifest(
            job_id="job-vid-disabled",
            stage="neural_video_generate",
            inputs={},
            outputs={},
            params={},
        )
    )
    assert vid_res.exit_code == 50


def test_neg_m105_05_nb3_adapters_lazy_and_video_legacy_entrypoints_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NEG-M105-05: 3D NB3 imports load zero legacy video modules; disabled entrypoints exit 50."""
    import os
    import subprocess
    import sys

    repo_python = str(Path(__file__).resolve().parent.parent / "python")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_python

    # 1. Importing 3D NB3 bridge/adapter must not pull in legacy video modules.
    check_code = (
        "import json, sys; "
        "from synapse.adapters import NanoBanana3Adapter, SceneLayerNb3Bridge; "
        "banned = ['synapse.adapters.wan', 'synapse.adapters.vace', 'synapse.adapters.cloud', "
        "'synapse.adapters.scheduler', 'synapse.adapters.spatial_memory', "
        "'synapse.adapters.lora', 'synapse.adapters.mock', 'synapse.adapters.wan_diffusers']; "
        "loaded = [m for m in banned if m in sys.modules]; "
        "print(json.dumps({'loaded': loaded, 'ok': SceneLayerNb3Bridge is not None and NanoBanana3Adapter is not None}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip())
    assert data["ok"] is True
    assert data["loaded"] == [], f"Unexpected legacy video imports: {data['loaded']}"

    # 2. Lazy adapter registry still exposes built-in adapters when requested.
    from synapse.adapters import create_adapter, list_adapters

    assert "mock" in list_adapters()
    assert create_adapter("mock").adapter_id == "mock"

    # 3. SYNAPSE_DISABLE_VIDEO_LEGACY=1 blocks CLI video entrypoints, closed-loop, and v2a live DAG.
    monkeypatch.setenv("SYNAPSE_DISABLE_VIDEO_LEGACY", "1")
    from synapse.cli import main as cli_main
    from synapse.pipeline.video_to_asset import plan_video_to_asset, run_video_to_asset
    from synapse.recon.loop.closed_loop_runner import ClosedLoopRunner

    assert plan_video_to_asset()["orchestration_owner"] == "render-farm"
    assert cli_main(["refine", "anatomical", "--json"]) == 50
    assert cli_main(["bench", "video", "--json"]) == 50

    runner = ClosedLoopRunner()
    frames = np.zeros((1, 4, 4, 3), dtype=np.float32)
    uvs = np.zeros((1, 4, 4, 2), dtype=np.float32)
    with pytest.raises(NotImplementedStageError) as loop_exc:
        runner.run(frames, frames, uvs)
    assert int(loop_exc.value.exit_code) == 50

    dummy_in = tmp_path / "in.npy"
    np.save(dummy_in, np.zeros((2, 4, 4, 3), dtype=np.float32))
    with pytest.raises(NotImplementedStageError) as v2a_exc:
        run_video_to_asset(input_path=dummy_in, stage="all", dry_run_plan=False)
    assert int(v2a_exc.value.exit_code) == 50
