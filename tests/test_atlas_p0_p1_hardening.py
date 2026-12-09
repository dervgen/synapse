"""Regression tests for Atlas P0/P1 architecture audit hardening."""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
from dervgen_serving import (
    SERVING_SERVICES,
    ServingEngine,
    create_http_server,
    encode_ndarray,
    resolve_gpu_budget_profile,
)
from dervgen_serving.adapters import BaseServingAdapter
from dervgen_serving.server import _parse_args as parse_serving_args
from dervgen_serving.studio_adapters import (
    FACE_TEX_ADAPTER_CLASSES,
    FACE_TEX_SERVING_SPECS,
    ReconModelRunnerRegistry,
)
from synapse.adapters.base import VideoGenerationConfig
from synapse.adapters.vace import ConditionMode, MockVaceBackend, VaceAdapter
from synapse.adapters.wan import FoundaryHttpTransport
from synapse.bench.face_tex_bench import (
    FaceTexBenchManifest,
    aggregate_face_tex_scorecard,
    evaluate_procedural_face_asset,
)
from synapse.bench.face_tex_report import export_face_tex_scorecard_to_traceboard
from synapse.bridge import (
    FulgurHeadlessAovProvider,
    aether_bridge,
    native_compute_hausdorff,
)
from synapse.bridge.aether_bridge import native_compute_chamfer
from synapse.errors import ContractValidationError
from synapse.metrics.profiles import evaluate_metrics_gate
from synapse.metrics.temporal import FVDResult
from synapse.physics import AnalyticalPhysicsEvaluator, PhysicsEvaluationConfig
from synapse.pipeline.bundle_worker import BundleManifest, JobBundleWorker
from synapse.pipeline.sandbox import resolve_stage_output_path
from synapse.refine.pipeline import LocalRefinementPipeline
from synapse.refine.roi_tracker import parse_rois_json
from synapse.refine.types import AnatomicalRegion
from synapse.render_core.pyramid import separable_gaussian
from synapse.rl.reward_model import CompositeRewardModel
from synapse.rl.schemas import CompositeRewardConfig
from synapse.rsi.dual_verifier import MeshTriDomainPhysicsChecker

# ---------------------------------------------------------------------------
# P0-1: render_core separable_gaussian zero cross-channel bleed
# ---------------------------------------------------------------------------


def test_separable_gaussian_3d_rgb_zero_cross_channel_bleed() -> None:
    """3D (H, W, 3) blur must never bleed energy across color channels."""
    img = np.zeros((24, 24, 3), dtype=np.float32)
    img[8:16, 8:16, 0] = 1.0  # Pure red square; G and B strictly zero.

    blurred = separable_gaussian(img, sigma=2.0)

    assert blurred.shape == img.shape
    assert blurred.dtype == img.dtype
    assert np.all(blurred[:, :, 1] == 0.0), "Green channel contaminated by red blur"
    assert np.all(blurred[:, :, 2] == 0.0), "Blue channel contaminated by red blur"
    # Spatial blur actually occurred on channel 0
    assert blurred[7, 12, 0] > 0.0
    assert blurred[12, 12, 0] < 1.0


# ---------------------------------------------------------------------------
# P0-2: metrics evaluate_metrics_gate FVDResult compatibility
# ---------------------------------------------------------------------------


def test_evaluate_metrics_gate_accepts_fvd_result_object() -> None:
    """evaluate_metrics_gate must extract scalar FVD from FVDResult without TypeError."""
    pass_verdict = evaluate_metrics_gate(
        {"fvd": FVDResult(value=45.0, is_proxy_metric=False)},
        "track_b_video",
    )
    assert pass_verdict.passed is True
    assert pass_verdict.violations == []

    fail_verdict = evaluate_metrics_gate(
        {"fvd": FVDResult(value=999.0, is_proxy_metric=False)},
        "track_b_video",
    )
    assert fail_verdict.passed is False
    assert len(fail_verdict.violations) == 1
    assert fail_verdict.violations[0].measured == pytest.approx(999.0)

    proxy_verdict = evaluate_metrics_gate(
        {"fvd": FVDResult(value=10.0, is_proxy_metric=True)},
        "track_b_video",
    )
    assert proxy_verdict.passed is False

    # Duck-typed containers with .fvd / .score attributes
    duck_fvd = SimpleNamespace(fvd=50.0, is_proxy_metric=False)
    assert evaluate_metrics_gate({"fvd": duck_fvd}, "track_b_video").passed is True
    duck_score = SimpleNamespace(score=50.0, is_proxy_metric=False)
    assert evaluate_metrics_gate({"fvd": duck_score}, "track_b_video").passed is True


# ---------------------------------------------------------------------------
# P0-3: refine parse_rois_json regions + anatomical_quality_score + execution
# ---------------------------------------------------------------------------


def test_parse_rois_json_all_regions_and_pipeline_executes_rois() -> None:
    """Parsed ROIs map all 5 AnatomicalRegions and execute instead of 100% bypassing."""
    frames = np.full((1, 64, 64, 3), 0.5, dtype=np.float32)
    meta = {
        "rois": [
            {"region": "HAND", "bbox_xyxy": [4, 4, 24, 24], "confidence": 0.96, "frame_index": 0},
            {
                "region": "FACE",
                "bbox_xyxy": [28, 4, 52, 28],
                "confidence": 0.95,
                "anatomical_quality_score": 0.95,
                "frame_index": 0,
            },
            {"region": "FOOT", "bbox_xyxy": [4, 32, 20, 56], "frame_index": 0},
            {"region": "HAIR", "bbox_xyxy": [24, 32, 40, 56], "frame_index": 0},
            {"region": "FULL_BODY", "bbox_xyxy": [0, 0, 64, 64], "frame_index": 0},
        ]
    }
    parsed = parse_rois_json(meta, num_frames=1, height=64, width=64, frames=frames)
    rois = parsed[0]
    assert [r.region for r in rois] == [
        AnatomicalRegion.HAND,
        AnatomicalRegion.FACE,
        AnatomicalRegion.FOOT,
        AnatomicalRegion.HAIR,
        AnatomicalRegion.FULL_BODY,
    ]
    assert rois[0].anatomical_quality_score == pytest.approx(0.0)
    assert rois[1].anatomical_quality_score == pytest.approx(0.95)
    assert rois[2].confidence == pytest.approx(0.5)

    pipeline = LocalRefinementPipeline()
    with (
        mock.patch.object(
            pipeline.hand_refiner, "refine", wraps=pipeline.hand_refiner.refine
        ) as hand_spy,
        mock.patch.object(
            pipeline.face_refiner, "refine", wraps=pipeline.face_refiner.refine
        ) as face_spy,
    ):
        pipeline.run(frames, [[rois[0], rois[1]]])
        # HAND (unassessed anatomical_quality_score=0.0 despite confidence=0.96) MUST execute
        assert hand_spy.call_count == 1
        # FACE (explicitly assessed anatomical_quality_score=0.95 > 0.8) MUST be bypassed
        assert face_spy.call_count == 0


# ---------------------------------------------------------------------------
# P0-4: pipeline stages default output sandboxing
# ---------------------------------------------------------------------------


def test_pipeline_default_outputs_confined_to_workspace_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stages with omitted manifest.outputs must write strictly inside workspace_root, never CWD."""
    ws_dir = tmp_path / "workspace"
    cwd_dir = tmp_path / "unrelated_cwd"
    ws_dir.mkdir()
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    # Create a tiny valid RL local DPO stage with omitted outputs
    manifest = BundleManifest(
        job_id="sandbox-default-out-001",
        stage="rl_local_dpo_construct",
        inputs={},
        outputs={},
        params={
            "strategy": "procedural_artifact",
            "num_frames": 3,
            "height": 16,
            "width": 16,
            "num_regions": 1,
        },
    )
    worker = JobBundleWorker(workspace_root=str(ws_dir))
    res = worker.execute(manifest)
    assert res.exit_code == 0, res.message
    assert "pairs_dir" in res.output_files
    out_path = Path(res.output_files["pairs_dir"].path).resolve()
    assert out_path.is_relative_to(ws_dir.resolve())
    assert not (cwd_dir / "output").exists()

    # Sandbox helper must reject path traversal escaping workspace_root
    bad_manifest = BundleManifest(
        job_id="sandbox-escape-002",
        stage="rl_local_dpo_construct",
        inputs={},
        outputs={"pairs_dir": "../escaped_dir"},
        params={"_workspace_root": str(ws_dir)},
    )
    with pytest.raises(ContractValidationError):
        resolve_stage_output_path(bad_manifest, "pairs_dir", "output/local_dpo_pairs")

    # When only _bundle_dir is present, defaults anchor to bundle_dir
    bundle_dir = tmp_path / "bundle_dir"
    bundle_dir.mkdir()
    bd_manifest = BundleManifest(
        job_id="sandbox-bundle-003",
        stage="style_extract_and_map",
        inputs={},
        outputs={},
        params={"_bundle_dir": str(bundle_dir)},
    )
    resolved_bd = resolve_stage_output_path(
        bd_manifest, "style_profile", "output/style_profile.yaml"
    )
    assert resolved_bd.is_relative_to(bundle_dir.resolve())


# ---------------------------------------------------------------------------
# P0-6: dervgen_serving FaceTex routing, non-mesh validation, HTTP 400 vs 500, GPU profiles
# ---------------------------------------------------------------------------


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


def test_dervgen_serving_face_tex_routes_registered_and_non_mesh_validated(
    tmp_path: Path,
) -> None:
    """All 5 SYN-RFC-0072 /v1/face_* routes must be registered (no 404) and validate required_outputs."""
    for svc in FACE_TEX_ADAPTER_CLASSES:
        assert svc in SERVING_SERVICES
        assert ReconModelRunnerRegistry.get_spec(svc) is FACE_TEX_SERVING_SPECS[svc]

    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=tmp_path / "cas",
        allow_mock=False,
        gpu_profile="t4",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        code, models_payload = _http_json(f"{base}/v1/models")
        assert code == 200
        assert models_payload["gpu_profile"] == "colab-t4"
        assert models_payload["vram"]["max_vram_gb"] == pytest.approx(14.5)
        model_ids = {m["model_id"] for m in models_payload["models"]}
        for spec in FACE_TEX_SERVING_SPECS.values():
            assert spec.model_id in model_ids

        # Without CAS weights, all 5 /v1/face_* routes must return 503 (never 404!)
        for svc in FACE_TEX_ADAPTER_CLASSES:
            sc, body = _http_json(
                f"{base}/v1/{svc}",
                method="POST",
                payload={"inputs": {}, "params": {}},
            )
            assert sc == 503, f"Expected 503 for /v1/{svc}, got {sc}: {body}"

        # Register a non-mesh runner for face_parsing and verify 200 OK without vertices/faces
        def _fake_face_parsing(
            _dir: Path | None, _in: dict[str, Any], _p: dict[str, Any]
        ) -> dict[str, Any]:
            return {
                "landmarks_2d": encode_ndarray(np.zeros((68, 2), dtype=np.float32)),
                "parsing_mask": encode_ndarray(np.zeros((16, 16), dtype=np.uint8)),
            }

        ReconModelRunnerRegistry.register("face_parsing", _fake_face_parsing)
        try:
            (tmp_path / "cas" / "face_parsing").mkdir(parents=True)
            (tmp_path / "cas" / "face_parsing" / "model.safetensors").write_bytes(b"stub")
            sc_ok, body_ok = _http_json(
                f"{base}/v1/face_parsing",
                method="POST",
                payload={"inputs": {}, "params": {}},
            )
            assert sc_ok == 200, body_ok
            assert "landmarks_2d" in body_ok["outputs"]
            assert "parsing_mask" in body_ok["outputs"]
        finally:
            ReconModelRunnerRegistry.unregister("face_parsing")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_dervgen_serving_error_mapping_400_vs_500_and_gpu_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ValueError/ValidationError -> HTTP 400; unexpected RuntimeError -> HTTP 500; GPU profile env/CLI."""

    class _ExplodingAdapter(BaseServingAdapter):
        from dervgen_serving.adapters import AdapterMetadata

        meta = AdapterMetadata("boom", "test/boom", "test", 1)

        def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
            if params.get("bad_input"):
                raise ValueError("invalid parameter value")
            raise RuntimeError("unexpected internal cuda crash")

        def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
            return {}

        def _infer_synthetic(
            self, inputs: dict[str, Any], params: dict[str, Any]
        ) -> dict[str, Any]:
            return {}

    engine = ServingEngine(
        adapters={"boom": _ExplodingAdapter(cas_dir=tmp_path)},
        cas_dir=tmp_path,
        gpu_profile="a100",
    )
    try:
        assert engine.vram_manager.max_vram_gb == pytest.approx(37.0)
        # Pydantic ValidationError (inputs must be dict, not list) -> 400
        code_val, body_val = engine.infer("boom", {"inputs": ["not-a-dict"]})
        assert code_val == 400
        assert body_val["error_code"] == "ERR_INVALID_REQUEST"
        # ValueError -> 400
        code_400, _ = engine.infer("boom", {"inputs": {}, "params": {"bad_input": True}})
        assert code_400 == 400
        # Unexpected RuntimeError -> 500
        code_500, body_500 = engine.infer("boom", {"inputs": {}, "params": {}})
        assert code_500 == 500
        assert body_500["error_code"] == "ERR_INTERNAL_SERVER_ERROR"
    finally:
        engine.close()

    # GPU profile resolution via env and CLI args
    assert resolve_gpu_budget_profile("t4") == ("colab-t4", 14.5)
    assert resolve_gpu_budget_profile("l4") == ("colab-l4", 22.5)
    assert resolve_gpu_budget_profile("a100") == ("colab-a100-40g", 37.0)
    monkeypatch.setenv("DERVGEN_GPU_PROFILE", "t4")
    assert resolve_gpu_budget_profile() == ("colab-t4", 14.5)
    parsed_args = parse_serving_args(["--gpu-profile", "a100"])
    assert parsed_args.gpu_profile == "a100"


# ---------------------------------------------------------------------------
# P1-7: bridge, adapters, rsi, rl, physics, bench regression tests
# ---------------------------------------------------------------------------


def test_aether_bridge_uses_compute_chamfer_hausdorff(monkeypatch: pytest.MonkeyPatch) -> None:
    """aether_bridge calls compute_chamfer_hausdorff and converts metres to mm."""
    fake_mod = mock.MagicMock()
    fake_mod.compute_chamfer_hausdorff.return_value = {
        "valid": True,
        "chamfer_distance": 0.0004,  # (0.02 m)^2 -> 20 mm
        "hausdorff_distance": 0.035,  # 35 mm
    }
    monkeypatch.setattr(aether_bridge, "get_aether_metrics", lambda: fake_mod)

    pts_a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    pts_b = np.array([[0.0, 0.0, 0.02], [1.0, 0.0, 0.02]], dtype=np.float64)

    assert native_compute_chamfer(pts_a, pts_b) == pytest.approx(20.0)
    assert native_compute_hausdorff(pts_a, pts_b) == pytest.approx(35.0)
    assert fake_mod.compute_chamfer_hausdorff.call_count == 2


def test_fulgur_bridge_resolves_aov_kind_enum(monkeypatch: pytest.MonkeyPatch) -> None:
    """FulgurHeadlessAovProvider.readback_aov resolves fulgur.types.AovKind (not AOVKind)."""

    class _FakeBackend(IntEnum):
        VULKAN = 0
        NULL = 3

    class _FakeAovKind(IntEnum):
        FINAL_HDR = 7

    seen_kinds: list[Any] = []

    class _FakeRG:
        def readback_aov_ex(self, kind: Any, _dev: Any) -> np.ndarray:
            seen_kinds.append(kind)
            return np.zeros((4, 4, 3), dtype=np.float32)

    monkeypatch.setitem(sys.modules, "fulgur.types", SimpleNamespace(AovKind=_FakeAovKind))
    dev = SimpleNamespace(backend=_FakeBackend.VULKAN)
    with FulgurHeadlessAovProvider(
        backend=_FakeBackend.VULKAN, device=dev, render_graph=_FakeRG(), width=4, height=4
    ) as prov:
        prov.readback_aov("FINAL_HDR")
    assert seen_kinds == [_FakeAovKind.FINAL_HDR]


def test_foundary_http_transport_is_available_passes_allow_loopback() -> None:
    """FoundaryHttpTransport.is_available forwards allow_loopback to safe_urlopen."""
    transport = FoundaryHttpTransport(
        endpoint_url="http://127.0.0.1:8090/v1/generate",
        allow_loopback=True,
    )
    seen_kwargs: list[dict[str, Any]] = []

    class _Resp:
        status = 200

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(url: Any, **kwargs: Any) -> _Resp:
        seen_kwargs.append({"url": url, **kwargs})
        return _Resp()

    with mock.patch("synapse.bridge.http_security.safe_urlopen", side_effect=_fake_urlopen):
        assert transport.is_available() is True
    assert seen_kwargs and seen_kwargs[0].get("allow_loopback") is True


def test_vace_adapter_fgpp_7ch_branch_not_inverted() -> None:
    """VaceAdapter builds fgpp_control_tensor in FGPP_7CH mode, not VCU_UNIFIED mode."""
    from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence

    cam = CameraParams(
        fx=500.0,
        fy=500.0,
        cx=16.0,
        cy=16.0,
        width=32,
        height=32,
        view_matrix=np.eye(4, dtype=np.float64),
        z_near=0.1,
        z_far=100.0,
    )
    frame = FGPPFrame(
        camera=cam,
        depth=np.full((32, 32), 5.0, dtype=np.float32),
        world_normal=np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (32, 32, 1)),
        direct_radiance=np.full((32, 32, 3), 0.5, dtype=np.float32),
        base_color=np.full((32, 32, 3), 0.5, dtype=np.float32),
        roughness_metallic=np.zeros((32, 32, 2), dtype=np.float32),
        motion_vector=np.zeros((32, 32, 2), dtype=np.float32),
        cryptomatte_id=np.ones((32, 32), dtype=np.uint32),
        frame_index=0,
    )
    seq = FGPPSequence(frames=[frame], fps=24.0)
    cfg = VideoGenerationConfig(width=32, height=32, num_frames=1, fps=24.0)

    vace_fgpp = VaceAdapter(backend=MockVaceBackend(), condition_mode=ConditionMode.FGPP_7CH)
    vcu_fgpp = vace_fgpp.build_vcu_payload(seq, cfg)
    assert vcu_fgpp.fgpp_control_tensor is not None

    vace_unified = VaceAdapter(backend=MockVaceBackend(), condition_mode=ConditionMode.VCU_UNIFIED)
    vcu_unified = vace_unified.build_vcu_payload(seq, cfg)
    assert vcu_unified.fgpp_control_tensor is None


def test_rsi_and_rl_tridomain_fail_closed_on_nan_empty_and_fix_weights_used() -> None:
    """Tri-domain verifiers/rewards reject NaN/Inf/empty metrics and emit true weights_used."""
    checker = MeshTriDomainPhysicsChecker()
    nan_verdict = checker.verify_mesh_candidate(
        "nan_mesh",
        {
            "is_manifold": True,
            "scaled_jacobian_min": float("nan"),
            "self_intersection_count": 0,
            "hausdorff_p95": 0.002,
            "quad_score_total": 0.9,
            "rig_stress_score": 0.9,
            "uv_bake_score": 0.9,
        },
        jev_score=0.95,
    )
    assert nan_verdict.physics_passed is False
    assert nan_verdict.verdict == "HARD_NEGATIVE"
    assert any("NON_FINITE_METRIC" in r for r in nan_verdict.failure_attributions)

    rm = CompositeRewardModel(CompositeRewardConfig(reward_profile="quadforge_tridomain"))
    empty_bd = rm.evaluate({"asset_id": "empty", "metrics": {}})
    assert empty_bd.layer0_passed is False
    assert empty_bd.total_reward < 0.0
    assert "L0:empty_metrics" in empty_bd.veto_reasons

    nan_bd = rm.evaluate(
        {
            "asset_id": "nan",
            "metrics": {"is_manifold": 1.0, "scaled_jacobian_min": float("nan")},
        }
    )
    assert nan_bd.layer0_passed is False
    assert nan_bd.total_reward < 0.0
    assert any("non_finite_metric" in r for r in nan_bd.veto_reasons)

    good_bd = rm.evaluate(
        {
            "asset_id": "good",
            "metrics": {
                "is_manifold": 1.0,
                "scaled_jacobian_min": 0.85,
                "quad_score_total": 0.90,
                "hd95": 0.001,
                "uv_utilization": 0.80,
                "uv_overlap_ratio": 0.0,
                "acmr": 0.62,
                "bake_ssim": 0.94,
                "skeleton_accuracy": 0.90,
                "skin_weight_score": 0.90,
                "jacobian_flip_count": 0.0,
                "max_edge_stretch_ratio": 1.10,
                "bone_penetration_count": 0.0,
                "dual_diagonal_diff_p95": 0.02,
                "neural_score": 0.88,
            },
        }
    )
    assert good_bd.layer0_passed is True
    assert sum(good_bd.weights_used.values()) == pytest.approx(1.0, abs=1e-4)
    # Weights must NOT equal raw layer scores (layer1_geom != effective geom weight)
    assert good_bd.weights_used["geom"] == pytest.approx(0.8 * 0.55, abs=1e-4)
    assert good_bd.weights_used["rig"] == pytest.approx(0.8 * 0.25, abs=1e-4)
    assert good_bd.weights_used["uv"] == pytest.approx(0.8 * 0.20, abs=1e-4)
    assert good_bd.weights_used["neural_cap"] == pytest.approx(0.20, abs=1e-4)


def test_analytical_physics_evaluator_rejects_empty_and_high_angular_velocity() -> None:
    """AnalyticalPhysicsEvaluator fails closed on empty input and enforces max_angular_velocity_rad_s."""
    cfg = PhysicsEvaluationConfig(frame_rate=24.0, max_angular_velocity_rad_s=5.0)
    evaluator = AnalyticalPhysicsEvaluator(cfg)

    empty_res = evaluator.evaluate(skeleton=None, vertices_seq=None)
    assert empty_res.passed is False
    assert empty_res.physics_score == pytest.approx(0.0)
    assert empty_res.failure_reasons

    # Build a standing skeleton whose arm rotates by 90 deg in 1 frame (~37.7 rad/s > 5 rad/s)
    # while keeping bone length constant and feet planted.
    base = np.array(
        [
            [0.0, 0.90, 0.0],
            [0.0, 1.22, 0.0],
            [0.0, 1.52, 0.0],
            [0.0, 1.70, 0.0],
            [-0.23, 1.42, 0.0],
            [-0.23, 1.15, 0.0],
            [-0.23, 0.95, 0.0],
            [0.23, 1.42, 0.0],
            [0.23, 1.15, 0.0],
            [0.23, 0.95, 0.0],
            [-0.10, 0.62, 0.0],
            [-0.10, 0.28, 0.0],
            [-0.10, 0.02, 0.0],
            [0.10, 0.62, 0.0],
            [0.10, 0.28, 0.0],
            [0.10, 0.02, 0.0],
        ],
        dtype=np.float64,
    )
    seq = np.broadcast_to(base[np.newaxis, :, :], (4, 16, 3)).copy()
    # Flip right forearm 90 deg outward in frame 2 (exact same 0.27m bone length, huge angular vel)
    seq[2:, 8, :] = np.array([0.23 + 0.27, 1.42, 0.0], dtype=np.float64)
    seq[2:, 9, :] = np.array([0.23 + 0.47, 1.42, 0.0], dtype=np.float64)

    fast_res = evaluator.evaluate(skeleton=seq)
    assert fast_res.passed is False
    assert any("Angular velocity" in r for r in fast_res.failure_reasons)
    assert fast_res.metrics["max_angular_velocity_rad_s"] > 5.0


def test_face_tex_report_exports_via_probe_and_file_collector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """export_face_tex_scorecard_to_traceboard uses Probe/FileCollector, not SummaryWriter."""
    logged: list[tuple[str, float, int | None]] = []
    lifecycle: list[str] = []

    class _FakeFileCollector:
        def __init__(self, log_dir: Path) -> None:
            self.log_dir = log_dir

        def on_run_close(self) -> None:
            lifecycle.append("close")

    class _FakeProbe:
        def add_collector(self, collector: Any) -> None:
            lifecycle.append(f"collector:{collector.log_dir}")

        def activate(self) -> None:
            lifecycle.append("activate")

        def begin_run(self, name: str, **_kw: Any) -> None:
            lifecycle.append(f"begin:{name}")

        def log_scalar(self, tag: str, value: float, step: int | None = None) -> None:
            logged.append((tag, value, step))

        def end_run(self, status: str) -> None:
            lifecycle.append(f"end:{status}")

    monkeypatch.setitem(
        sys.modules,
        "aether_traceboard",
        SimpleNamespace(FileCollector=_FakeFileCollector, Probe=_FakeProbe),
    )

    manifest_path = (
        Path(__file__).resolve().parent.parent
        / "benchmarks"
        / "face_tex_bench"
        / "manifest_v1.json"
    )
    manifest = FaceTexBenchManifest.load(manifest_path)
    asset = manifest.select_assets("fast")[0]
    outcome = evaluate_procedural_face_asset(asset, recipe="cpu_classical", resolution=64)
    sc = aggregate_face_tex_scorecard("fast", "cpu_classical", [outcome])

    ok = export_face_tex_scorecard_to_traceboard(sc, tmp_path / "tb_out", step=7)
    assert ok is True
    assert any(tag.startswith("face_tex_bench/cpu_classical/") and s == 7 for tag, _, s in logged)
    assert any(tag.startswith("face_tex_bench/pillar/") and s == 7 for tag, _, s in logged)
    assert "end:finished" in lifecycle
