"""Regression tests for M88/M91 P0 & P1 hardening (fix/m88-hardening).

Covers every audit defect closed in this PR:
1. [P0] Server-level ``commercial_only=True`` firewall is strictly non-overridable by
   per-request ``params`` (``commercial_only=False`` / ``allow_non_commercial=True``) across
   sync ``/v1/{service}``, async ``/v1/{service}/jobs``, NDJSON stream, and live HTTP.
2. [P0] ``inputs["video_path"]`` path-traversal sandbox validation (HTTP 400 /
   ``ERR_UNSAFE_IMAGE_PATH``) in ``_validate_and_extract_motion_signal`` and
   ``GvhmrMotionAdapter._try_run_real_runtime`` BEFORE any ``read_bytes()`` or worker launch.
3. [P0] Class-level ``commercial_allowed = False`` directly from ``build_default_adapters()``
   on the 5 NC studio adapters (``composable_human``, ``diffusion_renderer``, ``dust3r_sam2``,
   ``gvhmr_motion``, ``hunyuan3d``) and ``motion_extract``.
4. [P0] Live loopback HTTP ``run_couture_synth(serving_url=...)`` against ``ServingHTTPServer``
   ``/v1/couture_synth`` succeeds end-to-end (including multi-part matte+specular ``blouse``)
   and ``_invoke_couture_serving_http`` reads ``microsurface.mikk_t_space_verified`` fallback.
5. [P1] ``weights_ready() == runtime_ready()`` on all 7 runtime-overriding adapters
   (``SAM2Adapter``, ``GvhmrAdapter``, ``CoutureSynthAdapter``, ``MotionExtractAdapter``,
   ``FaceLandmarkBaAdapter``, ``Dinov2EmbedAdapter``, ``ArcfaceR100Adapter``), ``--check-weights``
   honors ``runtime_ready or weights_ready``, and ``video_to_asset`` honors ``runtime_ready``.
6. [P1] Tightened fail-closed defaults:
   - ``neural_video_generate`` defaults to ``"wan"`` (not ``"mock"``) when ``serving_url``,
     ``model_path``, or ``wan_model_path`` is set without explicit ``adapter``.
   - ``run_domain_recon_pipeline`` defaults to ``allow_procedural_fallback=False``.
   - ``FlowGRPOConfig``, ``run_flow_grpo_training``, ``rl_flow_grpo_train``, and
     ``synapse rl train-grpo`` default to ``allow_proxy_candidate=False``.
   - ``run_local_dpo_construct_job``, ``rl_local_dpo_construct``, and
     ``synapse rl construct-local`` default to ``strategy="model_inpaint"``.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.adapters import (
    ArcfaceR100Adapter,
    CoutureSynthAdapter,
    Dinov2EmbedAdapter,
    FaceLandmarkBaAdapter,
    GvhmrAdapter,
    MotionExtractAdapter,
    SAM2Adapter,
    build_default_adapters,
)
from dervgen_serving.schemas import encode_ndarray
from dervgen_serving.server import ServingEngine, create_http_server
from dervgen_serving.server import main as serving_main
from dervgen_serving.studio_adapters import (
    GvhmrMotionAdapter,
    ReconModelRunnerRegistry,
    UnsafeImagePathError,
    WhamCommercialAdapter,
    _validate_and_extract_motion_signal,
)
from synapse.cli import main_synapse
from synapse.couture.synth import (
    CoutureSynthConfig,
    _invoke_couture_serving_http,
    run_couture_synth,
)
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.pipeline.bundle_worker import BundleManifest, HardwareBudget
from synapse.pipeline.stages.core import handle_neural_video_generate
from synapse.pipeline.stages.rl import handle_rl_flow_grpo_train, handle_rl_local_dpo_construct
from synapse.pipeline.video_to_asset import run_video_to_asset
from synapse.recon.domains import AssetReconSpec, DomainReconContext, run_domain_recon_pipeline
from synapse.rl.flow_grpo import FlowGRPOConfig, run_flow_grpo_training
from synapse.training.local_dpo import run_local_dpo_construct_job

_NC_STUDIO_ADAPTERS: tuple[str, ...] = (
    "composable_human",
    "diffusion_renderer",
    "dust3r_sam2",
    "gvhmr_motion",
    "hunyuan3d",
)


def _post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. P0 Commercial Firewall Bypass Hardening & Class-Level commercial_allowed
# ---------------------------------------------------------------------------


def test_build_default_adapters_declares_false_commercial_allowed_directly(tmp_path: Path) -> None:
    """5 NC studio adapters + motion_extract expose commercial_allowed=False directly."""
    adapters = build_default_adapters(cas_dir=tmp_path / "cas", allow_mock=True)
    for name in (*_NC_STUDIO_ADAPTERS, "motion_extract"):
        assert name in adapters
        assert type(adapters[name]).commercial_allowed is False
        assert adapters[name].commercial_allowed is False


def test_commercial_only_engine_cannot_be_bypassed_by_client_params(tmp_path: Path) -> None:
    """Client params commercial_only=False / allow_non_commercial=True NEVER bypass HTTP 403."""
    engine = ServingEngine(
        cas_dir=tmp_path / "cas",
        allow_mock=True,
        commercial_only=True,
        allow_non_commercial=True,  # Contradictory flag: commercial_only=True MUST win!
    )
    try:
        assert engine.allow_non_commercial is False
        bypass_payload: dict[str, Any] = {
            "inputs": {},
            "params": {"commercial_only": False, "allow_non_commercial": True},
        }
        for svc in (*_NC_STUDIO_ADAPTERS, "gvhmr", "motion_extract", "arcface_r100"):
            code, body = engine.infer(svc, bypass_payload)
            assert code == 403, f"Bypass succeeded on sync /v1/{svc}: {code} {body}"
            assert body["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"

            jcode, jbody = engine.submit_job(svc, bypass_payload)
            assert jcode == 403, f"Bypass succeeded on async /v1/{svc}/jobs: {jcode} {jbody}"
            assert jbody["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"

            scode, events = engine.stream_job_events(svc, bypass_payload)
            assert scode == 403, f"Bypass succeeded on NDJSON /v1/{svc}/jobs: {scode}"
            assert events[-1]["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 2. P0 Video Path Traversal Sandbox Protection (HTTP 400)
# ---------------------------------------------------------------------------


def test_motion_video_path_traversal_blocked_with_http_400_before_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out-of-sandbox video_path is rejected with HTTP 400 / ERR_UNSAFE_IMAGE_PATH before reading."""
    cas_dir = tmp_path / "cas"
    cas_dir.mkdir()
    outside_secret = tmp_path / "outside_secret.mp4"
    outside_secret.write_bytes(b"SECRET_VIDEO_PAYLOAD" * 32)
    monkeypatch.delenv("DERVGEN_SERVING_INPUT_ROOT", raising=False)
    monkeypatch.delenv("DERVGEN_SERVING_ALLOWED_IMAGE_ROOTS", raising=False)

    # 2a. Direct helper rejects missing roots & out-of-root paths
    with pytest.raises(UnsafeImagePathError):
        _validate_and_extract_motion_signal(
            {"video_path": str(outside_secret)}, "wham_comm", allowed_roots=(cas_dir,)
        )
    with pytest.raises(UnsafeImagePathError):
        _validate_and_extract_motion_signal(
            {"video_path": "../../etc/passwd"}, "wham_comm", allowed_roots=(cas_dir,)
        )

    # 2b. ServingEngine returns HTTP 400 (ERR_UNSAFE_IMAGE_PATH) on wham_comm & gvhmr_motion
    rng = np.random.default_rng(88)
    for svc_name, req_keys in (
        ("wham_comm", WhamCommercialAdapter.required_state_dict_keys),
        ("gvhmr_motion", GvhmrMotionAdapter.required_state_dict_keys),
    ):
        sdir = cas_dir / svc_name
        sdir.mkdir(parents=True, exist_ok=True)
        weights_payload: dict[str, Any] = {
            k: rng.standard_normal((8, 8)).astype(np.float32) for k in req_keys
        }
        np.savez(sdir / "weights.npz", **weights_payload)

    engine = ServingEngine(
        cas_dir=cas_dir,
        allow_mock=True,
        commercial_only=False,
        allow_non_commercial=True,
    )
    try:
        for svc in ("wham_comm", "gvhmr_motion"):
            for bad_vpath in ("../../etc/passwd", "/etc/passwd", str(outside_secret)):
                code, resp = engine.infer(
                    svc,
                    {
                        "inputs": {"video_path": bad_vpath},
                        "params": {"allow_non_commercial": True, "strict_real_3d": False},
                    },
                )
                assert code == 400, f"Expected HTTP 400 for {svc} video_path={bad_vpath}: {resp}"
                assert resp["error_code"] == "ERR_UNSAFE_IMAGE_PATH"

        # Safe video inside CAS root succeeds in mock mode
        inside_vid = cas_dir / "safe_clip.mp4"
        inside_vid.write_bytes(b"\x00\x00\x00\x18ftypmp42" * 16)
        ok_code, ok_resp = engine.infer(
            "wham_comm",
            {"inputs": {"video_path": str(inside_vid)}, "params": {"strict_real_3d": False}},
        )
        assert ok_code == 200, ok_resp
    finally:
        engine.close()

    # 2c. GvhmrMotionAdapter._try_run_real_runtime rejects traversal BEFORE invoking worker
    called: list[str] = []

    def _boom_extract(video_path: str, **_kwargs: Any) -> Any:
        called.append(video_path)
        raise AssertionError("extract_video_motion must NOT be called for unsafe video_path")

    import synapse.recon.motion_extract as motion_extract_mod

    monkeypatch.setenv("DERVGEN_RECON_WORKER_GVHMR", "/bin/true")
    monkeypatch.setattr(motion_extract_mod, "extract_video_motion", _boom_extract)
    ReconModelRunnerRegistry.clear_custom_runners()
    gvhmr_adp = GvhmrMotionAdapter(cas_dir=cas_dir, allow_mock=False, allow_non_commercial=True)
    with pytest.raises(UnsafeImagePathError):
        gvhmr_adp.infer({"video_path": str(outside_secret)}, {"allow_non_commercial": True})
    assert called == []


# ---------------------------------------------------------------------------
# 3. P0 Live Loopback HTTP CoutureSynth Contract Roundtrip
# ---------------------------------------------------------------------------


def test_live_loopback_http_couture_synth_roundtrip_and_microsurface_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_couture_synth(serving_url=...) succeeds end-to-end against live /v1/couture_synth."""
    ReconModelRunnerRegistry.clear_custom_runners()
    worker_script = tmp_path / "couture_worker.py"
    worker_script.write_text(
        "\n".join(
            [
                "import json, math, sys",
                "req = json.loads(sys.stdin.read())",
                "grid = [[round(0.44 + 0.18 * (0.5 + 0.5 * math.sin(r * 0.41 + c * 0.37)), 4) for c in range(64)] for r in range(64)]",
                "print(json.dumps({'roughness_grid': grid, 'worker_service': req['service']}))",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DERVGEN_RECON_WORKER_COUTURE_SYNTH", f"{sys.executable} {worker_script}")
    monkeypatch.delenv("SYNAPSE_COUTURE_WEIGHTS_DIR", raising=False)

    server = create_http_server(
        "127.0.0.1",
        0,
        service="couture_synth",
        cas_dir=tmp_path / "cas",
        allow_mock=False,
        commercial_only=True,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        # Multi-part blouse (matte silk + specular buttons) exercises per-part roughness_grids & MikkT
        res = run_couture_synth(
            CoutureSynthConfig(
                category="blouse",
                ref="french_silk_blouse",
                out_dir=tmp_path / "couture_http_out",
                serving_url=base_url,
                dry_run_contract=False,
            )
        )
        assert res.provenance["execution_mode"] == "live_inference"
        assert res.microsurface_report["passed"] is True
        assert res.microsurface_report["mikk_t_space_verified"] is True
        assert len(res.parts) == 2
        assert Path(res.manifest_path).is_file()
        assert Path(res.provenance_path).is_file()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    # Also verify _invoke_couture_serving_http fallback reads nested microsurface.mikk_t_space_verified
    matte_grid = [
        [round(0.45 + 0.16 * (0.5 + 0.5 * np.sin(r * 0.4 + c * 0.3)), 4) for c in range(64)]
        for r in range(64)
    ]

    class _NestedMikkHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "status": "ok",
                    "outputs": {
                        "is_mock": False,
                        "parts": [
                            {
                                "part_id": "skirt_shell",
                                "wearable_slot": "apparel_mid",
                                "finish_class": "organic_or_fabric_matte",
                                "openpbr": {
                                    "coat_weight": 0.0,
                                    "roughness_base": 0.52,
                                    "metallic": 0.0,
                                    "albedo_range_linear": [0.05, 0.78],
                                },
                                "offbody_vertex_count": 4000,
                                "worn_vertex_count": 4000,
                                "roughness_grid": matte_grid,
                                "microsurface": {
                                    "mikk_t_space_verified": True,
                                    "tangent_normal_hf_energy": 0.05,
                                },
                            }
                        ],
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv2 = ThreadingHTTPServer(("127.0.0.1", 0), _NestedMikkHandler)
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t2.start()
    try:
        url2 = f"http://127.0.0.1:{srv2.server_address[1]}"
        _ep, live_parts, _raw = _invoke_couture_serving_http(
            CoutureSynthConfig(category="skirt", ref="silk", out_dir=tmp_path / "nested"),
            url2,
        )
        assert len(live_parts) == 1
        assert live_parts[0].mikk_t_space_verified is True
        assert live_parts[0].tangent_normal_hf_energy == pytest.approx(0.05)
    finally:
        srv2.shutdown()
        srv2.server_close()
        t2.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 4. P1 weights_ready() == runtime_ready() Parity, --check-weights, video_to_asset
# ---------------------------------------------------------------------------


def test_seven_adapters_weights_ready_matches_runtime_ready_and_check_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """All 7 runtime-overriding adapters report weights_ready() == runtime_ready() without recursion."""
    cas_dir = tmp_path / "empty_cas"
    cas_dir.mkdir()
    monkeypatch.setenv("DERVGEN_RECON_WORKER_GVHMR", "/bin/true")
    monkeypatch.setenv("DERVGEN_RECON_WORKER_COUTURE_SYNTH", "/bin/true")
    monkeypatch.setenv("DERVGEN_RECON_WORKER_FACE_LANDMARK_BA", "/bin/true")
    monkeypatch.setattr(SAM2Adapter, "_has_upstream_sam2_runtime", lambda self: True)

    dino_w = tmp_path / "dinov2.safetensors"
    dino_w.write_bytes(b"\x01" * 64)
    monkeypatch.setenv("DERVGEN_DINOV2_WEIGHTS_PATH", str(dino_w))

    arc_w = tmp_path / "arcface.onnx"
    arc_w.write_bytes(b"\x01" * 64)
    monkeypatch.setenv("SYNAPSE_ARCFACE_WEIGHTS_PATH", str(arc_w))

    adapters = [
        SAM2Adapter(cas_dir=cas_dir),
        GvhmrAdapter(cas_dir=cas_dir),
        CoutureSynthAdapter(cas_dir=cas_dir),
        MotionExtractAdapter(cas_dir=cas_dir),
        FaceLandmarkBaAdapter(cas_dir=cas_dir),
        Dinov2EmbedAdapter(cas_dir=cas_dir),
        ArcfaceR100Adapter(cas_dir=cas_dir),
    ]
    for adp in adapters:
        assert adp.runtime_ready() is True, f"{type(adp).__name__}.runtime_ready() expected True"
        assert adp.weights_ready() is True, f"{type(adp).__name__}.weights_ready() expected True"

    # --check-weights on gvhmr exits 0 when runtime_ready / weights_ready is True
    rc = serving_main(["--service", "gvhmr", "--cas-dir", str(cas_dir), "--check-weights"])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["missing_services"] == []
    assert out_json["weights_ready"]["gvhmr"] is True
    assert out_json["runtime_ready"]["gvhmr"] is True


def test_video_to_asset_honors_runtime_ready_from_foundary_health(tmp_path: Path) -> None:
    """video_to_asset accepts runtime_ready=True even when legacy weights_ready reports False."""
    src_video = tmp_path / "clip.npy"
    np.save(src_video, np.full((3, 16, 16, 3), 120, dtype=np.uint8))

    dinov2_called: list[bool] = []

    class _RuntimeReadyFoundary(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            _ = (format, args)

        def do_GET(self) -> None:
            payload = {
                "status": "ok",
                "allow_mock": False,
                "weights_ready": {"wan4_open": False, "trellis2": False, "dinov2_embed": False},
                "runtime_ready": {"wan4_open": True, "trellis2": True, "dinov2_embed": True},
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            svc = self.path.rstrip("/").split("/")[-1]
            if svc == "dinov2_embed":
                dinov2_called.append(True)
                out: dict[str, Any] = {
                    "embedding_768": (np.ones((768,), dtype=np.float32) / np.sqrt(768.0)).tolist(),
                    "commercial_allowed": True,
                }
            else:
                out = {"ok": True, "commercial_allowed": True}
            raw = json.dumps({"status": "ok", "service": svc, "outputs": out}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RuntimeReadyFoundary)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        res = run_video_to_asset(
            input_path=src_video,
            stage="stage1",
            output_dir=tmp_path / "v2a_out",
            category="prop",
            commercial_only=True,
            foundary_url=base_url,
            require_live_gpu=True,
            probe_backend="cpu_deterministic",
            models="wan4_open,trellis2",
        )
        assert res["command"] == "video-to-asset.run"
        assert dinov2_called == [True]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 5. P1 Tightened Fail-Closed Defaults
# ---------------------------------------------------------------------------


def test_neural_video_generate_defaults_to_wan_when_real_backend_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When adapter is omitted and serving_url/model_path/wan_model_path is set, default is 'wan'."""
    captured: list[str] = []

    def _spy_build(
        adapter_name: str,
        params: dict[str, Any],
        *,
        traceparent: str | None = None,
    ) -> Any:
        _ = (params, traceparent)
        captured.append(adapter_name)
        raise RuntimeError("stop-after-select")

    import synapse.pipeline.stages.core as core_mod

    monkeypatch.setattr(core_mod, "_build_neural_adapter", _spy_build)

    for key, val in (
        ("serving_url", "http://127.0.0.1:8080/v1/wan"),
        ("model_path", "/models/wan2.1"),
        ("wan_model_path", "/models/wan2.1-i2v"),
    ):
        captured.clear()
        manifest = BundleManifest(
            job_id=f"test-default-wan-{key}",
            stage="neural_video_generate",
            inputs={"fgpp_dir": str(tmp_path)},
            outputs={"video": str(tmp_path / "out.npy")},
            params={key: val, "num_frames": 5, "height": 64, "width": 64},
            hardware_budget=HardwareBudget(free_vram_gb=48.0),
        )
        with pytest.raises(RuntimeError, match="stop-after-select"):
            handle_neural_video_generate(manifest)
        assert captured == ["wan"], f"Expected adapter='wan' when {key!r} is set, got {captured}"

    # When no real backend key is present, compatibility fallback stays "mock"
    captured.clear()
    manifest_empty = BundleManifest(
        job_id="test-default-mock",
        stage="neural_video_generate",
        inputs={"fgpp_dir": str(tmp_path)},
        outputs={"video": str(tmp_path / "out.npy")},
        params={"num_frames": 5, "height": 64, "width": 64},
    )
    with pytest.raises(RuntimeError, match="stop-after-select"):
        handle_neural_video_generate(manifest_empty)
    assert captured == ["mock"]


def test_domain_recon_pipeline_defaults_to_fail_closed_no_procedural_fallback() -> None:
    """run_domain_recon_pipeline default allow_procedural_fallback=False fails closed (Exit 30)."""
    spec = AssetReconSpec(
        asset_id="fail_closed_prop",
        domain="generic_rigid",
        representation="watertight_mesh",
    )
    empty_ctx = DomainReconContext(
        asset_id="fail_closed_prop",
        views_rgba=[],
        camera_rig={},
        domain="generic_rigid",
        representation="watertight_mesh",
    )
    with pytest.raises(BackendUnavailableError) as exc_info:
        run_domain_recon_pipeline(spec, empty_ctx)
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


def test_flow_grpo_defaults_to_allow_proxy_candidate_false(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """FlowGRPOConfig, run_flow_grpo_training, stage, and CLI default allow_proxy_candidate=False."""
    assert FlowGRPOConfig().allow_proxy_candidate is False

    with pytest.raises(ContractValidationError) as exc_fn:
        run_flow_grpo_training(
            category="motion",
            rank=4,
            steps=1,
            mock_backbone=True,
            output_dir=tmp_path / "fn_out",
        )
    assert exc_fn.value.exit_code == ExitCode.CONTRACT_ERROR

    manifest = BundleManifest(
        job_id="grpo-default-strict",
        stage="rl_flow_grpo_train",
        params={"category": "motion", "rank": 4, "steps": 1, "mock_backbone": True},
        outputs={"weights_dir": str(tmp_path / "stage_out")},
    )
    with pytest.raises(ContractValidationError) as exc_stage:
        handle_rl_flow_grpo_train(manifest)
    assert exc_stage.value.exit_code == ExitCode.CONTRACT_ERROR

    rc = main_synapse(
        [
            "--json",
            "rl",
            "train-grpo",
            "--mock-backbone",
            "--output",
            str(tmp_path / "cli_out"),
        ]
    )
    assert rc == int(ExitCode.CONTRACT_ERROR)
    capsys.readouterr()


def test_local_dpo_defaults_to_model_inpaint_across_api_stage_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """LocalDPO API, stage, and CLI default strategy='model_inpaint' (fail closed 30 without VACE)."""
    with pytest.raises(BackendUnavailableError) as exc_fn:
        run_local_dpo_construct_job(num_frames=3, height=16, width=16)
    assert exc_fn.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    manifest = BundleManifest(
        job_id="dpo-default-inpaint",
        stage="rl_local_dpo_construct",
        params={"num_frames": 3, "height": 16, "width": 16},
        outputs={"pairs_dir": str(tmp_path / "stage_dpo")},
    )
    with pytest.raises(BackendUnavailableError) as exc_stage:
        handle_rl_local_dpo_construct(manifest)
    assert exc_stage.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    rc = main_synapse(["--json", "rl", "construct-local"])
    assert rc == int(ExitCode.BACKEND_UNAVAILABLE)
    capsys.readouterr()

    # Passing --serving-url WITHOUT --strategy automatically uses FoundaryVaceBackend (model_inpaint)!
    received_reqs: list[dict[str, Any]] = []
    frames = np.full((3, 16, 16, 3), 100, dtype=np.uint8)
    video_npy = tmp_path / "clip.npy"
    np.save(video_npy, frames)

    class _FakeVaceHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_reqs.append(req_body)
            out_frames = np.clip(frames.astype(np.int32) + 25, 0, 255).astype(np.uint8)
            raw = json.dumps(
                {
                    "status": "ok",
                    "outputs": {"frames": encode_ndarray(out_frames)},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeVaceHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        serving_url = f"http://127.0.0.1:{srv.server_address[1]}/v1/vace"
        cli_out = tmp_path / "cli_vace_default"
        rc_ok = main_synapse(
            [
                "--json",
                "rl",
                "construct-local",
                "--video",
                str(video_npy),
                "--serving-url",
                serving_url,
                "--output",
                str(cli_out),
            ]
        )
        assert rc_ok == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["strategy"] == "model_inpaint"
        assert payload["vace_backend"] == "foundary_http"
        assert len(received_reqs) == 1
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)
