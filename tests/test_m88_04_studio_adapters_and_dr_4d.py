"""PLAN-M88 PR-M88-04 (NEG-M88-04) unit, negative-mutation, and 4D E2E HTTP tests.

Covers:
1. All 6 RFC-0116 adapters fail closed with HTTP 503 (Real3DRuntimeUnavailableError /
   ServiceWeightsUnavailableError) under default strict_real_3d=True without a real
   native runtime or isolated worker, and NEVER invoke _project_primary_weight.
2. Empty/corrupted/missing inputs to _BaseWorldMotionAdapter, DiffusionRendererAdapter,
   OpenDelightAdapter, Wan4OpenAdapter, and VdmUpscaler8kAdapter return HTTP 400
   (ValueError) even in explicit mock mode (allow_mock=True / strict_real_3d=False),
   and valid mock outputs consume real inputs and emit is_mock=True.
3. Isolated worker specs (SubprocessWorkerSpec / DERVGEN_RECON_WORKER_*) across RFC-0116
   adapters, including GvhmrMotionAdapter reusing scripts/workers/gvhmr_worker.py protocol.
4. FluxConceptAdapter NEVER falls through to Base3DModelAdapter._run_validated_pipeline
   producing a 60-vertex cylinder mesh; fails closed (503) without Diffusers FluxPipeline
   and dispatches cleanly to Diffusers FluxPipeline or 2D mock (zero vertices/faces).
5. _invoke_native_3d_package native dispatch for transformers (SegformerForSemanticSegmentation
   + AutoImageProcessor), diffusers (StableDiffusionPipeline &
   StableDiffusionControlNetInpaintPipeline), dust3r (module function dispatch), and
   instantmesh (nn.Module checkpoint load_state_dict), while keeping FACE_TEX_ADAPTER_CLASSES
   extensible for PLAN-GNM-HEAD-INTEGRATION (ADR-M88-08).
6. 4D bidirectional contract between DiffusionRendererAdapter / OpenDelightAdapter and
   FoundaryDiffusionRendererBackend:
   - 4D temporal batch [T, H, W, 3] preserved across inverse (depth, normals, albedo,
     roughness, metallic) and forward (relit_rgb);
   - E2E loopback HTTP server tests for is_available(), inverse_render(), forward_render();
   - HTTP 503 -> BackendUnavailableError(30), HTTP 403 -> ContractValidationError(10),
     and commercial_only=True auto-routing to /v1/open_delight.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
from dervgen_serving.adapters import ServiceWeightsUnavailableError, get_adapter
from dervgen_serving.schemas import SERVING_SERVICES, decode_ndarray, encode_ndarray
from dervgen_serving.server import ServingEngine, create_http_server
from dervgen_serving.studio_adapters import (
    FACE_TEX_ADAPTER_CLASSES,
    FACE_TEX_SERVING_SPECS,
    RFC0116_ADAPTER_CLASSES,
    RFC0116_WORKER_SPECS,
    FluxConceptAdapter,
    Real3DRuntimeUnavailableError,
    ReconModelRunnerRegistry,
    ReconModelRunnerSpec,
    SubprocessWorkerSpec,
    _invoke_native_3d_package,
)
from synapse.bridge.diffusion_renderer import (
    FoundaryDiffusionRendererBackend,
    GBufferResult,
    RelitResult,
)
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_valid_cas_npz(cas_dir: Path, service_name: str, keys: tuple[str, ...]) -> Path:
    svc_dir = cas_dir / service_name
    svc_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(8804)
    payload: dict[str, Any] = {k: rng.standard_normal((8, 8)).astype(np.float32) for k in keys}
    ckpt = svc_dir / "weights.npz"
    np.savez(ckpt, **payload)
    return ckpt


def _reserve_closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _LoopbackTestServer:
    """Thread-safe loopback HTTP server for E2E FoundaryDiffusionRendererBackend tests."""

    def __init__(self, handler_fn: Any) -> None:
        self.requests: list[dict[str, Any]] = []
        recorded = self.requests

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _handle(self, method: str) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                body = json.loads(raw.decode("utf-8")) if raw else None
                recorded.append({"method": method, "path": self.path, "body": body})
                status, resp = handler_fn(method, self.path, body)
                out = json.dumps(resp).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> _LoopbackTestServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 1. NEG-M88-04: strict_real_3d fail-closed across all 6 RFC-0116 adapters
# ---------------------------------------------------------------------------


def test_neg_m88_04_all_six_rfc0116_adapters_fail_closed_under_default_strict_real_3d(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under default strict_real_3d=True, all 6 RFC-0116 adapters fail closed (HTTP 503)."""
    monkeypatch.delenv("DERVGEN_STRICT_REAL_3D", raising=False)
    for spec in RFC0116_WORKER_SPECS.values():
        assert isinstance(spec, SubprocessWorkerSpec)
        for env_var in spec.env_worker_vars:
            monkeypatch.delenv(env_var, raising=False)
    ReconModelRunnerRegistry.clear_custom_runners()

    # Static guard: _project_primary_weight bypass MUST be completely eliminated.
    studio_src = (_REPO_ROOT / "python" / "dervgen_serving" / "studio_adapters.py").read_text(
        encoding="utf-8"
    )
    assert "_project_primary_weight" not in studio_src

    cas_dir = tmp_path / "cas"
    frames_4d = encode_ndarray(np.full((4, 16, 16, 3), 120, dtype=np.uint8))
    disp_2d = encode_ndarray(np.linspace(-1.0, 1.0, 16 * 16, dtype=np.float32).reshape(16, 16, 1))

    sample_inputs: dict[str, dict[str, Any]] = {
        "wan4_open": {"prompt": "knight turntable"},
        "vdm_upscaler_8k": {"displacement_map": disp_2d},
        "diffusion_renderer": {"frames": frames_4d},
        "delight_open": {"frames": frames_4d},
        "gvhmr_motion": {"frames": frames_4d},
        "wham_comm": {"frames": frames_4d},
    }

    for svc_name, adapter_cls in RFC0116_ADAPTER_CLASSES.items():
        _write_valid_cas_npz(cas_dir, svc_name, tuple(adapter_cls.required_state_dict_keys))

    engine = ServingEngine(
        cas_dir=cas_dir,
        allow_mock=False,
        commercial_only=False,
        allow_non_commercial=True,
    )
    try:
        for svc_name in RFC0116_ADAPTER_CLASSES:
            code, resp = engine.infer(
                svc_name,
                {
                    "service": svc_name,
                    "inputs": sample_inputs[svc_name],
                    "params": {"allow_non_commercial": True},
                },
            )
            assert code == 503, (
                f"Expected HTTP 503 for {svc_name} under strict_real_3d=True, got {code}: {resp}"
            )
            assert resp["error_code"] == "ERR_REAL_3D_RUNTIME_UNAVAILABLE"

            # Direct _infer_torch MUST also fail closed under default strict_real_3d=True
            adp = get_adapter(
                svc_name,
                cas_dir=cas_dir,
                allow_mock=False,
                allow_non_commercial=True,
            )
            with pytest.raises(ServiceWeightsUnavailableError) as exc_info:
                adp._infer_torch(sample_inputs[svc_name], {"allow_non_commercial": True})
            assert isinstance(exc_info.value, Real3DRuntimeUnavailableError)
            assert exc_info.value.http_status == 503
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 2. NEG-M88-04: Input validation & consumption even in explicit mock mode
# ---------------------------------------------------------------------------


def test_neg_m88_04_empty_and_corrupt_inputs_return_http_400_even_in_mock_mode(
    tmp_path: Path,
) -> None:
    """Empty/corrupt inputs MUST return HTTP 400 (ValueError) even with allow_mock=True / strict_real_3d=False."""
    ReconModelRunnerRegistry.clear_custom_runners()
    cas_dir = tmp_path / "cas"
    for svc_name, adapter_cls in RFC0116_ADAPTER_CLASSES.items():
        _write_valid_cas_npz(cas_dir, svc_name, tuple(adapter_cls.required_state_dict_keys))

    engine = ServingEngine(
        cas_dir=cas_dir,
        allow_mock=True,
        commercial_only=False,
        allow_non_commercial=True,
    )
    try:
        nan_frames = encode_ndarray(np.full((3, 8, 8, 3), np.nan, dtype=np.float32))
        bad_shape_frames = encode_ndarray(
            np.zeros((1, 8, 8, 3), dtype=np.uint8)
        )  # T=1 < 2 for motion
        nan_disp = encode_ndarray(np.full((8, 8, 1), np.inf, dtype=np.float32))

        bad_cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
            # Empty inputs across all 6 adapters
            ("gvhmr_motion", {}, {"allow_non_commercial": True, "strict_real_3d": False}),
            ("wham_comm", {}, {"strict_real_3d": False}),
            ("diffusion_renderer", {}, {"allow_non_commercial": True, "strict_real_3d": False}),
            ("delight_open", {}, {"strict_real_3d": False}),
            ("wan4_open", {}, {"strict_real_3d": False}),
            ("vdm_upscaler_8k", {}, {"strict_real_3d": False}),
            # Corrupt / non-finite / wrong-shape inputs
            (
                "gvhmr_motion",
                {"frames": nan_frames},
                {"allow_non_commercial": True, "strict_real_3d": False},
            ),
            ("wham_comm", {"frames": bad_shape_frames}, {"strict_real_3d": False}),
            (
                "wham_comm",
                {"video_path": str(tmp_path / "does_not_exist.mp4")},
                {"strict_real_3d": False},
            ),
            (
                "diffusion_renderer",
                {"frames": nan_frames},
                {"allow_non_commercial": True, "strict_real_3d": False},
            ),
            (
                "diffusion_renderer",
                {"frames": encode_ndarray(np.zeros((4, 8, 8, 3), dtype=np.uint8))},
                {"mode": "invalid_mode", "allow_non_commercial": True, "strict_real_3d": False},
            ),
            (
                "delight_open",
                {"albedo": encode_ndarray(np.zeros((2, 8, 8, 3), dtype=np.float32))},
                {"mode": "forward", "strict_real_3d": False},  # missing normals
            ),
            ("wan4_open", {"prompt": "   "}, {"strict_real_3d": False}),
            ("wan4_open", {"image": nan_frames}, {"strict_real_3d": False}),
            ("vdm_upscaler_8k", {"displacement_map": nan_disp}, {"strict_real_3d": False}),
        ]

        for svc, bad_in, params in bad_cases:
            code, resp = engine.infer(svc, {"service": svc, "inputs": bad_in, "params": params})
            assert code == 400, (
                f"Expected HTTP 400 for {svc} with {bad_in}/{params}, got {code}: {resp}"
            )

        # Verify _BaseWorldMotionAdapter actually consumes inputs (distinct frames -> distinct motion)
        rng_a = np.random.default_rng(1)
        rng_b = np.random.default_rng(2)
        frames_a = rng_a.integers(10, 80, size=(5, 8, 8, 3), dtype=np.uint8)
        frames_b = rng_b.integers(160, 250, size=(5, 8, 8, 3), dtype=np.uint8)
        frames_b[2:] = 20  # Distinct temporal profile

        c_a, r_a = engine.infer(
            "wham_comm",
            {"inputs": {"frames": encode_ndarray(frames_a)}, "params": {"strict_real_3d": False}},
        )
        c_b, r_b = engine.infer(
            "wham_comm",
            {"inputs": {"frames": encode_ndarray(frames_b)}, "params": {"strict_real_3d": False}},
        )
        assert c_a == 200 and c_b == 200
        assert r_a["outputs"]["is_mock"] is True
        mot_a = decode_ndarray(r_a["outputs"]["smplx_world_motion"])
        mot_b = decode_ndarray(r_b["outputs"]["smplx_world_motion"])
        assert mot_a.shape == (5, 22, 3)
        assert not np.allclose(mot_a, mot_b)
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 3. Isolated worker dispatch including GvhmrMotionAdapter -> gvhmr_worker.py
# ---------------------------------------------------------------------------


def test_gvhmr_motion_adapter_reuses_gvhmr_worker_protocol_and_isolated_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GvhmrMotionAdapter wires DERVGEN_RECON_WORKER_GVHMR (gvhmr_worker.py protocol) without CAS stubs."""
    ReconModelRunnerRegistry.clear_custom_runners()
    video_file = tmp_path / "clip.npy"
    np.save(video_file, np.zeros((6, 32, 32, 3), dtype=np.uint8))

    # Lightweight subprocess worker speaking the exact scripts/workers/gvhmr_worker.py JSON+NPZ contract
    worker_py = tmp_path / "gvhmr_worker.py"
    worker_py.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                f"sys.path.insert(0, {str(_REPO_ROOT / 'python')!r})",
                "import numpy as np",
                "from synapse.recon.motion_extract import SMPL22_JOINT_NAMES, SMPL22_PARENTS, SMPL22_REST_LOCAL_POSITIONS_M",
                "from synapse.recon.types import MocapKinematics",
                "req = json.loads(sys.stdin.read())",
                "t = 6",
                "jpos = np.zeros((t, 22, 3), dtype=np.float32)",
                "jpos[:, 0, 1] = 0.95",
                "jpos[:, 0, 2] = np.linspace(0.0, 1.2, t, dtype=np.float32)",
                "rots = np.zeros((t, 22, 4), dtype=np.float32)",
                "rots[..., 3] = 1.0",
                "kin = MocapKinematics(",
                "    frame_count=t,",
                "    joint_names=list(SMPL22_JOINT_NAMES),",
                "    joint_positions=jpos,",
                "    foot_contacts=np.ones((t, 2), dtype=np.float32),",
                "    joint_rotations_xyzw=rots,",
                "    root_translations=jpos[:, 0, :].copy(),",
                "    parent_indices=list(SMPL22_PARENTS),",
                "    rest_local_positions=np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32),",
                "    fps=30.0,",
                "    skeleton_convention='smpl22',",
                ")",
                "kin.to_npz(Path(req['output_motion_npz']))",
                "cam = {",
                "    'frame_count': t,",
                "    'intrinsics': {'fx': 1000.0, 'fy': 1000.0, 'cx': 320.0, 'cy': 240.0, 'width': 640.0, 'height': 480.0},",
                "    'metric_scale_alignment': {'metric_scale': 1.0, 'ground_plane_normal': [0, 1, 0], 'ground_height_m': 0.0, 'average_reprojection_error_px': 0.0},",
                "    'extrinsics': [{'frame': i, 'transform': np.eye(4).tolist(), 'cam_pos_m': [0, 1.2, 3.0], 'yaw_rad': 0.0} for i in range(t)],",
                "}",
                "Path(req['output_camera_json']).write_text(json.dumps(cam), encoding='utf-8')",
                "print(json.dumps({'motion_npz': req['output_motion_npz'], 'camera_json': req['output_camera_json'], 'telemetry': {'frame_count': t}}))",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DERVGEN_RECON_WORKER_GVHMR", f"{sys.executable} {worker_py}")
    monkeypatch.setenv("DERVGEN_SERVING_INPUT_ROOT", str(tmp_path))
    monkeypatch.delenv("DERVGEN_RECON_WORKER_GVHMR_MOTION", raising=False)

    adp = get_adapter(
        "gvhmr_motion",
        cas_dir=tmp_path / "empty_cas",
        allow_mock=False,
        allow_non_commercial=True,
    )
    assert adp.weights_ready() is True
    out = adp.infer({"video_path": str(video_file)}, {"allow_non_commercial": True})
    assert out["real_3d_model"] is True
    assert out["is_mock"] is False
    assert out["inference_backend"] == "isolated_worker_gvhmr_worker"
    motion = decode_ndarray(out["smplx_world_motion"])
    cams = decode_ndarray(out["camera_gravity_poses"])
    assert motion.shape == (6, 22, 3)
    assert cams.shape == (6, 4, 4)
    assert float(motion[-1, 0, 2]) == pytest.approx(1.2, abs=1e-4)


# ---------------------------------------------------------------------------
# 4. FluxConceptAdapter never emits a 60-vertex cylinder mesh
# ---------------------------------------------------------------------------


def test_flux_concept_adapter_never_returns_cylinder_mesh_and_dispatches_2d(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FluxConceptAdapter fails closed (503) without Diffusers and never emits vertices/faces."""
    ReconModelRunnerRegistry.clear_custom_runners()
    cas_dir = tmp_path / "cas"
    _write_valid_cas_npz(cas_dir, "flux", tuple(FluxConceptAdapter.required_state_dict_keys))

    # 1. Default strict/non-mock mode with standalone weights.npz MUST fail closed (HTTP 503),
    # NEVER falling through to Base3DModelAdapter._run_validated_pipeline 60-vertex cylinder!
    adp = get_adapter("flux", cas_dir=cas_dir, allow_mock=False)
    assert isinstance(adp, FluxConceptAdapter)
    with pytest.raises(Real3DRuntimeUnavailableError) as exc_503:
        adp.infer({"prompt": "ceramic vase"}, {})
    assert exc_503.value.http_status == 503

    with pytest.raises(Real3DRuntimeUnavailableError):
        adp._infer_torch({"prompt": "ceramic vase"}, {}, cas_dir / "flux" / "weights.npz")

    # 2. Explicit allow_mock=True emits 2D concept_image (is_mock=True) and ZERO vertices/faces
    adp_mock = get_adapter("flux", cas_dir=tmp_path / "empty_cas", allow_mock=True)
    out_mock = adp_mock.infer({"prompt": "ceramic vase"}, {"width": 32, "height": 24})
    assert "vertices" not in out_mock
    assert "faces" not in out_mock
    assert out_mock["is_mock"] is True
    assert out_mock["inference_backend"] == "mock_flux_2d"
    img = decode_ndarray(out_mock["concept_image"])
    assert img.shape == (24, 32, 3)
    assert img.dtype == np.uint8

    # 3. Real Diffusers FluxPipeline dispatch when model_index.json + weight blob exist
    flux_dir = cas_dir / "flux"
    (flux_dir / "model_index.json").write_text('{"_class_name": "FluxPipeline"}', encoding="utf-8")
    (flux_dir / "transformer.safetensors").write_bytes(b"\x01" * 2048)

    fake_img = np.full((16, 20, 3), 177, dtype=np.uint8)

    class _FakeFluxPipe:
        @classmethod
        def from_pretrained(cls, path: str, **_kwargs: Any) -> _FakeFluxPipe:
            assert Path(path) == flux_dir
            return cls()

        def to(self, _device: Any) -> _FakeFluxPipe:
            return self

        def __call__(self, **kwargs: Any) -> Any:
            assert kwargs["prompt"] == "obsidian mech"
            return SimpleNamespace(images=[fake_img])

    fake_torch = SimpleNamespace(
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
        device=lambda name: name,
        inference_mode=lambda: nullcontext(),
        cuda=SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
    )
    fake_diffusers = SimpleNamespace(FluxPipeline=_FakeFluxPipe)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    out_real = adp.infer({"prompt": "obsidian mech"}, {"width": 20, "height": 16})
    assert "vertices" not in out_real
    assert "faces" not in out_real
    assert out_real["inference_backend"] == "diffusers_flux_pretrained"
    assert out_real["is_mock"] is False
    decoded = decode_ndarray(out_real["concept_image"])
    assert decoded.shape == (16, 20, 3)
    np.testing.assert_array_equal(decoded, fake_img)


# ---------------------------------------------------------------------------
# 5. _invoke_native_3d_package dispatch: transformers, diffusers, dust3r, instantmesh
# ---------------------------------------------------------------------------


def test_invoke_native_3d_package_dispatch_for_transformers_diffusers_dust3r_instantmesh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix native dispatch for transformers, diffusers, dust3r (fn), and instantmesh (nn.Module)."""
    fake_torch = SimpleNamespace(
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
        device=lambda name: name,
        inference_mode=lambda: nullcontext(),
        load=lambda _p, **_kw: {"state_dict": {"lrm.weight": np.ones((4, 4), dtype=np.float32)}},
        cuda=SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # 5a. transformers: SegformerForSemanticSegmentation + AutoImageProcessor
    class _FakeSegProcessor:
        @classmethod
        def from_pretrained(cls, _path: str, **_kw: Any) -> _FakeSegProcessor:
            return cls()

        def __call__(self, images: Any, return_tensors: str = "pt") -> dict[str, Any]:
            assert return_tensors == "pt"
            return {"pixel_values": np.asarray(images)}

    class _FakeSegModel:
        @classmethod
        def from_pretrained(cls, _path: str, **_kw: Any) -> _FakeSegModel:
            return cls()

        def to(self, _dev: Any) -> _FakeSegModel:
            return self

        def eval(self) -> _FakeSegModel:
            return self

        def __call__(self, **kwargs: Any) -> Any:
            assert "pixel_values" in kwargs
            logits = np.zeros((1, 4, 16, 16), dtype=np.float32)
            logits[:, 1, 4:12, 4:12] = 5.0
            return SimpleNamespace(logits=logits)

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoImageProcessor=_FakeSegProcessor,
            SegformerForSemanticSegmentation=_FakeSegModel,
        ),
    )
    seg_dir = tmp_path / "face_parsing"
    seg_dir.mkdir()
    seg_out = _invoke_native_3d_package(
        FACE_TEX_SERVING_SPECS["face_parsing"],
        seg_dir,
        {"image": encode_ndarray(np.full((16, 16, 3), 128, dtype=np.uint8))},
        {},
    )
    assert seg_out["real_3d_model"] is True
    assert decode_ndarray(seg_out["parsing_mask"]).shape == (16, 16)
    assert decode_ndarray(seg_out["landmarks_2d"]).shape == (68, 2)

    # 5b. diffusers: StableDiffusionPipeline & StableDiffusionControlNetInpaintPipeline
    class _FakeControlNetModel:
        loaded_paths: ClassVar[list[str]] = []

        @classmethod
        def from_pretrained(cls, path: str, **_kw: Any) -> str:
            cls.loaded_paths.append(path)
            return f"controlnet:{path}"

    class _FakeSDPipe:
        load_kwargs: dict[str, Any]

        @classmethod
        def from_pretrained(cls, _path: str, **kwargs: Any) -> _FakeSDPipe:
            inst = cls()
            inst.load_kwargs = kwargs
            return inst

        def to(self, _dev: Any) -> _FakeSDPipe:
            return self

        def __call__(self, **kwargs: Any) -> Any:
            assert isinstance(kwargs["prompt"], str)
            return SimpleNamespace(images=[np.full((12, 12, 3), 200, dtype=np.uint8)])

    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(
            ControlNetModel=_FakeControlNetModel,
            StableDiffusionPipeline=_FakeSDPipe,
            StableDiffusionControlNetInpaintPipeline=_FakeSDPipe,
        ),
    )
    delight_dir = tmp_path / "face_delight"
    delight_dir.mkdir()
    delight_out = _invoke_native_3d_package(
        FACE_TEX_SERVING_SPECS["face_delight_iclight"],
        delight_dir,
        {
            "prompt": "neutral studio albedo",
            "image": encode_ndarray(np.zeros((12, 12, 3), dtype=np.uint8)),
        },
        {},
    )
    assert decode_ndarray(delight_out["delit_albedo"]).shape == (12, 12, 3)

    inpaint_dir = tmp_path / "face_uv_inpaint"
    (inpaint_dir / "controlnet").mkdir(parents=True)
    inpaint_out = _invoke_native_3d_package(
        FACE_TEX_SERVING_SPECS["face_uv_inpaint"],
        inpaint_dir,
        {
            "prompt": "complete facial uv",
            "image": encode_ndarray(np.zeros((12, 12, 3), dtype=np.uint8)),
            "mask_image": encode_ndarray(np.ones((12, 12), dtype=np.uint8)),
        },
        {},
    )
    assert decode_ndarray(inpaint_out["completed_uv_albedo"]).shape == (12, 12, 3)
    assert _FakeControlNetModel.loaded_paths

    # 5c. dust3r: module function dispatch (NO .from_pretrained on dust3r.inference.inference!)
    class _FakeDust3rModel:
        @classmethod
        def from_pretrained(cls, _path: str) -> _FakeDust3rModel:
            return cls()

        def to(self, _dev: Any) -> _FakeDust3rModel:
            return self

        def eval(self) -> _FakeDust3rModel:
            return self

    def _fake_dust3r_infer(
        pairs: Any, model: Any, device: str, batch_size: int = 1
    ) -> dict[str, Any]:
        assert isinstance(model, _FakeDust3rModel)
        assert len(pairs) >= 1
        assert batch_size == 1
        pts3d = np.ones((1, 8, 8, 3), dtype=np.float32)
        pts3d[..., 2] = np.linspace(0.5, 2.0, 64, dtype=np.float32).reshape(1, 8, 8)
        return {"pred1": {"pts3d": pts3d}}

    monkeypatch.setitem(
        sys.modules, "dust3r.model", SimpleNamespace(AsymmetricCroCo3DStereo=_FakeDust3rModel)
    )
    monkeypatch.setitem(
        sys.modules, "dust3r.inference", SimpleNamespace(inference=_fake_dust3r_infer)
    )
    dust_spec = ReconModelRunnerRegistry.get_spec("dust3r_sam2")
    assert dust_spec is not None
    dust_dir = tmp_path / "dust3r"
    dust_dir.mkdir()
    dust_out = _invoke_native_3d_package(
        dust_spec,
        dust_dir,
        {"images": encode_ndarray(np.zeros((2, 8, 8, 3), dtype=np.uint8))},
        {"mesh_grid_res": 8},
    )
    assert dust_out["real_3d_model"] is True
    assert decode_ndarray(dust_out["vertices"]).shape[1] == 3
    assert decode_ndarray(dust_out["faces"]).shape[1] == 3

    # 5d. instantmesh: nn.Module checkpoint load_state_dict (NO .from_pretrained!)
    class _FakeInstantMeshModule:
        def __init__(self, hidden_dim: int = 16) -> None:
            self.hidden_dim = hidden_dim
            self.loaded_state: dict[str, Any] | None = None

        def load_state_dict(self, state: dict[str, Any], strict: bool = False) -> None:
            assert strict is False
            self.loaded_state = state

        def to(self, _dev: Any) -> _FakeInstantMeshModule:
            return self

        def eval(self) -> _FakeInstantMeshModule:
            return self

        def extract_mesh(
            self, _inputs: dict[str, Any], params: dict[str, Any] | None = None
        ) -> tuple[np.ndarray, np.ndarray]:
            assert self.loaded_state is not None
            verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
            faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
            return verts, faces

    monkeypatch.setitem(
        sys.modules,
        "instantmesh.models.lrm_mesh",
        SimpleNamespace(InstantMesh=_FakeInstantMeshModule),
    )
    im_spec = ReconModelRunnerRegistry.get_spec("instantmesh")
    assert im_spec is not None
    im_dir = tmp_path / "instantmesh"
    im_dir.mkdir()
    (im_dir / "config.json").write_text('{"hidden_dim": 32}', encoding="utf-8")
    (im_dir / "instant_mesh.ckpt").write_bytes(b"fake-ckpt")
    im_out = _invoke_native_3d_package(im_spec, im_dir, {}, {})
    assert im_out["real_3d_model"] is True
    assert decode_ndarray(im_out["vertices"]).shape == (4, 3)
    assert decode_ndarray(im_out["faces"]).shape == (4, 3)

    # 5e. Preserve FACE_TEX_ADAPTER_CLASSES extensibility for PR-GNM02 (ADR-M88-08)
    assert isinstance(FACE_TEX_ADAPTER_CLASSES, dict)
    assert {
        "face_parsing",
        "face_flame_fit",
        "face_delight_iclight",
        "face_uv_inpaint",
        "face_pbr_decompose",
    }.issubset(set(FACE_TEX_ADAPTER_CLASSES.keys()))
    assert isinstance(
        ReconModelRunnerSpec("face_gnm_fit", "gnm", "GNMPipeline", "DERVGEN_FACE_WORKER_GNM"),
        ReconModelRunnerSpec,
    )


# ---------------------------------------------------------------------------
# 6. 4D Bidirectional Contract: DiffusionRendererAdapter / OpenDelightAdapter
#    <-> FoundaryDiffusionRendererBackend (E2E Loopback HTTP)
# ---------------------------------------------------------------------------


def test_diffusion_renderer_and_open_delight_4d_inverse_and_forward_preserve_temporal_dim(
    tmp_path: Path,
) -> None:
    """DiffusionRendererAdapter and OpenDelightAdapter preserve 4D [T,H,W,3] across inverse & forward."""
    assert "open_delight" in SERVING_SERVICES
    cas_dir = tmp_path / "cas"
    for svc in ("diffusion_renderer", "delight_open"):
        adp_cls = RFC0116_ADAPTER_CLASSES[svc]
        _write_valid_cas_npz(cas_dir, svc, tuple(adp_cls.required_state_dict_keys))

    t, h, w = 4, 16, 16
    rng = np.random.default_rng(42)
    video_4d = rng.integers(30, 220, size=(t, h, w, 3), dtype=np.uint8)
    video_4d[0] = 40
    video_4d[3] = 210

    for svc, extra_params in (
        ("diffusion_renderer", {"allow_non_commercial": True, "strict_real_3d": False}),
        ("delight_open", {"commercial_only": True, "strict_real_3d": False}),
        ("open_delight", {"commercial_only": True, "strict_real_3d": False}),
    ):
        adp = get_adapter(svc, cas_dir=cas_dir, allow_mock=False, allow_non_commercial=True)
        inv = adp.infer({"frames": encode_ndarray(video_4d)}, {"mode": "inverse", **extra_params})
        assert inv["mode"] == "inverse"
        assert inv["is_mock"] is True
        depth = decode_ndarray(inv["depth"])
        normals = decode_ndarray(inv["normals"])
        albedo = decode_ndarray(inv["albedo"])
        roughness = decode_ndarray(inv["roughness"])
        metallic = decode_ndarray(inv["metallic"])
        assert depth.shape == (t, h, w)
        assert normals.shape == (t, h, w, 3)
        assert albedo.shape == (t, h, w, 3)
        assert roughness.shape == (t, h, w)
        assert metallic.shape == (t, h, w)
        # Temporal dimension preserved: frame 0 and frame 3 MUST NOT collapse to identical values
        assert not np.allclose(depth[0], depth[3])
        assert not np.allclose(albedo[0], albedo[3])

        # Forward relighting mode with light_dir + env_lighting
        fwd_a = adp.infer(
            {
                "albedo": inv["albedo"],
                "normals": inv["normals"],
                "roughness": inv["roughness"],
                "metallic": inv["metallic"],
                "light_dir": [0.0, 0.0, 1.0],
                "env_lighting": encode_ndarray(np.full((4, 8, 3), 1.0, dtype=np.float32)),
            },
            {"mode": "forward", **extra_params},
        )
        fwd_b = adp.infer(
            {
                "albedo": inv["albedo"],
                "normals": inv["normals"],
                "roughness": inv["roughness"],
                "metallic": inv["metallic"],
                "light_dir": [1.0, 0.0, 0.0],
                "env_lighting": encode_ndarray(np.full((4, 8, 3), 0.3, dtype=np.float32)),
            },
            {"mode": "forward", **extra_params},
        )
        relit_a = decode_ndarray(fwd_a["relit_rgb"])
        relit_b = decode_ndarray(fwd_b["relit_rgb"])
        assert relit_a.shape == (t, h, w, 3)
        assert relit_b.shape == (t, h, w, 3)
        assert not np.allclose(relit_a, relit_b)


def test_foundary_diffusion_renderer_backend_e2e_4d_http_and_error_contracts(
    tmp_path: Path,
) -> None:
    """E2E FoundaryDiffusionRendererBackend: 4D inverse/forward, 503->30, 403->10, commercial_only->/v1/open_delight."""
    t, h, w = 4, 12, 12
    rng = np.random.default_rng(88)
    frames_4d = rng.integers(25, 230, size=(t, h, w, 3), dtype=np.uint8)
    env_map = np.full((4, 8, 3), 1.2, dtype=np.float32)

    # 1. Closed port & SSRF metadata URL -> is_available() is False
    closed_port = _reserve_closed_port()
    offline = FoundaryDiffusionRendererBackend(f"http://127.0.0.1:{closed_port}")
    assert offline.is_available() is False
    with pytest.raises(BackendUnavailableError) as exc_conn:
        offline.inverse_render(frames_4d)
    assert exc_conn.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    ssrf_backend = FoundaryDiffusionRendererBackend("http://169.254.169.254")
    assert ssrf_backend.is_available() is False
    with pytest.raises(ContractValidationError) as exc_ssrf:
        ssrf_backend.inverse_render(frames_4d)
    assert exc_ssrf.value.exit_code == ExitCode.CONTRACT_ERROR

    # 2. Recording loopback server testing exact 4D inverse/forward + 503 + 403 + /v1/open_delight routing
    state = {"force_status": 200}

    def _handler(method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/health":
            return 200, {"status": "ok"}
        if state["force_status"] == 503:
            return 503, {
                "status": "error",
                "error_code": "ERR_REAL_3D_RUNTIME_UNAVAILABLE",
                "error_message": "runtime unavailable",
            }
        if state["force_status"] == 403:
            return 403, {
                "status": "error",
                "error_code": "ERR_COMMERCIAL_LICENSE_VIOLATION",
                "error_message": "non-commercial model blocked",
                "agent_fix_hint": "Use /v1/open_delight",
            }
        mode = body["params"]["mode"]
        if mode == "inverse":
            in_frames = decode_ndarray(body["inputs"]["frames"], dtype=np.float32) / 255.0
            tt, hh, ww, _ = in_frames.shape
            depth = np.mean(in_frames, axis=-1).astype(np.float32) + 1.0
            normals = np.zeros((tt, hh, ww, 3), dtype=np.float32)
            normals[..., 2] = 1.0
            roughness = np.full((tt, hh, ww), 0.4, dtype=np.float32)
            metallic = np.full((tt, hh, ww), 0.1, dtype=np.float32)
            return 200, {
                "status": "ok",
                "service": path.removeprefix("/v1/"),
                "outputs": {
                    "depth": encode_ndarray(depth),
                    "normals": encode_ndarray(normals),
                    "albedo": encode_ndarray(in_frames.astype(np.float32)),
                    "roughness": encode_ndarray(roughness),
                    "metallic": encode_ndarray(metallic),
                },
            }
        albedo = decode_ndarray(body["inputs"]["albedo"], dtype=np.float32)
        relit = np.clip(albedo * 0.85, 0.0, 1.0).astype(np.float32)
        return 200, {
            "status": "ok",
            "service": path.removeprefix("/v1/"),
            "outputs": {"relit_rgb": encode_ndarray(relit)},
        }

    with _LoopbackTestServer(_handler) as srv:
        # 2a. Default research route -> /v1/diffusion_renderer
        backend = FoundaryDiffusionRendererBackend(srv.url, commercial_only=False)
        assert backend.is_available() is True

        gbuf = backend.inverse_render(frames_4d)
        assert isinstance(gbuf, GBufferResult)
        assert gbuf.depth.shape == (t, h, w)
        assert gbuf.normals.shape == (t, h, w, 3)
        assert gbuf.albedo.shape == (t, h, w, 3)
        assert gbuf.roughness.shape == (t, h, w)
        assert gbuf.metallic.shape == (t, h, w)
        assert gbuf.metadata["service"] == "diffusion_renderer"

        relit = backend.forward_render(gbuf, environment_map=env_map)
        assert isinstance(relit, RelitResult)
        assert relit.frames_srgb_u8.shape == (t, h, w, 3)
        assert relit.frames_srgb_u8.dtype == np.uint8

        post_paths = [r["path"] for r in srv.requests if r["method"] == "POST"]
        assert post_paths == ["/v1/diffusion_renderer", "/v1/diffusion_renderer"]

        # 2b. commercial_only=True auto-routes to /v1/open_delight
        comm_backend = FoundaryDiffusionRendererBackend(srv.url, commercial_only=True)
        gbuf_comm = comm_backend.inverse_render(frames_4d)
        relit_comm = comm_backend.forward_render(gbuf_comm)
        assert gbuf_comm.depth.shape == (t, h, w)
        assert relit_comm.frames_srgb_u8.shape == (t, h, w, 3)
        assert [r["path"] for r in srv.requests if r["method"] == "POST"][-2:] == [
            "/v1/open_delight",
            "/v1/open_delight",
        ]

        # 2c. HTTP 503 -> BackendUnavailableError (ExitCode 30)
        state["force_status"] = 503
        with pytest.raises(BackendUnavailableError) as exc_503:
            backend.inverse_render(frames_4d)
        assert exc_503.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
        assert int(exc_503.value.exit_code) == 30

        # 2d. HTTP 403 -> ContractValidationError (ExitCode 10)
        state["force_status"] = 403
        with pytest.raises(ContractValidationError) as exc_403:
            backend.inverse_render(frames_4d)
        assert exc_403.value.exit_code == ExitCode.CONTRACT_ERROR
        assert int(exc_403.value.exit_code) == 10

    # 3. Live E2E against real dervgen_serving create_http_server(commercial_only=True)
    cas_dir = tmp_path / "live_cas"
    for svc in ("diffusion_renderer", "delight_open"):
        _write_valid_cas_npz(
            cas_dir, svc, tuple(RFC0116_ADAPTER_CLASSES[svc].required_state_dict_keys)
        )

    live_srv = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=cas_dir,
        allow_mock=True,
        commercial_only=True,
    )
    thread = threading.Thread(target=live_srv.serve_forever, daemon=True)
    thread.start()
    try:
        live_url = f"http://127.0.0.1:{live_srv.server_address[1]}"

        # Non-commercial route blocked by live server firewall -> HTTP 403 -> ContractValidationError(10)
        nc_client = FoundaryDiffusionRendererBackend(live_url, commercial_only=False)
        assert nc_client.is_available() is True
        with pytest.raises(ContractValidationError) as exc_live_403:
            nc_client.inverse_render(frames_4d)
        assert exc_live_403.value.exit_code == ExitCode.CONTRACT_ERROR

        # commercial_only=True routes to /v1/open_delight on live dervgen_serving -> 4D roundtrip 200 OK
        comm_client = FoundaryDiffusionRendererBackend(
            live_url,
            commercial_only=True,
            extra_params={"strict_real_3d": False},
        )
        live_gbuf = comm_client.inverse_render(frames_4d)
        assert live_gbuf.depth.shape == (t, h, w)
        assert live_gbuf.normals.shape == (t, h, w, 3)
        live_relit = comm_client.forward_render(live_gbuf, environment_map=env_map)
        assert live_relit.frames_srgb_u8.shape == (t, h, w, 3)
        assert live_relit.frames_srgb_u8.dtype == np.uint8
    finally:
        live_srv.shutdown()
        live_srv.server_close()
        thread.join(timeout=2.0)
