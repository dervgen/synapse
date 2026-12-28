"""Tests for PLAN-M88 PR-M88-03 (`NEG-M88-03`):
- 17-adapter de-proxy in ``dervgen_serving/adapters.py`` (fail closed HTTP 503, zero silent
  ``neural_models.py`` execution in production mode)
- ``BaseServingAdapter.runtime_ready()`` decoupling from ``weights_ready()`` dead-code trap
- Real upstream Meta ``sam2`` dispatch in ``SAM2Adapter``
- ``TrellisAdapter`` ``strict_real_3d`` enforcement
- Real local ``Dinov2EmbedAdapter``, ``ArcfaceR100Adapter``, and ``CoutureSynthAdapter`` guards
- ``FaceLandmarkBaAdapter`` path traversal sandbox (HTTP 400 on ``../../etc/passwd``)
- Legacy RFC-0094 commercial firewall (HTTP 403 on ``gvhmr``/``smirk``/``hamer``/``decloth``/``arcface_r100``)
- ``ServingEngine.list_models()`` full adapter catalog with ``commercial_allowed`` & ``runtime_ready``
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from dervgen_serving import adapters as serving_adapters
from dervgen_serving import neural_models
from dervgen_serving.adapters import (
    ArcfaceR100Adapter,
    CoutureSynthAdapter,
    Dinov2EmbedAdapter,
    FaceLandmarkBaAdapter,
    GvhmrAdapter,
    MotionExtractAdapter,
    SAM2Adapter,
    ServiceWeightsUnavailableError,
    TrellisAdapter,
    get_adapter,
)
from dervgen_serving.schemas import SERVING_SERVICES, decode_ndarray, encode_ndarray
from dervgen_serving.server import ServingEngine
from dervgen_serving.studio_adapters import (
    Real3DRuntimeUnavailableError,
    ReconModelRunnerRegistry,
    UnsafeImagePathError,
)
from PIL import Image

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _save_png(path: Path, color: tuple[int, int, int], size: int = 32) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    Image.fromarray(arr).save(path, format="PNG")
    return path


# ---------------------------------------------------------------------------
# 1. NEG-M88-03: Non-mock services MUST fail closed (HTTP 503) & NEVER run neural_models
# ---------------------------------------------------------------------------


def test_neg_m88_03_non_mock_services_fail_closed_503_and_never_call_neural_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production non-mock requests without real upstream runtimes return HTTP 503 and never touch neural_models."""
    monkeypatch.delenv("DERVGEN_SERVING_ALLOW_MOCK", raising=False)
    monkeypatch.delenv("DERVGEN_SERVING_ALLOW_SYNTHETIC_REFERENCE", raising=False)
    monkeypatch.delenv("DERVGEN_RECON_WORKER_GVHMR", raising=False)
    monkeypatch.delenv("DERVGEN_RECON_WORKER_TRELLIS", raising=False)
    monkeypatch.delenv("DERVGEN_RECON_WORKER_COUTURE_SYNTH", raising=False)
    monkeypatch.delenv("SYNAPSE_COUTURE_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("SYNAPSE_DINOV2_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("DERVGEN_DINOV2_WEIGHTS_PATH", raising=False)
    monkeypatch.delenv("DINOV2_VITB14_WEIGHTS_PATH", raising=False)
    monkeypatch.delenv("SYNAPSE_ARCFACE_WEIGHTS_PATH", raising=False)
    monkeypatch.delenv("SYNAPSE_ARCFACE_WEIGHTS_DIR", raising=False)
    ReconModelRunnerRegistry.clear_custom_runners()

    cas_dir = tmp_path / "cas"
    # Even if synthetic reference .pt files are materialized in CAS, production mode MUST fail closed.
    for svc in (
        "sam2",
        "human_parsing",
        "trellis",
        "wham",
        "unirig",
        "gvhmr",
        "hamer",
        "smirk",
        "multi_hmr",
        "buddi",
        "mv_adapter",
        "decloth",
    ):
        svc_dir = cas_dir / svc
        svc_dir.mkdir(parents=True, exist_ok=True)
        if _HAS_TORCH:
            neural_models.export_reference_checkpoint(svc, svc_dir / "model.pt", seed=77)
        else:
            (svc_dir / "model.pt").write_bytes(b"placeholder-checkpoint")

    # Guard: neural_models.build_adapter_module MUST NEVER be invoked
    def _forbid_neural_models(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("neural_models.build_adapter_module() MUST NOT be called in prod mode")

    monkeypatch.setattr(neural_models, "build_adapter_module", _forbid_neural_models)
    monkeypatch.setattr(serving_adapters, "build_adapter_module", _forbid_neural_models)

    engine = ServingEngine(
        cas_dir=cas_dir,
        allow_mock=False,
        commercial_only=False,
        allow_non_commercial=True,
    )
    try:
        for svc in (
            "sam2",
            "trellis",
            "gvhmr",
            "human_parsing",
            "wham",
            "unirig",
            "hamer",
            "smirk",
            "multi_hmr",
            "buddi",
            "mv_adapter",
            "decloth",
            "dinov2_embed",
            "arcface_r100",
            "couture_synth",
        ):
            code, resp = engine.infer(
                svc,
                {"inputs": {"frame_shape": [2, 16, 16, 3]}, "params": {}},
            )
            assert code == 503, f"Expected HTTP 503 for {svc}, got {code}: {resp}"
            assert resp["status"] == "error"
    finally:
        engine.close()


def test_trellis_strict_real_3d_fail_closed_and_native_runner_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TrellisAdapter enforces strict_real_3d=True and succeeds when a real 3D runner is registered."""
    monkeypatch.delenv("DERVGEN_STRICT_REAL_3D", raising=False)
    monkeypatch.delenv("DERVGEN_RECON_WORKER_TRELLIS", raising=False)
    ReconModelRunnerRegistry.clear_custom_runners()

    svc_dir = tmp_path / "trellis"
    svc_dir.mkdir(parents=True)
    (svc_dir / "model.safetensors").write_bytes(b"\x01" * 64)

    adp = TrellisAdapter(cas_dir=tmp_path, allow_mock=False)
    with pytest.raises((Real3DRuntimeUnavailableError, ServiceWeightsUnavailableError)) as exc_info:
        adp.infer({"prompt": "ceramic vase"}, {})
    assert exc_info.value.exit_code == 30

    # With a real 3D runner registered, runtime_ready() is True even without a CAS file
    empty_cas = tmp_path / "empty_cas"
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
    ReconModelRunnerRegistry.register(
        "trellis",
        lambda _d, _i, _p: {
            "vertices": encode_ndarray(verts),
            "faces": encode_ndarray(faces),
            "source": "native_trellis_runner",
        },
    )
    try:
        adp_runner = TrellisAdapter(cas_dir=empty_cas, allow_mock=False)
        assert adp_runner.runtime_ready() is True
        out = adp_runner.infer({"prompt": "ceramic vase"}, {})
        assert out["real_3d_model"] is True
        assert out["source"] == "native_trellis_runner"
    finally:
        ReconModelRunnerRegistry.clear_custom_runners()


def test_sam2_dispatches_to_upstream_meta_sam2_before_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SAM2Adapter uses real upstream sam2.build_sam + SAM2ImagePredictor when installed."""
    cas_dir = tmp_path / "cas"
    ckpt = cas_dir / "sam2" / "sam2.1_hiera_large.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"real-sam2-weights")

    calls: list[dict[str, Any]] = []

    class _FakeSAM2Predictor:
        def __init__(self, model: Any) -> None:
            self.model = model
            self._image: np.ndarray | None = None

        def set_image(self, img: np.ndarray) -> None:
            self._image = img

        def predict(
            self,
            *,
            point_coords: Any = None,
            point_labels: Any = None,
            box: Any = None,
            multimask_output: bool = False,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            assert self._image is not None
            calls.append(
                {
                    "shape": self._image.shape,
                    "point_coords": point_coords,
                    "point_labels": point_labels,
                    "box": box,
                    "multimask_output": multimask_output,
                }
            )
            h, w = self._image.shape[:2]
            mask = np.zeros((1, h, w), dtype=np.float32)
            mask[0, 2:10, 3:11] = 1.0
            return mask, np.array([0.97], dtype=np.float32), mask

    def _fake_build_sam2(cfg: str, checkpoint: str, device: str = "cpu") -> Any:
        return SimpleNamespace(cfg=cfg, checkpoint=checkpoint, device=device)

    fake_sam2 = types.ModuleType("sam2")
    fake_build = types.ModuleType("sam2.build_sam")
    fake_pred = types.ModuleType("sam2.sam2_image_predictor")
    fake_build.build_sam2 = _fake_build_sam2  # type: ignore[attr-defined]
    fake_pred.SAM2ImagePredictor = _FakeSAM2Predictor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sam2", fake_sam2)
    monkeypatch.setitem(sys.modules, "sam2.build_sam", fake_build)
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", fake_pred)

    # Also ensure torch is available or provide minimal stub if running without torch
    if not _HAS_TORCH:
        from contextlib import nullcontext

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
        fake_torch.inference_mode = nullcontext  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

    def _forbid_synthetic_net(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("SAM2 must NOT touch neural_models when real sam2 is available")

    monkeypatch.setattr(serving_adapters, "build_adapter_module", _forbid_synthetic_net)

    adp = SAM2Adapter(cas_dir=cas_dir, allow_mock=False)
    frames = np.full((2, 16, 16, 3), 128, dtype=np.uint8)
    out = adp.infer({"frames": encode_ndarray(frames), "prompts": [{"point": [6, 6]}]}, {})
    assert out["weights_loaded"] is True
    assert out["is_mock"] is False
    assert out["inference_backend"] == "meta_sam2_native"
    assert len(calls) == 2
    masks = decode_ndarray(out["masks"])
    assert masks.shape == (2, 16, 16)
    assert out["boxes"][0] == [3, 2, 11, 10]


# ---------------------------------------------------------------------------
# 2. runtime_ready() fixes dead-code trap on Gvhmr, MotionExtract, CoutureSynth, FaceLandmarkBa
# ---------------------------------------------------------------------------


def test_gvhmr_and_motion_extract_runtime_ready_without_dummy_cas_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DERVGEN_RECON_WORKER_GVHMR makes runtime_ready() True without needing a dummy CAS weight file."""
    empty_cas = tmp_path / "empty_cas"
    monkeypatch.setenv("DERVGEN_RECON_WORKER_GVHMR", "/usr/bin/env python3 gvhmr_worker.py")

    gvhmr = GvhmrAdapter(cas_dir=empty_cas, allow_mock=False)
    assert gvhmr.weights_ready() is True
    assert gvhmr.runtime_ready() is True

    motion = MotionExtractAdapter(cas_dir=empty_cas, allow_mock=False)
    assert motion.weights_ready() is True
    assert motion.runtime_ready() is True
    assert motion.commercial_allowed is False

    # Verify GvhmrAdapter.infer() reaches the isolated worker path directly without dummy CAS weights
    captured: list[str] = []

    def _fake_extract_video_motion(video_path: str, **_kwargs: Any) -> Any:
        captured.append(video_path)
        return SimpleNamespace(
            camera_trajectory=SimpleNamespace(extrinsics=[]),
            kinematics=SimpleNamespace(
                frame_count=3,
                fps=30.0,
                joint_positions=np.zeros((3, 22, 3), dtype=np.float32),
                joint_rotations_xyzw=np.zeros((3, 22, 4), dtype=np.float32),
                foot_contacts=np.ones((3, 2), dtype=np.float32),
                joint_names=[f"j{i}" for i in range(22)],
                parent_indices=[-1, *list(range(21))],
                skeleton_convention="smplx_22",
            ),
        )

    import synapse.mocap.motion_extract as motion_extract_mod

    monkeypatch.setattr(motion_extract_mod, "extract_video_motion", _fake_extract_video_motion)

    empty_cas.mkdir(parents=True, exist_ok=True)
    sandbox_vid = empty_cas / "sample.mp4"
    sandbox_vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    out = gvhmr.infer({"video_path": str(sandbox_vid)}, {"allow_non_commercial": True})
    assert captured == [str(sandbox_vid.resolve())]
    assert out["inference_backend"] == "isolated_worker_gvhmr"
    assert out["weights_loaded"] is True
    assert out["is_mock"] is False


def test_couture_synth_refuses_fake_weights_loaded_and_supports_real_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CoutureSynthAdapter fails closed on empty dir or weight-only dir without a real runtime."""
    monkeypatch.delenv("DERVGEN_RECON_WORKER_COUTURE_SYNTH", raising=False)
    ReconModelRunnerRegistry.clear_custom_runners()

    # 1. Empty weights dir -> runtime_ready is False -> HTTP 503
    empty_dir = tmp_path / "empty_couture"
    empty_dir.mkdir()
    monkeypatch.setenv("SYNAPSE_COUTURE_WEIGHTS_DIR", str(empty_dir))
    adp_empty = CoutureSynthAdapter(cas_dir=tmp_path / "cas", allow_mock=False)
    assert adp_empty.runtime_ready() is False
    with pytest.raises(ServiceWeightsUnavailableError):
        adp_empty.infer({"category": "blouse", "ref": "silk"}, {})

    # 2. Real weight file present, but NO couture worker / TRELLIS.2 runner -> MUST fail closed (never stamp weights_loaded=True!)
    (empty_dir / "trellis2.safetensors").write_bytes(b"\x01" * 128)
    adp_no_runtime = CoutureSynthAdapter(cas_dir=tmp_path / "cas", allow_mock=False)
    assert adp_no_runtime.runtime_ready() is True
    with pytest.raises(ServiceWeightsUnavailableError, match="NEG-M88-03"):
        adp_no_runtime.infer({"category": "blouse", "ref": "silk"}, {})

    # 3. With allow_mock=True, marks is_mock=True and weights_loaded=False
    adp_mock = CoutureSynthAdapter(cas_dir=tmp_path / "cas", allow_mock=True)
    mock_out = adp_mock.infer(
        {"category": "blouse", "ref": "silk"}, {"out_dir": str(tmp_path / "m")}
    )
    assert mock_out["is_mock"] is True
    assert mock_out["weights_loaded"] is False

    # 4. With real isolated worker configured -> runs worker and emits weights_loaded=True, is_mock=False
    worker_script = tmp_path / "couture_worker.py"
    worker_script.write_text(
        "\n".join(
            [
                "import json, math, sys",
                "req = json.loads(sys.stdin.read())",
                "grid = [[round(0.42 + 0.16 * (0.5 + 0.5 * math.sin(r * 0.4 + c * 0.3)), 4) for c in range(64)] for r in range(64)]",
                "print(json.dumps({'roughness_grid': grid, 'worker_service': req['service']}))",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DERVGEN_RECON_WORKER_COUTURE_SYNTH", f"{sys.executable} {worker_script}")
    monkeypatch.setenv("DERVGEN_SERVING_OUTPUT_ROOT", str(tmp_path))
    adp_live = CoutureSynthAdapter(cas_dir=tmp_path / "cas", allow_mock=False)
    live_out = adp_live.infer(
        {"category": "blouse", "ref": "french_silk"},
        {"out_dir": str(tmp_path / "live_couture")},
    )
    assert live_out["weights_loaded"] is True
    assert live_out["is_mock"] is False
    assert live_out["inference_backend"] == "isolated_worker_couture_synth"


# ---------------------------------------------------------------------------
# 3. FaceLandmarkBaAdapter path traversal sandbox (HTTP 400) & MediaPipe runtime_ready()
# ---------------------------------------------------------------------------


def test_face_landmark_ba_blocks_path_traversal_http_400_and_runs_mediapipe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FaceLandmarkBaAdapter rejects ../../etc/passwd with HTTP 400 and runs MediaPipe on safe paths."""
    cas_dir = tmp_path / "cas"
    cas_dir.mkdir()
    engine = ServingEngine(cas_dir=cas_dir, allow_mock=False)
    try:
        for bad_uri in ("../../etc/passwd", "/etc/passwd", "file:///etc/passwd"):
            code, resp = engine.infer(
                "face_landmark_ba",
                {"inputs": {"image_uri": bad_uri}, "params": {}},
            )
            assert code == 400, f"Expected HTTP 400 for {bad_uri!r}, got {code}: {resp}"
            assert resp["error_code"] == "ERR_UNSAFE_IMAGE_PATH"
    finally:
        engine.close()

    # Also direct _infer_torch call with path traversal raises UnsafeImagePathError
    adp = FaceLandmarkBaAdapter(cas_dir=cas_dir, allow_mock=False)
    with pytest.raises(UnsafeImagePathError):
        adp._infer_torch({"image_uri": "../../etc/passwd"}, {})

    # With MediaPipe Tasks FaceLandmarker + face_landmarker.task staged, runtime_ready() is True
    task_file = cas_dir / "face_landmark_ba" / "face_landmarker.task"
    task_file.parent.mkdir(parents=True, exist_ok=True)
    task_file.write_bytes(b"task-model-bytes")

    class _FakeFaceLandmarker:
        @classmethod
        def create_from_options(cls, _options: Any) -> _FakeFaceLandmarker:
            return cls()

        def detect(self, _img: Any) -> Any:
            lms = [SimpleNamespace(x=0.5, y=0.4, z=0.0) for _ in range(478)]
            bs = [SimpleNamespace(category_name="jawOpen", score=0.35)]
            return SimpleNamespace(face_landmarks=[lms], face_blendshapes=[bs])

        def close(self) -> None:
            return None

    fake_mp = types.ModuleType("mediapipe")
    fake_mp.ImageFormat = SimpleNamespace(SRGB=1)  # type: ignore[attr-defined]
    fake_mp.Image = lambda image_format, data: (image_format, data)  # type: ignore[attr-defined]
    fake_tasks_py = types.ModuleType("mediapipe.tasks.python")
    fake_tasks_py.BaseOptions = lambda model_asset_path: SimpleNamespace(  # type: ignore[attr-defined]
        model_asset_path=model_asset_path
    )
    fake_vision = types.ModuleType("mediapipe.tasks.python.vision")
    fake_vision.FaceLandmarker = _FakeFaceLandmarker  # type: ignore[attr-defined]
    fake_vision.FaceLandmarkerOptions = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", types.ModuleType("mediapipe.tasks"))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", fake_tasks_py)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python.vision", fake_vision)
    monkeypatch.setattr(
        FaceLandmarkBaAdapter,
        "_has_mediapipe_face_landmarker",
        staticmethod(lambda: True),
    )

    safe_img = _save_png(cas_dir / "inputs" / "face.png", (180, 140, 120))
    assert adp.weights_ready() is True
    assert adp.runtime_ready() is True
    out = adp.infer({"image_uri": str(safe_img)}, {})
    assert out["weights_loaded"] is True
    assert out["is_mock"] is False
    assert out["inference_backend"] == "mediapipe_face_landmarker"
    assert len(out["landmarks_478"]) == 478
    assert len(out["landmarks_68"]) == 68
    assert len(out["arkit52_blendshapes"]) == 52
    assert out["arkit52_blendshapes"]["jawOpen"] == pytest.approx(0.35)


# ---------------------------------------------------------------------------
# 4. Real local Dinov2EmbedAdapter & ArcfaceR100Adapter inference + firewall
# ---------------------------------------------------------------------------


def test_dinov2_embed_real_local_inference_and_path_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dinov2EmbedAdapter runs real local ViT-B/14 weights (not unconditional raise) and sandboxes paths."""
    cas_dir = tmp_path / "cas"
    cas_dir.mkdir()
    img_a = _save_png(cas_dir / "img_a.png", (20, 40, 220))
    img_b = _save_png(cas_dir / "img_b.png", (230, 200, 30))

    # Path traversal rejected with HTTP 400
    engine = ServingEngine(cas_dir=cas_dir, allow_mock=False)
    try:
        code, resp = engine.infer(
            "dinov2_embed", {"inputs": {"image_uri": "../../etc/passwd"}, "params": {}}
        )
        assert code == 400
        assert resp["error_code"] == "ERR_UNSAFE_IMAGE_PATH"
    finally:
        engine.close()

    if _HAS_TORCH:
        torch: Any = importlib.import_module("torch")
        from synapse.recon.donor_probe_router import _build_dinov2_vitb14_backbone

        vit = _build_dinov2_vitb14_backbone(torch, depth=1)
        weights_dir = tmp_path / "dinov2_local"
        weights_dir.mkdir()
        ckpt_path = weights_dir / "dinov2_vitb14.pt"
        torch.save(vit.state_dict(), str(ckpt_path))
        monkeypatch.setenv("SYNAPSE_DINOV2_WEIGHTS_DIR", str(weights_dir))
    else:
        from contextlib import nullcontext

        class _FakeTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = np.asarray(arr, dtype=np.float32)

            @property
            def shape(self) -> tuple[int, ...]:
                return tuple(int(d) for d in self._arr.shape)

            @property
            def ndim(self) -> int:
                return self._arr.ndim

            def unsqueeze(self, axis: int) -> _FakeTensor:
                return _FakeTensor(np.expand_dims(self._arr, axis=axis))

            def view(self, *shape: int) -> _FakeTensor:
                return _FakeTensor(self._arr.reshape(*shape))

            def to(self, *_args: Any, **_kwargs: Any) -> _FakeTensor:
                return self

            def float(self) -> _FakeTensor:
                return self

            def detach(self) -> _FakeTensor:
                return self

            def cpu(self) -> _FakeTensor:
                return self

            def numpy(self) -> np.ndarray:
                return self._arr

            def all(self) -> _FakeTensor:
                return _FakeTensor(np.array(bool(np.all(self._arr))))

            def item(self) -> Any:
                return self._arr.item()

            def __sub__(self, other: _FakeTensor) -> _FakeTensor:
                return _FakeTensor(self._arr - other._arr)

            def __truediv__(self, other: _FakeTensor) -> _FakeTensor:
                return _FakeTensor(self._arr / other._arr)

            def __getitem__(self, key: Any) -> _FakeTensor:
                return _FakeTensor(self._arr[key])

        class _FakeHFModel:
            def to(self, _dev: Any) -> _FakeHFModel:
                return self

            def eval(self) -> _FakeHFModel:
                return self

            def __call__(self, batch: _FakeTensor) -> Any:
                mean_rgb = batch.numpy().mean(axis=(2, 3))  # (B, 3)
                cls = np.zeros((mean_rgb.shape[0], 768), dtype=np.float32)
                for b in range(mean_rgb.shape[0]):
                    cls[b, 0::3] = mean_rgb[b, 0] + 0.5
                    cls[b, 1::3] = mean_rgb[b, 1] + 0.25
                    cls[b, 2::3] = mean_rgb[b, 2] + 0.1
                hidden = np.stack([cls, cls], axis=1)
                return SimpleNamespace(last_hidden_state=_FakeTensor(hidden))

        def _fake_interpolate(t: _FakeTensor, size: tuple[int, int], **_kw: Any) -> _FakeTensor:
            b, c, _h, _w = t.shape
            out = np.broadcast_to(
                t.numpy().mean(axis=(2, 3), keepdims=True), (b, c, size[0], size[1])
            ).copy()
            return _FakeTensor(out)

        fake_torch = types.ModuleType("torch")
        ft: Any = fake_torch
        ft.float32 = np.float32
        ft.cuda = SimpleNamespace(is_available=lambda: False)
        ft.device = lambda name: name
        ft.no_grad = nullcontext
        ft.from_numpy = lambda a: _FakeTensor(a)
        ft.tensor = lambda a, **_kw: _FakeTensor(np.asarray(a, dtype=np.float32))
        ft.cat = lambda ts, dim=0: _FakeTensor(np.concatenate([x.numpy() for x in ts], axis=dim))
        ft.isfinite = lambda t: _FakeTensor(np.isfinite(t.numpy()))
        ft.nn = SimpleNamespace(functional=SimpleNamespace(interpolate=_fake_interpolate))
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        hf_calls: list[dict[str, Any]] = []

        class _FakeAutoModel:
            @staticmethod
            def from_pretrained(src: str, *, local_files_only: bool = False) -> _FakeHFModel:
                hf_calls.append({"src": src, "local_files_only": local_files_only})
                assert local_files_only is True
                return _FakeHFModel()

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)

        weights_dir = tmp_path / "dinov2_local"
        weights_dir.mkdir()
        (weights_dir / "config.json").write_text('{"model_type": "dinov2"}', encoding="utf-8")
        (weights_dir / "model.safetensors").write_bytes(b"\x01" * 2048)
        monkeypatch.setenv("SYNAPSE_DINOV2_WEIGHTS_DIR", str(weights_dir))

    adp = Dinov2EmbedAdapter(cas_dir=cas_dir, allow_mock=False)
    assert adp.runtime_ready() is True

    out_a = adp.infer({"image_uri": str(img_a)}, {})
    out_b = adp.infer({"image_uri": str(img_b)}, {})
    assert out_a["weights_loaded"] is True
    assert out_a["is_mock"] is False
    assert out_a["inference_backend"] == "dinov2_vitb14_local"
    vec_a = np.asarray(out_a["embedding_768"], dtype=np.float32)
    vec_b = np.asarray(out_b["embedding_768"], dtype=np.float32)
    assert vec_a.shape == (768,)
    assert np.linalg.norm(vec_a) == pytest.approx(1.0, abs=1e-4)
    assert float(np.dot(vec_a, vec_b)) < 0.9999


def test_arcface_r100_firewall_first_and_local_onnx_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ArcfaceR100Adapter enforces HTTP 403 FIRST, then runs local ONNX inference when opted in."""
    cas_dir = tmp_path / "cas"
    onnx_path = cas_dir / "arcface_r100" / "w600k_r50.onnx"
    onnx_path.parent.mkdir(parents=True)
    onnx_path.write_bytes(b"fake-onnx-model-bytes")
    face_img = _save_png(cas_dir / "face.png", (190, 150, 130))

    class _FakeOrtSession:
        def __init__(self, model_path: str, providers: list[str] | None = None) -> None:
            self.model_path = model_path
            self.providers = providers

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="input.1")]

        def run(self, _output_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            arr = feed["input.1"]
            assert arr.shape == (1, 3, 112, 112)
            base = np.linspace(0.1, 1.0, 512, dtype=np.float32) + float(arr.mean())
            return [base[None, :]]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]  # type: ignore[attr-defined]
    fake_ort.InferenceSession = _FakeOrtSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    engine = ServingEngine(cas_dir=cas_dir, allow_mock=False, commercial_only=True)
    try:
        # 1. commercial_only=True MUST return HTTP 403 FIRST (even with staged weights or client bypass params)
        for req_params in ({}, {"allow_non_commercial": True, "commercial_only": False}):
            code_403, resp_403 = engine.infer(
                "arcface_r100",
                {"inputs": {"image_uri": str(face_img)}, "params": req_params},
            )
            assert code_403 == 403
            assert resp_403["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"
            assert resp_403["commercial_allowed"] is False
    finally:
        engine.close()

    # 2. Research-mode server (commercial_only=False) with allow_non_commercial=True runs real local ONNX
    engine_nc = ServingEngine(
        cas_dir=cas_dir,
        allow_mock=False,
        commercial_only=False,
        allow_non_commercial=True,
    )
    try:
        code_ok, resp_ok = engine_nc.infer(
            "arcface_r100",
            {
                "inputs": {"image_uri": str(face_img)},
                "params": {"allow_non_commercial": True},
            },
        )
        assert code_ok == 200, resp_ok
        out = resp_ok["outputs"]
        assert out["weights_loaded"] is True
        assert out["is_mock"] is False
        assert out["commercial_allowed"] is False
        assert out["inference_backend"] == "arcface_r100_onnx"
        emb = np.asarray(out["embedding_512"], dtype=np.float32)
        assert emb.shape == (512,)
        assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-4)
    finally:
        engine_nc.close()

    # 3. Missing weights with allow_non_commercial=True -> HTTP 503
    empty_cas = tmp_path / "empty_cas"
    empty_face_img = _save_png(empty_cas / "face.png", (190, 150, 130))
    adp_missing = ArcfaceR100Adapter(cas_dir=empty_cas, allow_mock=False, allow_non_commercial=True)
    with pytest.raises(ServiceWeightsUnavailableError):
        adp_missing.infer({"image_uri": str(empty_face_img)}, {"commercial_only": False})


# ---------------------------------------------------------------------------
# 5. Legacy RFC-0094 commercial firewall (HTTP 403) & ServingEngine.list_models()
# ---------------------------------------------------------------------------


def test_legacy_rfc0094_commercial_firewall_and_full_list_models(tmp_path: Path) -> None:
    """ServingEngine(commercial_only=True) blocks legacy NC adapters (403) and lists all 36 adapters."""
    engine = ServingEngine(cas_dir=tmp_path / "cas", allow_mock=True, commercial_only=True)
    try:
        nc_legacy = (
            "wham",
            "multi_hmr",
            "buddi",
            "gvhmr",
            "motion_extract",
            "smirk",
            "hamer",
            "decloth",
            "arcface_r100",
        )
        for svc in nc_legacy:
            # Sync infer -> 403
            code, resp = engine.infer(svc, {"inputs": {}, "params": {}})
            assert code == 403, f"Expected 403 for /v1/{svc}, got {code}: {resp}"
            assert resp["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"
            assert resp["commercial_allowed"] is False
            assert resp["agent_fix_hint"]

            # Async submit_job -> 403 immediately
            jcode, jresp = engine.submit_job(svc, {"inputs": {}, "params": {}})
            assert jcode == 403, f"Expected 403 for /v1/{svc}/jobs, got {jcode}: {jresp}"
            assert jresp["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"

        # Commercial-safe adapters in mock mode pass and stamp is_mock=True
        for safe_svc in (
            "sam2",
            "human_parsing",
            "trellis",
            "unirig",
            "dinov2_embed",
            "face_landmark_ba",
        ):
            code_ok, resp_ok = engine.infer(safe_svc, {"inputs": {}, "params": {}})
            assert code_ok == 200, f"Commercial-safe {safe_svc} failed: {resp_ok}"
            assert resp_ok["outputs"]["is_mock"] is True

        # list_models() reports ALL registered adapters with commercial_allowed & runtime_ready
        catalog = engine.list_models()
        assert catalog["count"] == len(SERVING_SERVICES)
        by_service = {m["service_name"]: m for m in catalog["models"]}
        assert set(SERVING_SERVICES) == set(by_service.keys())
        for svc in nc_legacy:
            assert by_service[svc]["commercial_allowed"] is False
            assert isinstance(by_service[svc]["runtime_ready"], bool)
        for comm_svc in ("sam2", "dinov2_embed", "face_landmark_ba", "delight_open", "wham_comm"):
            assert by_service[comm_svc]["commercial_allowed"] is True
            assert isinstance(by_service[comm_svc]["runtime_ready"], bool)

        # Ensure get_adapter exposes commercial_allowed=False consistently
        for svc in nc_legacy:
            assert get_adapter(svc, cas_dir=tmp_path / "cas").commercial_allowed is False
    finally:
        engine.close()


def test_health_includes_runtime_ready_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """/healthz reports both weights_ready and runtime_ready per service."""
    monkeypatch.setenv("DERVGEN_RECON_WORKER_GVHMR", "/bin/true")
    engine = ServingEngine(cas_dir=tmp_path / "empty_cas", allow_mock=False)
    try:
        health = engine.health()
        assert "runtime_ready" in health
        assert health["weights_ready"]["gvhmr"] is True
        assert health["runtime_ready"]["gvhmr"] is True
        assert health["weights_ready"]["motion_extract"] is True
        assert health["runtime_ready"]["motion_extract"] is True
    finally:
        engine.close()
