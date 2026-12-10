"""Regression tests for PR-M93-02: Serving CLI --model alias, VRAMBudgetManager, MediaPipe, and adapter tiers."""

from __future__ import annotations

import hashlib
import json
import sys
import tomllib
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.clip_embedding import CatalogEmbeddingService
from dervgen_serving.server import ServingEngine, _parse_args, _probe_cuda_allocated_gb, main
from dervgen_serving.studio_adapters import (
    FACE_TEX_SERVING_SPECS,
    Trellis2Adapter,
    _invoke_native_3d_package,
)
from dervgen_serving.vram_manager import VRAMBudgetManager


class _FakeClipRuntime:
    def encode_text(self, text: str) -> np.ndarray:
        vec = np.ones((512,), dtype=np.float32)
        vec[0] = float(len(text))
        return vec

    def encode_images(self, images: list[Any]) -> np.ndarray:
        return np.ones((512,), dtype=np.float32)


def _write_fake_clip_cas(cas_dir: Path) -> None:
    model_dir = cas_dir / "clip_vit_b32"
    model_dir.mkdir(parents=True, exist_ok=True)
    blob = model_dir / "model.safetensors"
    blob.write_bytes(b"fake-clip-weights-bytes")
    digest = hashlib.sha256(blob.read_bytes()).hexdigest()
    (model_dir / "SHA256SUMS").write_text(f"{digest}  model.safetensors\n", encoding="utf-8")


def test_parse_args_accepts_model_alias_and_check_weights(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = _parse_args(["--model", "wan4_open", "--check-weights"])
    assert args.service == "wan4_open"
    assert args.check_weights is True

    rc = main(
        ["--model", "wan4_open", "--cas-dir", str(tmp_path), "--check-weights", "--allow-mock"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert "wan4_open" in payload["weights_ready"]


def test_serving_engine_wires_real_allocated_vram_probe_and_fragmentation_watchdog(
    tmp_path: Path,
) -> None:
    engine = ServingEngine(cas_dir=tmp_path, service_filter="wan4_open", allow_mock=True)
    try:
        assert engine.vram_manager._allocated_vram_probe is _probe_cuda_allocated_gb
        assert _probe_cuda_allocated_gb() >= 0.0
    finally:
        engine.close()

    # Verify fragmentation watchdog actually trips when probe reports residual > threshold.
    vram = VRAMBudgetManager(
        max_vram_gb=8.0,
        fragmentation_threshold_gb=1.0,
        fragmentation_limit_switches=2,
        allocated_vram_probe=lambda: 5.5,
    )
    vram.acquire_model("a", 5.0)
    vram.release_model("a")
    vram.acquire_model("b", 5.0)
    vram.release_model("b")
    vram.acquire_model("c", 5.0)
    vram.release_model("c")
    assert vram.needs_graceful_restart is True


def test_embedding_service_tracked_by_vram_manager_and_evicted(tmp_path: Path) -> None:
    _write_fake_clip_cas(tmp_path)
    embed_svc = CatalogEmbeddingService(
        cas_dir=tmp_path,
        clip_loader=lambda _dir, _cands: _FakeClipRuntime(),
    )
    vram = VRAMBudgetManager(max_vram_gb=3.0)
    engine = ServingEngine(
        cas_dir=tmp_path,
        service_filter="wan4_open",
        allow_mock=True,
        vram_manager=vram,
        embedding_service=embed_svc,
    )
    # Wire engine eviction callback onto custom vram manager for deterministic test.
    vram._on_evict = engine._evict_adapter_handle
    try:
        out = engine.execute_embedding("clip_embed", lambda: embed_svc.encode_text("hero sword"))
        assert out["dim"] == 512
        assert embed_svc._clip_cache is not None
        assert "clip_embed" in vram.snapshot()["loaded_models"]

        # Acquiring a 2.5 GiB model exceeds 3.0 GiB budget and must evict clip_embed + clear cache.
        vram.acquire_model("wan4_open", 2.5)
        vram.release_model("wan4_open")
        assert "clip_embed" not in vram.snapshot()["loaded_models"]
        assert embed_svc._clip_cache is None
    finally:
        engine.close()


def test_base3d_adapter_caches_on_model_handle_and_eviction_releases_it(tmp_path: Path) -> None:
    svc_dir = tmp_path / "trellis2"
    svc_dir.mkdir(parents=True, exist_ok=True)
    ckpt = svc_dir / "weights.npz"
    tensors: dict[str, Any] = {
        "slat_flow.blocks.0.attn.qkv.weight": np.ones((4, 4), dtype=np.float32),
        "pbr_decoder.head.weight": np.ones((4, 4), dtype=np.float32),
    }
    np.savez(ckpt, **tensors)
    adapter = Trellis2Adapter(cas_dir=tmp_path, allow_mock=False, strict_real_3d=False)
    state1 = adapter._load_and_validate_state(ckpt)
    assert adapter._model_handle is not None
    state2 = adapter._load_and_validate_state(ckpt)
    assert state1 is state2

    engine = ServingEngine(cas_dir=tmp_path, adapters={"trellis2": adapter})
    try:
        engine._evict_adapter_handle("trellis2")
        assert adapter._model_handle is None
    finally:
        engine.close()


def test_face_flame_fit_mediapipe_dispatch_uses_create_from_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "face_flame_fit"
    model_dir.mkdir(parents=True, exist_ok=True)
    task_file = model_dir / "face_landmarker.task"
    task_file.write_bytes(b"fake-mediapipe-task")

    called: dict[str, Any] = {}

    class _FakeBaseOptions:
        def __init__(self, *, model_asset_path: str) -> None:
            self.model_asset_path = model_asset_path

    class _FakeOptions:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeLandmark:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x, self.y, self.z = x, y, z

    class _FakeCategory:
        def __init__(self, name: str, score: float) -> None:
            self.category_name = name
            self.score = score

    class _FakeFaceLandmarker:
        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("MediaPipe FaceLandmarker must NEVER call from_pretrained()")

        @classmethod
        def create_from_options(cls, options: _FakeOptions) -> _FakeFaceLandmarker:
            called["model_asset_path"] = options.kwargs["base_options"].model_asset_path
            return cls()

        def detect(self, image: Any) -> Any:
            called["image_shape"] = image.data.shape
            return types.SimpleNamespace(
                face_landmarks=[[_FakeLandmark(0.25, 0.5, 0.01 * i) for i in range(68)]],
                face_blendshapes=[[_FakeCategory("jawOpen", 0.35)]],
            )

        def close(self) -> None:
            called["closed"] = True

    mp_mod = types.ModuleType("mediapipe")
    mp_mod.ImageFormat = types.SimpleNamespace(SRGB="SRGB")  # type: ignore[attr-defined]
    mp_mod.Image = lambda *, image_format, data: types.SimpleNamespace(  # type: ignore[attr-defined]
        image_format=image_format, data=data
    )
    mp_tasks = types.ModuleType("mediapipe.tasks")
    mp_tasks_py = types.ModuleType("mediapipe.tasks.python")
    mp_tasks_py.BaseOptions = _FakeBaseOptions  # type: ignore[attr-defined]
    mp_vision = types.ModuleType("mediapipe.tasks.python.vision")
    mp_vision.FaceLandmarker = _FakeFaceLandmarker  # type: ignore[attr-defined]
    mp_vision.FaceLandmarkerOptions = _FakeOptions  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mediapipe", mp_mod)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", mp_tasks)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", mp_tasks_py)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python.vision", mp_vision)

    spec = FACE_TEX_SERVING_SPECS["face_flame_fit"]
    out = _invoke_native_3d_package(
        spec,
        model_dir,
        {"image": np.full((64, 64, 3), 180, dtype=np.uint8)},
        {},
    )
    assert called["model_asset_path"] == str(task_file)
    assert called["closed"] is True
    assert out["inference_backend"] == "mediapipe_face_landmarker"
    assert out["real_3d_model"] is True
    assert "identity_coeffs" in out and "frame_fits" in out
    assert out["frame_fits"][0]["blendshapes"]["jawOpen"] == pytest.approx(0.35)


def test_list_models_discloses_runtime_tier_and_pyproject_extras(tmp_path: Path) -> None:
    engine = ServingEngine(cas_dir=tmp_path, allow_mock=True)
    try:
        listing = engine.list_models()
        valid_tiers = {
            "production_ready",
            "experimental_proxy",
            "experimental_worker_only",
            "synthetic_harness",
        }
        models = listing["models"]
        assert len(models) >= 39
        non_prod = 0
        for item in models:
            assert "runtime_tier" in item
            assert item["runtime_tier"] in valid_tiers
            assert isinstance(item["commercial_allowed"], bool)
            if item["runtime_tier"] != "production_ready":
                non_prod += 1
        assert non_prod >= 21
        by_name = {m["service_name"]: m for m in models}
        assert by_name["face_flame_fit"]["runtime_tier"] == "experimental_proxy"
        assert by_name["face_parsing"]["runtime_tier"] == "experimental_proxy"
        assert by_name["face_delight_iclight"]["runtime_tier"] == "experimental_proxy"
        assert by_name["face_morph_edit"]["runtime_tier"] == "experimental_proxy"
        assert by_name["face_gnm_fit"]["runtime_tier"] == "production_ready"
        assert by_name["composable_human"]["runtime_tier"] == "synthetic_harness"
        assert by_name["trellis2"]["runtime_tier"] == "experimental_worker_only"
    finally:
        engine.close()

    py_toml = tomllib.loads(
        (Path(__file__).resolve().parent.parent / "python" / "pyproject.toml").read_text("utf-8")
    )
    extras = py_toml["project"]["optional-dependencies"]
    gpu_joined = " ".join(extras["gpu"])
    vision_joined = " ".join(extras["vision"])
    for pkg in ("safetensors", "transformers", "diffusers", "onnxruntime", "open-clip-torch"):
        assert pkg in gpu_joined
    assert "mediapipe" in vision_joined
